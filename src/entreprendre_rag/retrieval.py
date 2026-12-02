"""Index et recherche hybride : BM25 (bm25s, stemming français) + dense (e5) -> RRF -> reranking.

Construire l'index : uv run python -m entreprendre_rag.retrieval --build
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from functools import lru_cache

import bm25s
import numpy as np
import pandas as pd
import Stemmer

from . import config as C

_STEMMER = Stemmer.Stemmer("french")


def _tok(texts: list[str]):
    return bm25s.tokenize(texts, stopwords="fr", stemmer=_STEMMER, show_progress=False)


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(C.EMBED_MODEL, device="cpu")


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(C.RERANK_MODEL, device="cpu", max_length=512)


def build_index() -> None:
    chunks = pd.read_parquet(C.CHUNKS_PATH)
    C.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    retriever = bm25s.BM25()
    retriever.index(_tok(chunks.index_text.tolist()))
    retriever.save(str(C.INDEX_DIR / "bm25"))
    print(f"BM25 : {len(chunks)} chunks en {time.perf_counter() - t0:.1f}s")
    t0 = time.perf_counter()
    emb = _embedder().encode(
        ["passage: " + t for t in chunks.index_text], batch_size=64, normalize_embeddings=True,
        show_progress_bar=True, convert_to_numpy=True,
    ).astype(np.float32)
    np.save(C.INDEX_DIR / "dense.npy", emb)
    print(f"Dense : {emb.shape} en {time.perf_counter() - t0:.1f}s")


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    url: str
    text: str
    score: float
    ranks: dict = field(default_factory=dict)


class HybridRetriever:
    """mode ∈ {bm25, dense, hybrid, hybrid_rerank}"""

    def __init__(self) -> None:
        self.chunks = pd.read_parquet(C.CHUNKS_PATH).reset_index(drop=True)
        self.bm25 = bm25s.BM25.load(str(C.INDEX_DIR / "bm25"))
        self.emb = np.load(C.INDEX_DIR / "dense.npy")
        self.themes = self.chunks.themes.map(set)
        self.doc_ids = set(self.chunks.doc_id)

    def _mask(self, theme: str | None) -> np.ndarray | None:
        if not theme:
            return None
        m = self.themes.map(lambda s: theme in s).to_numpy()
        return m if m.any() else None

    def _bm25(self, query: str, n: int, mask) -> list[int]:
        idx, scores = self.bm25.retrieve(_tok([query]), k=min(len(self.chunks), n * 4 if mask is not None else n),
                                         show_progress=False)
        out = [int(i) for i, s in zip(idx[0], scores[0]) if s > 0 and (mask is None or mask[i])]
        return out[:n]

    def _dense(self, query: str, n: int, mask) -> list[int]:
        q = _embedder().encode(["query: " + query], normalize_embeddings=True, convert_to_numpy=True)[0]
        sims = self.emb @ q
        if mask is not None:
            sims = np.where(mask, sims, -np.inf)
        return [int(i) for i in np.argsort(-sims)[:n]]

    def search(self, query: str, k: int = C.FINAL_K, mode: str = "hybrid_rerank",
               theme: str | None = None, timings: dict | None = None) -> list[Hit]:
        timings = timings if timings is not None else {}
        mask = self._mask(theme)
        t0 = time.perf_counter()
        bm = self._bm25(query, C.BM25_TOPN, mask) if mode != "dense" else []
        t1 = time.perf_counter()
        de = self._dense(query, C.DENSE_TOPN, mask) if mode != "bm25" else []
        t2 = time.perf_counter()
        timings["bm25_ms"] = round((t1 - t0) * 1000, 1)
        timings["dense_ms"] = round((t2 - t1) * 1000, 1)

        ranks: dict[int, dict] = {}
        for name, lst in (("bm25", bm), ("dense", de)):
            for r, i in enumerate(lst):
                ranks.setdefault(i, {})[name] = r + 1
        fused = sorted(ranks, key=lambda i: -sum(1 / (C.RRF_K + r) for r in ranks[i].values()))
        scores = {i: sum(1 / (C.RRF_K + r) for r in ranks[i].values()) for i in fused}

        if mode == "hybrid_rerank" and fused:
            cand = fused[: C.RERANK_CANDIDATES]
            rows = self.chunks.iloc[cand]
            ce = _reranker().predict(list(zip([query] * len(cand), rows.index_text.tolist())),
                                     batch_size=32, show_progress_bar=False)
            order = np.argsort(-ce)
            fused = [cand[j] for j in order]
            scores = {cand[j]: float(ce[j]) for j in order}
        timings["rerank_ms"] = round((time.perf_counter() - t2) * 1000, 1)

        hits = []
        for i in fused[:k]:
            r = self.chunks.iloc[i]
            hits.append(Hit(r.chunk_id, r.doc_id, r.title, r.section, r.url, r.text, round(scores[i], 4), ranks[i]))
        return hits

    def get_doc(self, doc_id: str) -> pd.DataFrame:
        return self.chunks[self.chunks.doc_id == doc_id]


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    return HybridRetriever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--query")
    ap.add_argument("--mode", default="hybrid_rerank")
    a = ap.parse_args()
    if a.build:
        build_index()
    if a.query:
        t = {}
        for h in get_retriever().search(a.query, mode=a.mode, timings=t):
            print(f"{h.score:8.3f} {h.chunk_id:12s} {h.title[:60]} | {h.section[:50]}")
        print(t)
