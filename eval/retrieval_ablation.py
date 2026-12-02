"""Ablation du retrieval seul (sans LLM) : BM25 vs dense vs hybride (RRF) vs hybride + reranking.

uv run python eval/retrieval_ablation.py --questions eval/golden.jsonl --out eval/
La question brute sert de requête ; métriques au niveau document sur les questions ayant des gold_docs.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from entreprendre_rag.retrieval import get_retriever  # noqa: E402

MODES = ["bm25", "dense", "hybrid", "hybrid_rerank"]


def doc_ranking(hits) -> list[str]:
    return list(dict.fromkeys(h.doc_id for h in hits))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/golden.jsonl")
    ap.add_argument("--out", default="eval/")
    a = ap.parse_args()
    qs = [json.loads(x) for x in Path(a.questions).read_text("utf-8").splitlines() if x.strip()]
    qs = [q for q in qs if q["gold_docs"]]
    r = get_retriever()
    r.search("échauffement", k=1)
    table = {}
    for mode in MODES:
        m = {"hit@1": [], "hit@3": [], "hit@5": [], "recall@10": [], "mrr@10": [], "ms": []}
        for q in qs:
            t0 = time.perf_counter()
            docs = doc_ranking(r.search(q["question"], k=30, mode=mode))[:10]
            m["ms"].append((time.perf_counter() - t0) * 1000)
            g = set(q["gold_docs"])
            for k in (1, 3, 5):
                m[f"hit@{k}"].append(float(bool(set(docs[:k]) & g)))
            m["recall@10"].append(len(set(docs) & g) / len(g))
            m["mrr@10"].append(next((1 / (i + 1) for i, d in enumerate(docs) if d in g), 0.0))
        table[mode] = {k: round(st.mean(v), 3) for k, v in m.items()}
        print(mode, table[mode], flush=True)
    out = Path(a.out)
    (out / "retrieval_ablation.json").write_text(json.dumps({"n_questions": len(qs), "results": table},
                                                            indent=2), "utf-8")
    cols = ["hit@1", "hit@3", "hit@5", "recall@10", "mrr@10", "ms"]
    md = [f"# Ablation retrieval ({len(qs)} questions avec gold_docs)\n",
          "| mode | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    md += [f"| {mo} | " + " | ".join(str(table[mo][c]) for c in cols) + " |" for mo in MODES]
    (out / "retrieval_ablation.md").write_text("\n".join(md) + "\n", "utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
