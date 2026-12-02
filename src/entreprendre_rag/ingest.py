"""Ingestion : parquet DINUM -> documents nettoyés -> chunks maison.

On n'utilise PAS le découpage ni les embeddings DINUM : on reconstruit chaque fiche
à partir de ses fragments (découpés sans recouvrement, donc concaténables), puis on
applique notre propre chunking par section.

Usage : uv run python -m entreprendre_rag.ingest
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter

import pandas as pd

from . import config as C

BOILERPLATE = re.compile(
    r"Voici une liste de différentes questions ou thématiques relatives à ce sujet :", re.I
)


def clean_text(s: str | None) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFC", s)
    s = s.replace(" ", " ").replace(" ", " ").replace("’", "'")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" ([.,)])", r"\1", s)  # espaces parasites avant ponctuation
    s = re.sub(r"\( ", "(", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def parse_themes(theme: str | None) -> list[str]:
    return sorted({t.strip() for t in (theme or "").split(",") if t.strip()})


def download_raw() -> None:
    """Télécharge le parquet DINUM (≈ 200 Mo) dans data/raw/ s'il est absent."""
    import httpx
    from tqdm import tqdm

    C.RAW_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    tmp = C.RAW_PARQUET.with_suffix(".part")
    print(f"Téléchargement du corpus depuis Hugging Face -> {C.RAW_PARQUET}")
    with httpx.stream("GET", C.RAW_URL, follow_redirects=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with tmp.open("wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(C.RAW_PARQUET)


def load_raw() -> pd.DataFrame:
    if not C.RAW_PARQUET.exists():
        download_raw()
    cols = ["doc_id", "chunk_index", "audience", "theme", "title", "surtitle", "url",
            "introduction", "context", "text"]
    return pd.read_parquet(C.RAW_PARQUET, columns=cols)


def select_subset(raw: pd.DataFrame) -> pd.DataFrame:
    ent = raw[raw.url.str.contains("entreprendre.service-public", na=False)].copy()
    ent["themes"] = ent.theme.map(parse_themes)
    keep = ent.groupby("doc_id").themes.first().map(lambda t: bool(set(t) & C.KEEP_THEMES))
    ids = set(keep[keep].index)
    return ent[ent.doc_id.isin(ids)]


def build_docs(sub: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Reconstitue chaque fiche en une liste de sections [(chemin, texte)]."""
    docs, sections_rows = [], []
    for doc_id, g in sub.sort_values(["doc_id", "chunk_index"]).groupby("doc_id", sort=False):
        first = g.iloc[0]
        sections: list[tuple[str, str]] = []
        for _, r in g.iterrows():
            path = " > ".join(clean_text(c) for c in (r.context if r.context is not None else []) if c)
            txt = BOILERPLATE.sub("Questions traitées :", clean_text(r.text))
            if not txt:
                continue
            if sections and sections[-1][0] == path:
                sections[-1] = (path, sections[-1][1] + "\n" + txt)
            else:
                sections.append((path, txt))
        full = "\n\n".join(t for _, t in sections)
        docs.append({
            "doc_id": doc_id,
            "title": clean_text(first.title),
            "type": clean_text(first.surtitle),
            "themes": first.themes,
            "url": first.url,
            "introduction": clean_text(first.introduction),
            "n_sections": len(sections),
            "n_words": len(full.split()),
            "text": full,
        })
        for i, (path, txt) in enumerate(sections):
            sections_rows.append({"doc_id": doc_id, "section_idx": i, "section": path, "text": txt})
    return pd.DataFrame(docs), sections_rows


def _windows(paragraphs: list[str]) -> list[str]:
    """Regroupe des paragraphes en fenêtres ~CHUNK_TARGET_WORDS avec recouvrement."""
    # Découpe les paragraphes trop longs en phrases
    units: list[str] = []
    for p in paragraphs:
        if len(p.split()) <= C.CHUNK_MAX_WORDS:
            units.append(p)
        else:
            units.extend(s for s in re.split(r"(?<=[.!?;])\s+", p) if s)
    chunks, cur, cur_len = [], [], 0
    for u in units:
        n = len(u.split())
        if cur and cur_len + n > C.CHUNK_TARGET_WORDS:
            chunks.append("\n".join(cur))
            # recouvrement : on garde la fin du chunk précédent
            tail = " ".join("\n".join(cur).split()[-C.CHUNK_OVERLAP_WORDS:])
            cur, cur_len = [tail], len(tail.split())
        cur.append(u)
        cur_len += n
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def build_chunks(docs: pd.DataFrame, sections_rows: list[dict]) -> pd.DataFrame:
    meta = docs.set_index("doc_id")
    rows, seen = [], set()
    for s in sections_rows:
        d = meta.loc[s["doc_id"]]
        paragraphs = [p for p in s["text"].split("\n") if p.strip()]
        for piece in _windows(paragraphs):
            key = (s["doc_id"], piece)
            if key in seen or len(piece.split()) < 8:
                continue
            seen.add(key)
            header = d.title + (f" — {s['section']}" if s["section"] else "")
            rows.append({
                "doc_id": s["doc_id"],
                "title": d.title,
                "section": s["section"],
                "themes": d.themes,
                "url": d.url,
                "text": piece,
                # texte indexé : titre + chemin de section + contenu (contextualisation)
                "index_text": f"{header}\n{piece}",
            })
    ch = pd.DataFrame(rows)
    ch["chunk_no"] = ch.groupby("doc_id").cumcount()
    ch["chunk_id"] = ch.doc_id + "#" + ch.chunk_no.astype(str)
    ch["n_words"] = ch.text.str.split().str.len()
    return ch


def main() -> None:
    raw = load_raw()
    sub = select_subset(raw)
    docs, sections = build_docs(sub)
    docs = docs[docs.n_words >= 50].reset_index(drop=True)
    sections = [s for s in sections if s["doc_id"] in set(docs.doc_id)]
    chunks = build_chunks(docs, sections)
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    docs.to_parquet(C.DOCS_PATH, index=False)
    chunks.to_parquet(C.CHUNKS_PATH, index=False)

    theme_counts = Counter(t for ts in docs.themes for t in ts)
    stats = {
        "raw_chunks_total": int(len(raw)),
        "raw_docs_total": int(raw.doc_id.nunique()),
        "entreprendre_docs": int(raw[raw.url.str.contains("entreprendre", na=False)].doc_id.nunique()),
        "selected_docs": int(len(docs)),
        "doc_types": docs.type.value_counts().to_dict(),
        "themes": dict(theme_counts.most_common()),
        "doc_words": docs.n_words.describe().round(1).to_dict(),
        "chunks": int(len(chunks)),
        "chunk_words": chunks.n_words.describe().round(1).to_dict(),
        "chunks_per_doc": chunks.groupby("doc_id").size().describe().round(1).to_dict(),
    }
    (C.PROCESSED / "corpus_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
