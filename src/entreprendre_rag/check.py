"""Diagnostic de l'installation : uv run python -m entreprendre_rag.check

Vérifie chaque prérequis et dit quoi faire s'il manque quelque chose.
"""
from __future__ import annotations

import sys

import httpx

from . import config as C

OK, KO = "[OK]  ", "[MANQUE]"


def main() -> int:
    problems = 0

    def report(ok: bool, label: str, fix: str = "") -> None:
        nonlocal problems
        print(f"{OK if ok else KO} {label}")
        if not ok:
            problems += 1
            print(f"         -> {fix}")

    report(sys.version_info >= (3, 11), f"Python {sys.version.split()[0]}", "uv sync (installe Python 3.11)")

    # Ollama
    try:
        tags = httpx.get(f"{C.OLLAMA_HOST}/api/tags", timeout=5).json()
        report(True, f"Ollama joignable sur {C.OLLAMA_HOST}")
        names = {m["name"] for m in tags.get("models", [])}
        report(C.OLLAMA_MODEL in names, f"Modèle {C.OLLAMA_MODEL} présent dans Ollama",
               f"ollama pull {C.OLLAMA_MODEL}")
    except Exception:  # noqa: BLE001
        report(False, f"Ollama joignable sur {C.OLLAMA_HOST}",
               "installer Ollama (https://ollama.com/download) puis lancer : ollama serve")

    # Données et index
    report(C.RAW_PARQUET.exists(), "Corpus brut data/raw/service_public_part_0.parquet",
           "uv run python -m entreprendre_rag.ingest  (le télécharge automatiquement)")
    report(C.CHUNKS_PATH.exists(), "Chunks data/processed/chunks.parquet",
           "uv run python -m entreprendre_rag.ingest")
    report((C.INDEX_DIR / "bm25").exists() and (C.INDEX_DIR / "dense.npy").exists(),
           "Index data/index/{bm25, dense.npy}",
           "uv run python -m entreprendre_rag.retrieval --build  (≈ 15-45 min sur CPU)")

    if C.LLM_PROVIDER == "openai" or C.JUDGE_PROVIDER == "openai":
        report(bool(C.OPENAI_API_KEY), "OPENAI_API_KEY définie dans .env", "copier .env.example en .env et la remplir")

    print("\nTout est prêt." if problems == 0 else f"\n{problems} point(s) à corriger (voir ci-dessus).")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
