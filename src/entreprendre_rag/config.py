"""Configuration centrale : chemins, modèles, hyperparamètres."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

RAW_PARQUET = ROOT / "data" / "raw" / "service_public_part_0.parquet"
RAW_URL = (
    "https://huggingface.co/datasets/AgentPublic/service-public/resolve/main/"
    "data/service-public-latest/service_public_part_0.parquet"
)
PROCESSED = ROOT / "data" / "processed"
INDEX_DIR = ROOT / "data" / "index"
DOCS_PATH = PROCESSED / "docs.parquet"
CHUNKS_PATH = PROCESSED / "chunks.parquet"

# Sous-corpus : fiches du site entreprendre.service-public.gouv.fr ayant au moins un de ces thèmes
KEEP_THEMES = {
    "Étapes de vie",
    "Fiscalité",
    "Ressources humaines",
    "Comptabilité - Facturation",
    "Financement",
}

# Chunking (mots)
CHUNK_TARGET_WORDS = 220
CHUNK_MAX_WORDS = 300
CHUNK_OVERLAP_WORDS = 40

# Modèles de retrieval (open-weight, CPU)
EMBED_MODEL = "intfloat/multilingual-e5-small"
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

# Retrieval
BM25_TOPN = 50
DENSE_TOPN = 50
RRF_K = 60
RERANK_CANDIDATES = 30
FINAL_K = 5

# LLM
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
JUDGE_PROVIDER = os.getenv("JUDGE_PROVIDER", "ollama")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", OLLAMA_MODEL)

# Prix USD par million de tokens (entrée, sortie). Local = 0 (coût matériel non compté).
PRICES_PER_MTOK = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
}

# Agent : recherche initiale déterministe + jusqu'à 2 tours d'outils décidés par le LLM
AGENT_MAX_STEPS = 2
CHUNK_CHARS_IN_PROMPT = 750
# Garde-fou de pertinence (score du cross-encoder, logit) :
#  < EVIDENCE_MIN  -> refus sans appel au LLM de génération
#  < EVIDENCE_WEAK -> avertissement « pertinence faible » donné au LLM
EVIDENCE_MIN = 0.0
EVIDENCE_WEAK = 2.0
