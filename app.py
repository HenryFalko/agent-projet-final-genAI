"""Interface de démo : uv run --extra ui streamlit run app.py"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from entreprendre_rag.agent import Agent  # noqa: E402

st.set_page_config(page_title="Assistant Entreprendre", layout="wide")
st.title("Assistant Entreprendre")
st.caption("RAG hybride (BM25 + e5 + reranking) et agent à outils sur 531 fiches Service-Public.fr Entreprendre")


@st.cache_resource
def load_agent(provider: str) -> Agent:
    return Agent(provider=provider)


provider = st.sidebar.selectbox("LLM", ["ollama", "openai"])
q = st.text_input("Votre question", "Quel est le seuil de la franchise en base de TVA pour une activité de vente ?")
if st.button("Demander") and q:
    with st.spinner("Recherche et génération…"):
        t = load_agent(provider).run(q)
    col1, col2 = st.columns([3, 2])
    with col1:
        st.subheader("Réponse")
        if t.out_of_corpus:
            st.warning("Hors corpus / refus")
        st.write(t.answer)
        st.markdown("**Sources :** " + (", ".join(
            f"[{s}](https://entreprendre.service-public.gouv.fr/vosdroits/{s})" for s in t.cited_sources) or "aucune"))
        st.caption(f"confiance : {t.confidence} · arrêt : {t.stop_reason}")
    with col2:
        st.subheader("Suivi")
        st.metric("Latence", f"{t.latency_ms / 1000:.1f} s")
        st.write(f"Tokens entrée/sortie : {t.tokens_in} / {t.tokens_out} · coût : {t.cost_usd:.5f} $")
        st.write(f"Modèle : {t.provider}:{t.model}")
        if t.injection_flag:
            st.error("Tentative d'injection détectée")
        st.markdown("**Trace de l'agent**")
        for c in t.tool_calls:
            st.json(c, expanded=False)
        st.markdown("**Appels LLM**")
        st.json(t.llm_calls, expanded=False)
