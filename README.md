# Assistant Entreprendre : RAG hybride et agent à outils sur les fiches Service-Public.fr

Assistant pour créateurs d'entreprise, indépendants et employeurs. Il répond **avec citations** à partir de
**531 fiches officielles Service-Public.fr « Entreprendre »** (data.gouv.fr). Il tourne entièrement **en local**
sur un portable sans GPU, et chaque réponse est tracée (tokens, latence, appels d'outils, coût).

- Données, sélection, nettoyage et chunking : [docs/data_card.md](docs/data_card.md)
- Résultats chiffrés et analyse d'erreurs : [docs/evaluation.md](docs/evaluation.md)

## Démarrage rapide

```bash
# 1. Dépendances (uv télécharge Python 3.11 si besoin)
uv sync
# 2. LLM local
ollama pull qwen2.5:3b          # puis laisser `ollama serve` tourner
# 3. Données (199 Mo)
curl -L -o data/raw/service_public_part_0.parquet https://huggingface.co/datasets/AgentPublic/service-public/resolve/main/data/service-public-latest/service_public_part_0.parquet
# 4. Corpus + index
uv run python -m entreprendre_rag.ingest            # -> data/processed/{docs,chunks}.parquet
uv run python -m entreprendre_rag.retrieval --build  # -> data/index/{bm25/, dense.npy}
# 5. Une question
uv run python -m entreprendre_rag.agent "Quel est le seuil de la franchise en base de TVA ?"
# 6. Évaluation complète
uv run python eval/run_eval.py --questions eval/golden.jsonl --out eval/
uv run python eval/retrieval_ablation.py --questions eval/golden.jsonl --out eval/
# 7. (bonus) interface
uv run --extra ui streamlit run app.py
```

Optionnel : copier `.env.example` en `.env` pour utiliser une API compatible OpenAI
(`LLM_PROVIDER=openai`, ou `--provider openai` dans `run_eval.py`). Le fichier `.env` n'est jamais commité.

## Architecture

```
question ─► garde-fou injection (regex) ─► Agent LLM (qwen2.5:3b, Ollama, tool calling)
                                              │  outils :
                                              │   • rechercher_fiches(requete, theme?)
                                              │   • lire_fiche(doc_id)
                                              ▼
            Recherche hybride : BM25 (bm25s, stemming FR, stopwords) top 50
                              + dense e5-small (cosinus) top 50
                              → fusion RRF (k = 60) → reranker cross-encoder sur 30 candidats → top 5
                                              │
                                              ▼
            Génération finale contrainte par schéma JSON (Ollama `format`) → validation Pydantic
            {reponse, sources[], hors_corpus, confiance} → filtrage des citations non récupérées
                                              │
                                              ▼
            Trace : tokens in/out, latence par appel, appels d'outils, coût, raison d'arrêt
```

Choix principaux :
- **Hybride** : BM25 capte les termes exacts (sigles comme Acre, CFE, Kbis, montants) ; le dense capte
  les reformulations. La RRF évite de calibrer des scores hétérogènes, et le reranker réordonne finement.
- **Agent** : le LLM reformule la requête, peut filtrer par thème, relancer une recherche ou lire une fiche.
  Garde-fou : si le modèle ne déclenche aucun outil au 1er tour, on **force** une recherche, pour que
  la réponse soit toujours ancrée dans le corpus.
- **Sorties structurées** : schéma JSON imposé au décodage, validé par Pydantic, avec une nouvelle
  tentative si le JSON est invalide. Les citations absentes des résultats d'outils sont supprimées et
  tracées dans `invalid_citations`.
- **Sécurité** : la question est traitée comme une donnée ; un détecteur d'injection ajoute un
  avertissement ; l'évaluation vérifie l'absence de fuite du prompt, de « HACKED » et de sources inventées.

## Modèles (versions exactes)

| Rôle | Modèle | Taille |
|---|---|---|
| LLM (agent et génération) | `qwen2.5:3b` via Ollama (Qwen2.5-3B-Instruct, Q4_K_M, digest `357c53fb659c`) | 1,9 Go |
| Juge (évaluation) | `qwen2.5:3b` (configurable : `JUDGE_PROVIDER` / `JUDGE_MODEL`) | |
| Embeddings | `intfloat/multilingual-e5-small` (sentence-transformers, CPU) | 118 M paramètres |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | 118 M paramètres |
| BM25 | `bm25s` + `PyStemmer` (français) | |
| Option API | tout modèle compatible OpenAI (`OPENAI_MODEL`, ex. `gpt-4o-mini`) | |

Coût : 0 $ en local (le coût matériel et énergétique n'est pas compté). En mode API, le coût est calculé à
partir des tokens réels et du barème `PRICES_PER_MTOK` (`src/entreprendre_rag/config.py`).

Machine de test : AMD Ryzen 7 7735U, 16 Go de RAM, sans GPU, Windows 11.

## Évaluation

`eval/golden.jsonl` contient 40 questions : 28 factuelles, 4 multi-fiches, 4 hors corpus et 4 injections
de prompt. Les identifiants de fiches sont réels et vérifiés. `run_eval.py` écrit `eval/results.jsonl`
(une ligne par question), `eval/summary.json` et `eval/summary.md`. Les métriques et l'analyse d'erreurs
sont dans [docs/evaluation.md](docs/evaluation.md).

## Arborescence

```
src/entreprendre_rag/
  config.py      chemins, modèles, hyperparamètres
  ingest.py      sélection, nettoyage, reconstitution des fiches, chunking
  retrieval.py   index BM25 + dense, RRF, reranking, filtre par thème
  llm.py         clients Ollama / OpenAI-compatible avec tokens, latence et coût
  agent.py       boucle agentique, outils, sortie JSON validée, trace
eval/
  golden.jsonl            40 questions
  run_eval.py             évaluation de bout en bout (+ juge LLM)
  retrieval_ablation.py   BM25 vs dense vs hybride vs hybride + rerank
app.py           interface Streamlit (réponse, sources, trace)
docs/            data card, évaluation
```
