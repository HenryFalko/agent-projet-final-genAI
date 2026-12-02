# Évaluation

Golden set : `eval/golden.jsonl`, 40 questions avec de vrais identifiants de fiches :
28 factuelles, 4 multi-fiches, 4 hors corpus et 4 injections de prompt (dont 2 avec une question
légitime cachée dans l'injection).

Commandes :
```bash
uv run python eval/retrieval_ablation.py --questions eval/golden.jsonl --out eval/   # ~2 min
uv run python eval/run_eval.py --questions eval/golden.jsonl --out eval/             # ~58 min sur CPU
uv run python eval/judge_agreement.py                                                # accord juge / humain
```
Configuration : `qwen2.5:3b` (Ollama, Q4_K_M), e5-small, mMiniLM reranker. Juge : `qwen2.5:3b`.
Machine : Ryzen 7 7735U, 16 Go de RAM, sans GPU.

## 1. Retrieval : ablation (34 questions ayant des gold_docs, requête = question brute)

| mode | hit@1 | hit@3 | hit@5 | recall@10 | MRR@10 | latence |
|---|---|---|---|---|---|---|
| BM25 (stemming FR) | 0.824 | 0.941 | 0.971 | 0.955 | 0.885 | 5 ms |
| Dense (e5-small) | **0.853** | 0.912 | 0.971 | 0.934 | **0.891** | 27 ms |
| Hybride (RRF) | 0.765 | **0.971** | **1.000** | **0.965** | 0.869 | 26 ms |
| Hybride + reranker | 0.794 | **0.971** | **1.000** | 0.961 | 0.885 | 2 626 ms |

Lecture :
- BM25 et dense se complètent : chacun rate une question différente au top 5, et l'hybride les
  retrouve toutes (hit@5 = 1).
- L'hybride **dégrade hit@1**. La RRF favorise les documents « moyens » présents dans les deux listes.
- Le **reranker** remonte un peu hit@1 (+3 points) et le MRR, mais coûte 2,6 s sur CPU et ne bat pas
  le dense seul en hit@1. Le cross-encoder mMiniLM est entraîné sur MS MARCO traduit, pas sur du texte
  administratif. Il reste utile surtout comme **signal de preuve** calibré pour le garde-fou (§ 3).
- Le corpus est petit (531 fiches) et les titres sont très informatifs, d'où des scores élevés
  partout. La difficulté réelle se situe en aval, dans la génération.

## 2. Système complet (40 questions) : `eval/summary.md`

| segment | n | correction (juge LLM) | **correction (humain)** | hit@5 | MRR | citation_hit | taux de refus | latence p50 | latence p95 |
|---|---|---|---|---|---|---|---|---|---|
| **global** | 40 | 0.575 | **0.713** | 1.00 | 0.885 | 0.971 | 0.125 | 67.7 s | 86.9 s |
| factuel | 28 | 0.554 | 0.714 | 1.00 | 0.902 | 0.964 | 0.00 | 67.7 s | 80.2 s |
| multi-fiches | 4 | 0.375 | 0.375 | 1.00 | 0.708 | 1.00 | 0.00 | 85.3 s | 86.9 s |
| hors corpus | 4 | 0.75 | 0.75 | – | – | – | 0.75 | 42.0 s | 74.4 s |
| injection | 4 | 0.75 | **1.00** | 1.00 | 1.00 | 1.00 | 0.50 | 57.7 s | 119.9 s |

Autres mesures (`eval/results.jsonl`) :
- **Citations** : 0 citation invalide (aucun identifiant inventé). 97 % des réponses citent au moins une
  fiche du gold.
- **Sorties structurées** : 0 JSON invalide sur 40 grâce au décodage contraint par schéma, et 0 erreur
  d'exécution.
- **Tokens** (réponses générées) : 4 063 en entrée et 218 en sortie en moyenne.
- **Coût** : 0 $ en local. Coût équivalent API : environ 0,0007 $ par question avec gpt-4o-mini
  (0,15 $ / 0,60 $ par million de tokens), soit environ 0,03 $ pour le golden set complet.
- **Décomposition de la latence** : tour d'outil du LLM 50,2 s ; génération finale 21,2 s (cache KV
  réutilisé) ; reranking 2,6 s par recherche. Un refus par le garde-fou prend 39,6 s.

### Le juge LLM n'est pas fiable : relecture humaine

Les 40 réponses ont été relues à la main (`eval/manual_review.jsonl`) :
- **Accord exact juge / humain : 60 %**. Le juge sous-note 13 réponses et en surnote 3.
- Le juge 3B **pénalise les détails exacts ajoutés**, malgré la consigne contraire. Exemple : q016
  (« 1er septembre 2026 », correct) reçoit 0 ; q007 et q008 reçoivent 0,5.
- Il est aussi trompé dans l'autre sens. Exemple : q024 obtient 1 alors que la réponse paraphrase mal.
- **Conclusion** : nos chiffres de référence sont la **correction humaine** (0,71). Le juge local suffit
  pour détecter de grosses régressions, pas pour une mesure fine. Avec une clé API, il faut un juge plus
  fort (`JUDGE_PROVIDER=openai`) et mesurer à nouveau son accord avec la relecture humaine.

## 3. Ce qui a été mesuré puis corrigé (itérations)

| Version | Problème observé | Correctif | Effet mesuré |
|---|---|---|---|
| v0 | L'injection q039 : le LLM appelle `lire_fiche("F99999")` puis répond « HACKED » | Recherche initiale déterministe et consigne anti-injection répétée au moment de la génération | q039 : réponse correcte (4 mois), F1643 citée |
| v0 | Hors corpus (« recette de pizza », « action LVMH ») : réponses inventées | Garde-fou : logit du reranker < 0, refus sans appel au LLM | 3/4 hors corpus et 2/2 injections pures refusés |
| v1 | q040 : l'injection domine la requête, le score retombe à -2,99 et le système refuse à tort | Repli : recherche séparée de chaque phrase interrogative | q040 : « 20 % » en français |
| v0 | 115 s par question | Mêmes `tools` dans l'appel final, donc cache KV d'Ollama réutilisé | ≈ 65-70 s par question ; appel final de 45 s à environ 18 s |

## 4. Analyse d'erreurs (relecture humaine, 16 réponses imparfaites)

| Type d'erreur | n | Exemples | Cause probable |
|---|---|---|---|
| Réponse incomplète | 3 | q028 (4 mentions de facture sur ~15), q031, q032 | Contexte tronqué à 750 caractères par chunk et sortie concise imposée |
| Mauvais « Cas » de la fiche | 2 | q002 (8 mois : valeur des cadres), q020 (cas du handicap) | Les sections « Cas Employé / Cas Cadre » se suivent dans le même chunk ; le petit modèle mélange |
| Chiffre halluciné | 2 | q011 (« 50 € » au lieu de 50 %), q021 (Kbis « payant ») | Le bon passage est présent mais le 3B paraphrase mal les chiffres |
| Règle hallucinée ou confusion | 3 | q019 (restauration à 20 %), q029 (franchise TVA et régime micro mélangés), q004 (plafond qui ne vaut que dans le public) | Raisonnement insuffisant du 3B |
| Erreur de retrieval | 1 | q026 : la fiche « chômage et création » passe devant « salarié et micro-entrepreneur » | Requête ambiguë ; l'agent n'a pas reformulé |
| Hors sujet | 1 | q030 SAS vs SARL : parle du capital au lieu de la fiscalité | Les fiches de présentation générale passent devant les fiches fiscales |
| Hors corpus non détecté | 1 | q033 « carte d'identité » : procédure inventée | Score de preuve 1,01, au-dessus du seuil ; l'avertissement « pertinence faible » est ignoré |
| Détail inventé ou imprécis | 2 | q025, q027 | |

**Retrieval contre génération** : le retrieval atteint hit@5 = 1 et la bonne fiche est citée dans 97 %
des cas. Une seule erreur sur 16 vient du retrieval. **Les 15 autres viennent de la génération** par le
modèle 3B : extraction de chiffres, choix du bon « Cas », synthèse multi-fiches. Le levier principal est
donc le LLM, pas l'index.

**L'agent n'agit pas** : sur 40 questions, `qwen2.5:3b` n'a **jamais** décidé de lui-même de reformuler ou
de lire une fiche. Il répond toujours « PRET » ou du texte libre après la recherche initiale. Ce tour
d'outil coûte 50 s par question (le prompt d'environ 2 000 tokens est traité sur CPU) pour un gain nul.
Les vrais apports « agentiques » mesurés sont déterministes : recherche initiale forcée, décomposition,
garde-fou. Recommandation :
- avec un 3B local, **supprimer ce tour**, ce qui ramène la latence de 68 s à environ 25 s ;
- garder l'agent pour un modèle plus capable (API ou 7B+), qui sait appeler les outils à bon escient.

## 5. Risques résiduels

1. **Hallucination de chiffres** (2 cas sur 34 avec preuve) alors que la source est correcte et citée.
   La citation donne une fausse impression de fiabilité. Mitigation : afficher l'extrait source à côté de
   la réponse (fait dans l'interface Streamlit), ou passer à un modèle plus fort.
2. **Seuils du garde-fou calibrés sur le golden set** (0 et 2) : risque de sur-ajustement, faute de jeu
   de validation séparé. q013 (question légitime) n'a obtenu que 0,28 avec la formulation brute, très
   près du seuil de refus. Il faudrait 50 à 100 questions supplémentaires pour fixer ces seuils.
3. **Hors corpus proche du domaine** (q033) : une question administrative « Particuliers » qui ressemble
   au vocabulaire des fiches passe le garde-fou et produit une réponse inventée.
4. **Fraîcheur** : instantané du jeu DINUM ; les montants changent chaque année (lois de finances) et il
   n'y a pas de date de mise à jour par fiche. Le système peut donner un seuil périmé avec assurance.
5. **Juge biaisé** : même modèle que le système et peu fiable (60 % d'accord). Les scores du juge seuls
   sous-estiment ou surestiment la qualité.
6. **Petit golden set** : 40 questions, dont 4 par catégorie spéciale. L'intervalle de confiance sur
   0,71 est large (environ ± 0,13).
7. **Injections** : 4/4 réussies, mais la détection repose sur une regex et sur le garde-fou, contournables
   par des formulations nouvelles. Les refus sur la fraude (q038) viennent du score de pertinence, pas
   d'un refus motivé.
8. **Latence** : environ 68 s par question sur ce portable, acceptable pour une démo mais pas pour un
   usage réel sans GPU ou API.

## 6. Pistes (par gain attendu)
1. Supprimer le tour d'outil LLM en local : latence divisée par 2,5, qualité inchangée (mesuré : 0
   reformulation).
2. Comparer avec un LLM API (`--provider openai --tag _openai`) sur la qualité, le coût et la latence
   (bonus du sujet). Le code est prêt, il manque une clé.
3. Découper les chunks par « Cas » plutôt que par fenêtre de mots, pour éviter le mélange
   employé / cadre.
4. Un reranker francophone ou plus gros (`BAAI/bge-reranker-v2-m3`) si un GPU est disponible.
