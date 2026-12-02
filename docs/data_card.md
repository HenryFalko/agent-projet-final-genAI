# Data card : fiches Service-Public.fr « Entreprendre »

## Source
- **Jeu de données** : Fiches pratiques Service-Public.fr, version pré-traitée publiée par la DINUM
  (`AgentPublic/service-public` sur Hugging Face, config `latest`, fichier `service_public_part_0.parquet`),
  issue de data.gouv.fr. Licence : **Etalab 2.0** (Licence Ouverte).
- **Ce qu'on en garde** : seulement le **texte** et les métadonnées (`doc_id`, titre, type, thèmes, URL,
  sections). Le découpage DINUM (chunks de 1 024 tokens bge-m3, sans recouvrement) et leurs embeddings
  bge-m3 **ne sont pas utilisés** : on reconstitue chaque fiche puis on applique notre propre chunking.

## Sélection (531 fiches)
| Étape | Volume |
|---|---|
| Parquet brut | 36 174 chunks / 3 565 fiches (Particuliers et Entreprendre) |
| Fiches du site `entreprendre.service-public.gouv.fr` | 749 |
| Ayant au moins un des thèmes *Étapes de vie, Fiscalité, Ressources humaines, Comptabilité - Facturation, Financement* | 532 |
| Après filtre qualité (≥ 50 mots) | **531** |

**Pourquoi ce sous-ensemble ?** Il correspond au public visé (créateurs, indépendants, premiers employeurs)
et reste cohérent. Les fiches portant uniquement sur l'environnement, la réglementation sectorielle
(conditions d'accès à un métier) ou les baux ont été exclues : elles sortent du cœur du sujet
« créer et gérer son entreprise ».

Types de fiches : 414 « Fiche pratique », 104 « Question-réponse », 13 « Comment faire si… ».
Les identifiants suivent le format `F` + nombre (ex. `F21746`) et l'URL est
`https://entreprendre.service-public.gouv.fr/vosdroits/<doc_id>`.

## Analyse rapide
- Longueur des fiches : médiane de 1 693 mots (P25 = 966, P75 = 3 100, max = 13 898). La distribution
  a une **longue traîne** : certaines fiches sont des guides complets (formes de société, TVA).
- Structure : chaque fiche est découpée en sections (`context` = chemin de titres), souvent avec des
  variantes « Cas … » (par exemple *Cas Employé ou ouvrier* / *Cas Cadre*) qui changent les chiffres.
  Ce point est crucial pour le RAG : une réponse correcte dépend souvent du bon « cas ».
- Thèmes (une fiche peut en avoir plusieurs) : Étapes de vie 234, Fiscalité 204, Ressources humaines 192,
  Fonctionnement de l'entreprise 77, Comptabilité - Facturation 66, etc.
- Données **datées** : beaucoup de montants valent « pour 2026 » (seuils de TVA, jours fériés…).
  Le parquet ne fournit pas de date de mise à jour par fiche, ce qui limite le filtrage temporel.

## Nettoyage
- Normalisation Unicode NFC, espaces insécables → espaces, apostrophes typographiques → `'`.
- Suppression des espaces parasites avant la ponctuation (`" ."`, `"( "`) dus à l'extraction XML.
- Le texte boilerplate « Voici une liste de différentes questions… » est remplacé par « Questions traitées : ».
- Reconstitution des sections : les fragments consécutifs ayant le même chemin de section sont fusionnés.
- Déduplication des chunks identiques au sein d'une fiche, et suppression des chunks de moins de 8 mots.

## Chunking (notre choix)
- **Par section, puis par fenêtres de paragraphes** : cible de 220 mots (max 300), recouvrement de 40 mots.
  Les paragraphes trop longs sont redécoupés par phrases.
- **Texte indexé contextualisé** : `titre — chemin de section` + contenu. On injecte ainsi le « Cas … »
  et le titre dans chaque chunk, ce qui aide à la fois BM25 et l'embedding.
- Justification :
  1. Le modèle d'embedding (`multilingual-e5-small`) est limité à 512 tokens : des chunks d'environ
     220 mots (≈ 350 tokens) tiennent sans troncature, contrairement aux chunks DINUM de 1 024 tokens.
  2. Des chunks plus petits donnent des citations plus précises et un contexte plus court pour un petit
     LLM local sur CPU (le coût du prompt domine la latence).
  3. Respecter les frontières de section évite de mélanger deux « Cas » aux chiffres différents.
- Résultat : **9 993 chunks**, 144 mots en moyenne, 18,8 chunks par fiche en moyenne.

## Limites connues
- Instantané du dataset de la DINUM : les montants peuvent évoluer (lois de finances).
- Pas de date de dernière mise à jour par fiche dans la source, donc pas de filtre « depuis 2024 ».
- Certains renvois vers d'autres fiches (simulateurs, formulaires) ne sont pas dans le corpus.
