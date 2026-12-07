# Séance 3 : Recherche hybride, reranking et évaluation (Ragas)

## 1. Livrables demandés

| # | Exigence (slides S3) | Statut | Où |
|---|---|---|---|
| 1 | Recherche hybride : dense top-20 + BM25 top-20 → fusion RRF (k = 60) → top-30 → cross-encoder → top-k | ✅ | `backend/app/services/retrieval.py` |
| 2 | Démo comparée : ordre hybride puis ordre reranké, sur une question piège | ✅ | `scripts/ask.py --compare` |
| 3 | Golden dataset : `question`, `ground_truth`, `ground_truth_contexts` (ids de chunks) | ✅ 15 questions, vérifiées par script | `data/benchmark_golden.json`, `scripts/verify_golden.py` |
| 4 | Évaluation Ragas, 4 métriques, Faithfulness ≥ 0,85 | ✅ exécutée ; Faithfulness 0,689, cible non atteinte (§3) | `eval/run_eval.py`, `docs/eval/ragas_report.md` |
| 5 | Fiche d'évaluation `templates/fiche_evaluation_ia.md` | ✅ | `templates/fiche_evaluation_ia.md` |
| 6 | Trace Langfuse : entrée et variables de session, temps de vectorisation, candidats et scores de la recherche hybride et du rerank, prompt système complet, tokens et coût USD, TTFT, export asynchrone | ✅ dans le code ; désactivé tant qu'aucune clé n'est fournie (§2) | `backend/app/core/tracing.py`, `rag_engine.py` |

## 2. Ce qui a été fait

### Pipeline de recherche

```
question ──▶ détection de langue ──▶ encodage dense ║ encodage BM25      (en parallèle, asyncio.gather)
         ──▶ Qdrant : dense top-20 ║ BM25 top-20 ║ code OBD exact    (3 requêtes concurrentes)
         ──▶ fusion RRF k = 60 : score(d) = Σ 1 / (60 + rang(d))  ──▶ 30 candidats
         ──▶ cross-encoder mmarco-mMiniLMv2-L12-H384-v1 (multilingue) ──▶ tri
         ──▶ coupure relative : on garde les chunks à moins de 4,0 points du meilleur, 6 au plus
```

- **Pourquoi RRF** : les scores cosinus (0–1) et BM25 (non bornés) ne sont pas comparables ; RRF n'utilise que les rangs. k = 60 amortit l'avantage du rang 1.
- **Pourquoi un cross-encoder** : il lit la question et le chunk ensemble, donc il juge la pertinence beaucoup mieux qu'une distance entre deux vecteurs. Il est lent (une passe de modèle par paire), d'où son usage sur 30 candidats seulement.
- **Code OBD exact** : si la question contient un code (regex `[PBCU]\d{4}`), une 3e requête filtre `chunk_id = code`. Le code est ainsi toujours candidat, même noyé dans une phrase longue.
- **Pas de seuil absolu** : les scores du meilleur chunk pour les questions hors sujet (−0,18 et −1,96) chevauchent ceux de vraies questions (−0,17). Une coupure absolue refuserait de bonnes réponses ; la coupure est donc relative au meilleur score.

### Détection d'hallucinations (anti-hallucination en 4 couches)

1. **Refus sans LLM** : si aucun chunk ne passe la coupure, la phrase de refus est renvoyée directement.
2. **Prompt ancré** : règles dans le message système, documents et question encadrés par des balises, citation `(fichier, p.N)` obligatoire, température 0,1.
3. **Garde-fous d'entrée** : les tentatives de prompt injection sont bloquées avant la recherche (voir le red-team, séance 7).
4. **Mesure** : la Faithfulness de Ragas vérifie que chaque affirmation de la réponse est soutenue par les contextes retrouvés ; le juge (`qwen2.5:14b`) est un modèle différent du générateur (Mistral 7B).

### Golden dataset

15 questions (3 codes OBD, 3 intervalles d'entretien, 3 procédures, 4 symptômes, 2 hors périmètre ; 10 EN, 5 FR). Chaque contexte est un passage copié tel quel du corpus et vérifié par `scripts/verify_golden.py`. `ground_truth_contexts` liste les `chunk_id` de la collection qui contiennent la réponse ; ils sont régénérés après chaque ré-ingestion :

```bash
python scripts/verify_golden.py --collection manuals_256 --fill-ids
python scripts/verify_golden.py --collection manuals_256        # "All checks passed."
```

### Traçabilité Langfuse

Une trace par question, avec des spans `guardrail`, `retrieval` (temps d'encodage, candidats avec scores dense / BM25 / RRF), `rerank` (scores cross-encoder et chunks gardés par la coupure) et `generation` (prompt système complet, modèle, tokens entrée / sortie, coût USD, heure du premier token donc TTFT). L'envoi est asynchrone (le SDK met en file et envoie en tâche de fond ; `flush()` à l'arrêt de l'API). Sans `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`, un objet neutre remplace le client et rien n'est envoyé. Pour l'activer, renseigner ces clés et `LANGFUSE_HOST` dans `.env` (Langfuse auto-hébergé ou cloud).

## 3. Résultats mesurés

Run `eval/results/run_20261207_200137.json` : 15 questions (13 dans le périmètre, 2 hors périmètre), générateur `mistral:7b-instruct`, juge Ragas `qwen2.5:14b`, 13/13 questions notées sans erreur du juge. Rapport complet : `docs/eval/ragas_report.md`.

| KPI | Cible | Mesuré | Statut |
|---|---|---|---|
| Recall@6 (passage de réponse dans les chunks envoyés au LLM) | ≥ 80 % | 92 % (12/13) | atteint |
| MRR après rerank | ≥ 0,60 | 0,821 | atteint |
| Code OBD exact au rang 1 | 100 % | 100 % | atteint |
| Faithfulness (Ragas) | ≥ 0,85 | 0,689 | **non atteint** |
| Answer relevancy (Ragas) | ≥ 0,80 | 0,876 | atteint |
| Context precision / context recall (Ragas) | — | 0,808 / 0,846 | — |
| Refus corrects hors périmètre / faux refus | 100 % / 0 % | 100 % / 0 % | atteint |
| Recherche hybride (moyenne) / rerank (moyenne) | — | 279 ms / 1,4 s | — |
| TTFT p50 / p95 (LLM sur CPU) | < 800 ms (GPU) | 3,9 s / 5,7 s | **non atteint** |
| Latence totale p50 / p95 | P95 < 3,5 s (GPU) | 16,8 s / 70,3 s | **non atteint** |

**Effet du reranker** : sur les mêmes questions, l'ordre hybride seul donne MRR 0,782 ; après le cross-encoder, 0,821, et hit@1 passe à 77 %. Le gain vient de g09 (rang 3 → 1) et g11 (rang 2 → 1) ; g05 recule (rang 1 → 3), le cross-encoder préférant la ligne « conditions sévères » du tableau d'entretien.

**Run précédent** (`run_20261207_172611.json`, ingestion sans les lignes de tableaux) : Recall@6 69 %, MRR 0,69, Faithfulness 0,666, Answer relevancy 0,835. Les lignes de tableaux d'entretien (`chunk_kind: table_row`) ont fait remonter les questions d'intervalle g04–g06.

**Ce qui ne va pas encore (constaté, non corrigé)** :

- **Faithfulness 0,689 < 0,85.** Trois réponses tirent la moyenne vers le bas : g02 (0,0 — la réponse sur P0171 cite le manuel p.325 au lieu de `obd_codes.json`), g04 (0,25 — l'intervalle de 30 000 miles est juste mais le juge ne retrouve pas toutes les phrases ajoutées autour), g10 (0,2 — passage de réponse non retrouvé, la réponse est en partie générique). Le juge local 14B est aussi plus sévère et moins stable qu'un juge plus gros ; les scores par question sont à lire avec cette réserve.
- **g05 (bougies)** : la réponse donne 60 000 miles (ligne « conditions sévères » p.548) au lieu de 100 000 miles (intervalle normal).
- **g06 (FR, permutation des pneus)** : bonne valeur (5 000 mi / 8 000 km), mais une des deux citations pointe la page du manuel anglais.
- **g10 (voyant de batterie)** : le passage de réponse n'est pas dans les candidats ; c'est la seule perte de Recall@6.
- **Latence** : sur ce poste, le LLM tourne surtout sur CPU (RTX 2050, 4 Go). Recherche + rerank ≈ 1,7 s avant le début du stream, au-dessus de l'objectif de 1,2 s ; le rerank (30 paires sur CPU) en est la plus grosse part.

## 4. Script de démo (4 minutes)

### Min 1 — Code de fusion

Ouvrir `backend/app/services/retrieval.py` : `rrf_fuse()` (10 lignes), puis `hybrid_search()` (les trois requêtes en `asyncio.gather`), puis `rerank()` et `apply_cutoff()`.

### Min 2 — Ordre hybride puis ordre reranké (question piège)

```bash
python scripts/ask.py "My engine light is on and the scanner shows P0171, what should I do?" --compare --sources-only
```

Résultat attendu : la liste hybride (rang RRF, cosinus) puis la liste reranquée avec `KEPT` / `cut` et « was #n ». Le piège : la phrase est longue et le code est noyé dans des mots courants ; la requête « code exact » et le cross-encoder ramènent `P0171: System too Lean (Bank 1)` au rang 1.

### Min 3 — Métriques

Ouvrir `docs/eval/ragas_report.md` : tableau des KPIs (Faithfulness, Answer relevancy, Context precision / recall, Recall@6, MRR, latences p50 / p95), puis le détail par question.

### Min 4 — Questions / réponses

- **Hallucinations** : voir les 4 couches du §2.
- **SLA < 1,2 s avant le stream** : sur ce poste (LLM sur CPU) les sources arrivent après la recherche + le reranking ; le premier token dépend du LLM. Le streaming affiche les sources et les étapes immédiatement, ce qui rend l'attente lisible ; l'objectif chiffré suppose un GPU.

### Plan B

Si Ollama est lent : `--sources-only` montre recherche et reranking sans LLM ; les résultats Ragas sont déjà archivés dans `eval/results/`.
