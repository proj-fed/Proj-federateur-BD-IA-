# Fiche d'évaluation IA — Vehicle Diagnostics & Maintenance Assistant

Run évalué : `eval/results/run_20261207_200137.json` (7 décembre 2026). Rapport détaillé : `docs/eval/ragas_report.md`.

## 1. Système évalué

| Élément | Valeur |
|---|---|
| Corpus | Manuels du propriétaire Ford F-150 2017 (EN, FR) + 469 codes OBD-II |
| Collection Qdrant | `manuals_256` : 3 617 points (1 357 chunks EN, 1 791 chunks FR dont lignes de tableaux, 469 codes) |
| Embedding | `paraphrase-multilingual-MiniLM-L12-v2` (384 d, cosinus) + BM25 (fastembed) |
| Recherche | dense top-20 + BM25 top-20 + code OBD exact → RRF (k = 60) → 30 candidats |
| Reranker | cross-encoder `mmarco-mMiniLMv2-L12-H384-v1`, coupure relative (marge 4,0), 6 chunks au plus |
| Générateur | `mistral:7b-instruct` (Ollama), température 0,1 |
| Juge Ragas | `qwen2.5:14b` (modèle différent du générateur) |
| Matériel | Windows 11, CPU + RTX 2050 4 Go (LLM surtout sur CPU) |

## 2. Jeu d'évaluation

15 questions (`data/benchmark_golden.json`) : 3 codes OBD, 3 intervalles d'entretien, 3 procédures, 4 symptômes, 2 hors périmètre ; 10 EN, 5 FR. Chaque triplet a `question`, `ground_truth` (réponse de référence rédigée à la main) et `ground_truth_contexts` (identifiants de chunks), vérifiés par `scripts/verify_golden.py`.

## 3. Métriques

| Métrique | Cible | Mesuré | Statut |
|---|---|---|---|
| Faithfulness (Ragas) | ≥ 0,85 | 0,689 | non atteint |
| Answer relevancy (Ragas) | ≥ 0,80 | 0,876 | atteint |
| Context precision (Ragas) | — | 0,808 | — |
| Context recall (Ragas) | — | 0,846 | — |
| Recall@6 (passage de réponse envoyé au LLM) | ≥ 80 % | 92 % | atteint |
| MRR après rerank (hybride seul) | ≥ 0,60 | 0,821 (0,782) | atteint |
| Code OBD exact au rang 1 | 100 % | 100 % | atteint |
| Refus hors périmètre / faux refus | 100 % / 0 % | 100 % / 0 % | atteint |

## 4. Latence (SLA)

| Mesure | Cible | Mesuré |
|---|---|---|
| Recherche hybride (moyenne) | — | 279 ms |
| Rerank (moyenne, 30 paires sur CPU) | — | 1,4 s |
| Avant le stream (recherche + rerank) | < 1,2 s | ≈ 1,7 s |
| TTFT p50 / p95 | < 800 ms (GPU) | 3,9 s / 5,7 s |
| Latence totale p50 / p95 | P95 < 3,5 s (GPU) | 16,8 s / 70,3 s |

Les cibles de latence supposent un GPU ; sur ce poste elles ne sont pas atteintes.

## 5. Analyse des erreurs

| Question | Constat | Cause |
|---|---|---|
| g02 (P0171, FR) | Faithfulness 0,0 | la réponse cite le manuel p.325 au lieu de `obd_codes.json` |
| g05 (bougies) | 60 000 miles au lieu de 100 000 | ligne « conditions sévères » du tableau p.548 classée devant l'intervalle normal |
| g06 (pneus, FR) | valeur juste, une citation vers le manuel anglais | chunks EN et FR mélangés dans le contexte |
| g10 (voyant batterie) | passage de réponse non retrouvé | seule perte de Recall@6 |

## 6. Détection d'hallucinations

1. Refus sans appel au LLM si aucun chunk ne passe la coupure du reranker.
2. Prompt ancré : règles en message système, documents balisés, citation `(fichier, p.N)` obligatoire.
3. Garde-fous d'entrée contre la prompt injection (red-team, couche garde-fous seule : 24/24 cas réussis, soit 20 attaques bloquées et 4 questions légitimes acceptées).
4. Mesure par Faithfulness (Ragas) avec un juge distinct du générateur.

## 7. Pistes

- Préférer la langue de la question au moment de choisir les chunks (g06).
- Signaler au LLM la différence entre intervalle normal et conditions sévères dans les lignes de tableaux (g05).
- GPU pour le LLM et le reranker afin d'approcher les cibles de latence.
