# Séance 4 : Backend API REST asynchrone, Pydantic v2 et streaming SSE

> Mise à jour après l'audit : le code est maintenant sous `backend/`, l'historique est persisté dans PostgreSQL (séance 4, slide « persistance ») et les chiffres du §3 sont ceux mesurés le jour de l'audit (28 tests à l'époque ; 70 aujourd'hui, voir séance 6).

## 1. Livrables demandés

| # | Livrable | Statut | Où |
|---|---|---|---|
| 1 | Moteur RAG consolidé : `app/services/rag_engine.py` exportant `async query_rag(query) -> AsyncGenerator` | ✅ | `backend/app/services/rag_engine.py` |
| 2 | Golden dataset : `data/benchmark_golden.json`, 15 questions, contextes, réponses de référence | ✅ vérifié par script | `data/benchmark_golden.json`, `scripts/verify_golden.py` |
| 3 | Rapport d'évaluation Ragas archivé | ✅ (voir §5) | `eval/`, `docs/eval/` |
| 4 | API FastAPI + DTOs Pydantic v2 + streaming SSE + Swagger | ✅ | `backend/app/main.py`, `backend/app/api/routes.py`, `backend/app/schemas.py` |

## 2. Architecture du code

```
backend/app/
├── main.py              application FastAPI : lifespan (chargement des modèles), CORS, handler d'erreurs global
├── schemas.py           DTOs Pydantic v2 : QueryRequest, QueryResponse, événements SSE typés, Health, History
├── core/config.py       paramètres (pydantic-settings, variables d'environnement / .env)
├── api/
│   ├── routes.py        routeurs : /health, /api/v1/chat/stream, /api/v1/chat/sync, /api/v1/history
└── services/
    ├── rag_engine.py    orchestrateur : query_rag() -> événements sources / token / done / error
    ├── retrieval.py     recherche hybride Qdrant (dense + BM25, RRF) + cross-encoder + coupure de pertinence
    ├── prompt.py        prompt ancré : règles en message système, documents et question encadrés
    └── language.py      détection de langue EN / FR
```

**Pipeline d'une requête** : détection de langue → recherche hybride Qdrant (préfetch dense + préfetch BM25 + préfetch « code exact » si la question contient un code OBD, fusion RRF, top 30) → reranking cross-encoder `mmarco-mMiniLMv2-L12-H384-v1` → coupure relative (on écarte les chunks à plus de 4,0 points du meilleur) → top 6 → prompt ancré → `ChatOllama.astream` (Mistral 7B) → événements SSE. Si rien n'est retrouvé, la phrase de refus est renvoyée **sans appeler le LLM**.

### Contrat d'interface (conforme à la slide 8)

| Méthode | Endpoint | Entrée | Sortie |
|---|---|---|---|
| GET | `/health` (et `/api/v1/health`) | — | `HealthResponse` : état de Qdrant (nombre de points) et d'Ollama (modèle présent) |
| POST | `/api/v1/chat/stream` | `QueryRequest` | `text/event-stream` : `sources`, `token`…, `done` (ou `error`) |
| POST | `/api/v1/chat/sync` | `QueryRequest` | `QueryResponse` (réponse complète, sources, latences) ; 503 si Qdrant/LLM indisponible |
| GET | `/api/v1/history?limit=10&offset=0` | pagination validée (`limit` 1–100, `offset` ≥ 0) | `HistoryPage` |

### DTOs Pydantic v2

- `QueryRequest` : `question` (3 à 1000 caractères, espaces retirés), `language` ∈ `auto | en | fr`, `extra="forbid"` (tout champ inconnu → 422).
- Événements typés avec discriminant `type` : `SourcesEvent` (texte du chunk, fichier, page, score du reranker), `TokenEvent`, `DoneEvent` (réponse, refus, chunks cités, latences par étape, tokens), `ErrorEvent`.
- `QueryResponse`, `HealthResponse`, `HistoryPage`, `ErrorResponse` : toutes les réponses sont typées et documentées dans OpenAPI.

### Asynchronisme et gestion des erreurs

- Tous les handlers sont `async def`. Les calculs CPU (embeddings, client Qdrant, cross-encoder) tournent dans des threads (`asyncio.to_thread`) et le LLM est consommé en streaming (`astream`) : **la boucle d'événements n'est jamais bloquée**, une requête qui attend Ollama n'empêche pas les autres d'être servies.
- `/health` interroge Qdrant et Ollama **en parallèle** (`asyncio.gather`).
- Les modèles sont chargés une seule fois au démarrage (`lifespan`), hors de la boucle d'événements.
- Erreurs : validation → 422 détaillé ; Qdrant/LLM indisponible → événement SSE `error` (stream) ou HTTP 503 (sync) ; toute autre exception → JSON normalisé `{"error": "internal_error", ...}`, **jamais de stack trace** envoyée au client.
- CORS limité à `http://localhost:3000` (le futur frontend), méthodes GET/POST/OPTIONS.

## 3. Résultats mesurés (poste de dev : CPU + RTX 2050 4 Go, Mistral 7B via Ollama)

| Vérification | Résultat mesuré |
|---|---|
| `GET /health` | `{"status":"ok","qdrant":"ok (3580 points)","ollama":"ok"}` |
| `POST /api/v1/chat/stream` avec `{"question": ""}` | **422** |
| `{"question": "hi", "language": "de", "foo": 1}` | **422** avec 3 erreurs : `string_too_short`, `literal_error`, `extra_forbidden` |
| `curl -N` sur « What does P0420 mean? » | `sources` (P0420 en rang 1, score reranker +9,76) puis tokens un par un puis `done` ; **9,9 s** au total |
| Même question via `scripts/ask.py` | retrieval 2,3 s, rerank 0,9 s, **TTFT 5,1 s**, total 12,5 s, réponse citée `(obd_codes.json, P0420)` |
| Question FR « Comment vérifier le niveau d'huile moteur ? » | réponse correcte en français (procédure p.371) ; TTFT 14,7 s, total 68,9 s (343 tokens générés) |
| `pytest` | **28 tests passés en 0,53 s** (LLM, Qdrant et reranker mockés, aucun appel réseau) |

**SLA** : les objectifs TTFT < 800 ms et P95 < 3,5 s de la fiche de cadrage supposent un LLM servi sur GPU. Sur ce poste, Mistral 7B tourne majoritairement sur CPU : le TTFT mesuré est de 5 à 15 s selon la taille du contexte. Le streaming SSE est justement ce qui rend cette latence acceptable : les sources s'affichent après ~3 s et le texte arrive progressivement.

## 4. Script de démo (4 minutes)

### Préparation (avant l'audit, 5 min)

```bash
docker compose up -d                          # Qdrant
# Ollama doit tourner (icône dans la barre des tâches) ; pré-charger le modèle :
ollama run mistral:7b-instruct "ok"
uvicorn app.main:app --app-dir backend --port 8000    # attendre "Application startup complete"
```
Ouvrir http://localhost:8000/docs dans le navigateur et un terminal **Git Bash** à la racine du dépôt.
Faire une requête de chauffe (la première génération charge le modèle en mémoire) :
`curl -sN -X POST localhost:8000/api/v1/chat/stream -H "Content-Type: application/json" --data @scripts/demo/p0420.json > /dev/null`

### Min 1 — Architecture du code
Ouvrir dans l'éditeur, dans cet ordre :
1. `backend/app/schemas.py` : `QueryRequest` (min/max, `Literal`, `extra="forbid"`) et les événements typés avec discriminant `type`.
2. `backend/app/api/routes.py` : les 4 routes, `StreamingResponse(..., media_type="text/event-stream")`, la fonction `_sse()`.
3. `backend/app/services/rag_engine.py` : `query_rag` (async generator), `asyncio.to_thread` pour le CPU, `llm.astream` pour le LLM.
4. `backend/app/main.py` : `lifespan`, CORS, handler d'exceptions global.

### Min 2 — Swagger
1. http://localhost:8000/docs → montrer les 4 endpoints et les schémas en bas de page.
2. `GET /health` → Try it out → Execute : `qdrant: ok (3580 points)`, `ollama: ok`.
3. `POST /api/v1/chat/stream` → Try it out → body `{"question": ""}` → **422**. Puis `{"question": "hi", "language": "de", "top_k": 50}` → **422** avec trois erreurs précises.
4. (optionnel) `POST /api/v1/chat/sync` avec `{"question": "What does P0420 mean?"}` → 200, `QueryResponse` complète avec sources et latences.

### Min 3 — Streaming en direct
```bash
curl -N -X POST localhost:8000/api/v1/chat/stream -H "Content-Type: application/json" --data @scripts/demo/p0420.json
```
À montrer : l'événement `sources` arrive d'abord (chunk P0420, score du reranker), puis les `token` s'affichent un par un, puis `done` avec la réponse complète, la citation `(obd_codes.json, P0420)`, et les latences par étape (`retrieval_ms`, `rerank_ms`, `ttft_ms`, `total_ms`).

Variante en français (plus longue, ~1 min) : `--data @scripts/demo/huile_fr.json`.
Invalide en ligne de commande : `curl -s -X POST localhost:8000/api/v1/chat/stream -H "Content-Type: application/json" --data @scripts/demo/invalid.json` → 422.
Puis `curl -s "localhost:8000/api/v1/history?limit=5"` : la requête est enregistrée.

> PowerShell : utiliser `curl.exe` (et non `curl`, qui est un alias d'`Invoke-WebRequest`), avec les mêmes arguments.

### Min 4 — Questions / réponses (points à avoir en tête)
- **Pourquoi async ?** L'appel au LLM dure plusieurs secondes ; un serveur synchrone bloquerait un worker par requête. Avec ASGI, pendant qu'une requête attend Ollama, la boucle d'événements sert les autres. Le CPU (embeddings, reranker) est déporté dans des threads pour ne pas geler la boucle.
- **Concurrence** : plusieurs clients peuvent streamer en même temps ; Ollama traite les générations dans sa propre file. Si un client se déconnecte, le générateur est annulé (`CancelledError`) et la génération s'arrête.
- **Pourquoi SSE plutôt que WebSocket ?** Flux unidirectionnel serveur → client, HTTP standard, `text/event-stream`, traverse proxies et pare-feux, reconnexion native.
- **Pourquoi Pydantic v2 ?** Validation compilée en Rust, rejet 422 avant d'atteindre le moteur, schéma OpenAPI généré automatiquement.
- **Hallucinations** : prompt ancré (règles en message système, documents encadrés), citation obligatoire, refus sans appel LLM si rien de pertinent, température 0,1.

### Plan B si Ollama est lent ou bloqué
- Toujours utiliser la question **P0420** (contexte d'1 seul chunk après coupure : TTFT ~5 s).
- Si Ollama ne répond pas : le stream envoie quand même l'événement `sources` puis un événement `error` propre (pas de crash) — c'est une démonstration de la gestion d'erreurs.
- Montrer `python -m pytest -v` : 28 tests (SSE, 422, erreurs, coupure, refus) en moins d'une seconde, sans réseau.
- `python scripts/ask.py "What does P0420 mean?" --sources-only` : montre retrieval + reranking sans LLM.

## 5. Évaluation Ragas (livrable 3)

Le golden dataset (15 questions : 3 codes OBD, 3 intervalles d'entretien, 3 procédures, 4 symptômes, 2 hors périmètre ; 10 EN / 5 FR) est vérifié contre les PDF et le JSON :
```bash
python scripts/verify_golden.py --collection manuals_256   # "All checks passed."
```
L'exécution Ragas complète (juge `qwen2.5:14b` distinct du générateur, 15 questions) prend 1 à 2 h sur ce poste. Résultats bruts : `eval/results/run_20261207_200137.json` ; rapport : `docs/eval/ragas_report.md`. Faithfulness 0,689 (cible 0,85 non atteinte), Answer relevancy 0,876, Context precision 0,808, Context recall 0,846, Recall@6 92 %, MRR 0,821. Analyse détaillée dans `docs/seances/seance-3.md` §3 et `templates/fiche_evaluation_ia.md`.
