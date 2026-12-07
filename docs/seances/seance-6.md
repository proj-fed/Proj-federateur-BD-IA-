# Séance 6 : Tests, qualité de code et intégration continue

## 1. Livrables demandés

| # | Exigence (slides S6) | Statut | Où |
|---|---|---|---|
| 1 | Pyramide de tests : unitaires (pipeline RAG), intégration (API), mocks `AsyncMock` / `monkeypatch` | ✅ | `backend/tests/` |
| 2 | `conftest.py`, `test_rag_pipeline.py`, `test_api_endpoints.py` | ✅ | `backend/tests/` |
| 3 | Test SSE avec `httpx.AsyncClient` + `ASGITransport` | ✅ | `test_api_endpoints.py` |
| 4 | `pytest.ini` avec `asyncio_mode = auto` | ✅ | `backend/pytest.ini` |
| 5 | Aucun appel externe non mocké (Qdrant, Ollama, modèles, Redis) | ✅ (les tests n'importent ni torch ni sentence-transformers) | `conftest.py` |
| 6 | Test 422 (validation) | ✅ | `test_api_endpoints.py` |
| 7 | Couverture ≥ 80 % | ✅ 89 % | `pytest --cov` |
| 8 | Zéro avertissement ruff (`ruff check .`, `ruff format --check`) | ✅ | `backend/pyproject.toml` |
| 9 | `mypy app/` avec le plugin `pydantic.mypy` | ✅ 0 erreur | `backend/pyproject.toml` |
| 10 | Suite rapide (< 10 s) | ✅ (voir §3) | |
| 11 | CI GitHub Actions : lint → typecheck → pytest → build Docker, sur push et PR | ✅ | `.github/workflows/ci.yml` |
| 12 | Badge CI vert, README qui explique comment lancer les tests | ✅ | `README.md` §10 |

## 2. Ce qui a été fait

### Les tests

| Fichier | Niveau | Contenu |
|---|---|---|
| `conftest.py` | fixtures | `FakeReranker`, `FakeLLM` (stream de tokens + `usage_metadata`), `FakeQdrant` (requêtes dense / BM25 / code exact), `FakeRedisSearch`, client HTTP `httpx.AsyncClient(transport=ASGITransport(app))`, base SQLite en mémoire (ou PostgreSQL via `TEST_DATABASE_URL`) |
| `test_rag_pipeline.py` | unitaire | fusion RRF (k = 60), recherche hybride, coupure de pertinence, flux d'événements du moteur, refus sans appel au LLM, erreurs, coût, 11 attaques de prompt injection bloquées, aucune question du golden dataset bloquée, cache sémantique, détection de langue, prompt |
| `test_api_endpoints.py` | intégration | 422 (question vide, champ inconnu, `top_k` hors bornes), flux SSE complet (`status`, `sources`, `token`, `done`), persistance PostgreSQL (session, question, chunks cités, audit log), 503 si Qdrant tombe, historique paginé, sessions 404/422, ingestion en tâche de fond + clé API, health, probes `/health/live` et `/health/ready`, feedback, service des PDF |

Toutes les dépendances externes sont remplacées : le reranker, les encodeurs, Qdrant et Ollama par des faux objets (`monkeypatch`), Redis par un faux index. `requirements-dev.txt` n'installe ni torch ni les modèles, donc un appel réel échouerait immédiatement.

### Qualité de code

- **ruff** : règles E, F, W, I (imports), B (bugbear), UP (pyupgrade), ASYNC (appels bloquants dans du code async) ; ligne de 110 caractères.
- **mypy** avec le plugin `pydantic.mypy` sur `app/`.
- **Couverture** : `fail_under = 80` dans `pyproject.toml`, donc `pytest --cov` échoue sous 80 %.

### Pipeline CI (`.github/workflows/ci.yml`)

Sur chaque push vers `main` et chaque pull request :

1. **backend** (service PostgreSQL 16) : `ruff check .` → `ruff format --check .` → `mypy` → `pytest -v --cov` (sur PostgreSQL, pas SQLite) → rapport de couverture en artefact ;
2. **frontend** : `npm ci` → `npm run lint` → `npm run build` (vérification TypeScript) ;
3. **docker** (après les deux premiers) : build des images backend et frontend, validation des fichiers compose et des manifestes Kubernetes.

## 3. Résultats mesurés

| Vérification | Résultat |
|---|---|
| `pytest -v` | **70 tests passés** |
| `pytest --cov` | **89 %** de couverture (seuil 80 %) |
| `ruff check .` / `ruff format --check .` | 0 avertissement / 23 fichiers déjà formatés |
| `mypy` | `Success: no issues found in 19 source files` |
| Durée de la suite | 6,8 s sur une machine au repos (21 s pendant une évaluation Ragas et une ingestion qui occupaient le CPU) |

Les modules les moins couverts sont `main.py` (le lifespan charge les vrais modèles, non exécuté en test) et `core/tracing.py` (client Langfuse réel, désactivé sans clés).

## 4. Script de démo (4 minutes)

### Min 1 — La pyramide

Ouvrir `backend/tests/conftest.py` : montrer `FakeLLM` et `FakeQdrant`, puis la fixture `client` (`ASGITransport`, aucun serveur lancé).

### Min 2 — Les tests en direct

```bash
cd backend
pytest -v                         # 70 passed
pytest --cov                      # TOTAL 89 %, "Required test coverage of 80.0% reached"
```

### Min 3 — Qualité

```bash
ruff check . && ruff format --check .
mypy
```

Puis montrer un test clé : `test_stream_is_sse_with_typed_events` (SSE) et `test_invalid_request_is_422`.

### Min 4 — CI

Ouvrir l'onglet Actions du dépôt GitHub : les trois jobs (backend, frontend, docker) en vert, et le badge du README.

### Plan B

Si le réseau ne permet pas d'ouvrir GitHub : montrer `.github/workflows/ci.yml` et relancer les commandes du §2 en local (aucun service externe requis).
