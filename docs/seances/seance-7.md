# Séance 7 : Conteneurisation multi-stage, Kubernetes et soutenance finale

## 1. Livrables demandés

| # | Exigence (slides S7) | Statut | Où |
|---|---|---|---|
| 1 | Dockerfile backend multi-stage : builder (`build-essential`, `pip install --prefix=/install`) → runtime `python:3.11-slim` qui copie `/install`, `USER 10001`, uvicorn | ✅ | `backend/Dockerfile` |
| 2 | Uvicorn multicœur | ✅ `--workers ${WEB_CONCURRENCY}` (2 par défaut) | `backend/Dockerfile` |
| 3 | Frontend Next.js en mode standalone, non-root | ✅ | `frontend/Dockerfile`, `next.config.ts` |
| 4 | `docker compose -f docker-compose.prod.yml up --build -d` : tous les services `healthy`, app sur :3000, API sur :8000/docs | ⚠️ fichier écrit et validé, non lancé en local (place disque, voir §3) | `docker-compose.prod.yml` |
| 5 | K8s : Ingress (`/api/*` → backend, `/*` → frontend, TLS) | ✅ | `k8s/ingress.yaml` |
| 6 | K8s : frontend Deployment 2 replicas ; backend Deployment + HPA 2–8 à CPU > 70 % | ✅ | `k8s/frontend.yaml`, `k8s/backend.yaml` |
| 7 | K8s : Qdrant et PostgreSQL en StatefulSet avec PVC | ✅ | `k8s/qdrant.yaml`, `k8s/postgres.yaml` |
| 8 | Probes liveness / readiness, ConfigMap / Secret, RollingUpdate | ✅ | `k8s/*.yaml`, `/health/live`, `/health/ready` |
| 9 | Checklist avant soutenance (slide 9) | ✅ (voir §4) | |

## 2. Ce qui a été fait

### Image backend (3 étapes)

1. **builder** : `python:3.11-slim` + `build-essential`, installe torch (build CPU) puis `requirements.txt` dans `/install`.
2. **models** : télécharge une fois l'encodeur dense, le cross-encoder et BM25 (EN + FR) dans `/models`. Un pod créé par l'HPA est donc prêt sans télécharger 1 Go au démarrage.
3. **runtime** : `python:3.11-slim`, copie `/install` et `/models`, sans compilateur ni cache pip, `USER 10001`, mode hors ligne (`HF_HUB_OFFLINE=1`), `HEALTHCHECK` sur `/health/live`.

Taille : non mesurée en local (voir §3) ; elle sera loin des 320 Mo cités en exemple dans la slide, parce que l'image embarque PyTorch (CPU) et trois modèles d'IA. Sans modèles, une API FastAPI seule tiendrait sous 320 Mo ; ici, le multi-stage retire les compilateurs mais pas le poids des modèles. Pour réduire, il faudrait passer les modèles en ONNX (sans torch) ou les monter depuis un volume.

### `docker-compose.prod.yml`

- Qdrant et PostgreSQL sont sur `backend-net`, un réseau **interne** (`internal: true`) : aucun port publié, aucune sortie possible.
- Seuls le frontend (:3000) et l'API (:8000) publient un port, sur `127.0.0.1`.
- Le LLM tourne dans Ollama sur l'hôte (GPU), joint via `host.docker.internal:11434`.
- Le mot de passe PostgreSQL est obligatoire (`${POSTGRES_PASSWORD:?...}`) et vient du `.env`, jamais du fichier compose.
- Ordre de démarrage par `depends_on: condition: service_healthy`.

### Kubernetes (`k8s/`, `kubectl apply -k k8s/`)

```
Ingress nginx (TLS)  ── /api ──▶ Service backend ──▶ Deployment backend (HPA 2–8, CPU 70 %)
                     └─ /    ──▶ Service frontend ──▶ Deployment frontend (2 replicas)
backend ──▶ Service qdrant   ──▶ StatefulSet qdrant   + PVC 5 Gi
        ──▶ Service postgres ──▶ StatefulSet postgres + PVC 2 Gi
```

- **Probes** : `startupProbe` (le chargement des modèles prend jusqu'à ~1 min), `readinessProbe` sur `/health/ready` (503 si Qdrant ou PostgreSQL ne répond pas ; Ollama est signalé mais non bloquant), `livenessProbe` sur `/health/live`.
- **RollingUpdate** avec `maxUnavailable: 0` : la capacité ne baisse jamais pendant une mise à jour ; `terminationGracePeriodSeconds: 40` laisse finir les réponses SSE en cours.
- **HPA** : `averageUtilization: 70` sur le CPU demandé (1 cœur par pod), fenêtre de stabilisation de 5 min à la baisse (un pod coûte ~1 min de chargement de modèles).
- **Ingress** : `proxy-buffering: off` et timeouts de 300 s, indispensables au SSE derrière nginx (le backend envoie aussi `X-Accel-Buffering: no`).
- **ConfigMap** pour la configuration, **Secret** pour le mot de passe, l'URL de base de données et les clés (modèle `secret.example.yaml`, valeurs réelles jamais versionnées).
- Le frontend K8s est construit avec `NEXT_PUBLIC_API_URL` vide : le navigateur appelle `/api/v1` sur le même hôte et l'Ingress route vers le backend.

Les manifestes sont validés (`kubectl kustomize k8s`, aussi en CI) ; ils n'ont pas été déployés sur un cluster réel.

## 3. Résultats mesurés

| Vérification | Résultat |
|---|---|
| `docker build --no-cache` frontend | OK, image **330 Mo** (Next.js standalone, Node 22 Alpine, utilisateur 10001) |
| `docker build` backend | build lancé : la résolution choisit bien `torch-2.15.0+cpu` (209 Mo) ; non terminé en local (disque du poste de dev plein : les couches torch + modèles occupent plusieurs Go) ; **construite avec succès par le job `docker` de la CI GitHub** (14 min, run 47907269118) |
| `docker compose -f docker-compose.prod.yml config` | valide |
| `kubectl kustomize k8s` | valide (12 objets) |
| `docker compose -f docker-compose.prod.yml up --build -d` | **non exécuté en local** pour la même raison (place disque) ; à faire sur la machine de soutenance, avec au moins 10 Go libres |

Bug corrigé pendant le build : deux appels `pip install --prefix` successifs réinstallaient torch en version CUDA depuis PyPI (plusieurs Go avec `triton` et les bibliothèques NVIDIA), car le second appel ne voit pas `/install`. Un seul appel avec l'index CPU en `--extra-index-url` règle le problème.

Docker Scout signale 5 vulnérabilités « high » sur l'image de base `python:3.11-slim` (paquets Debian), pas sur le code du projet. À surveiller : reconstruire régulièrement pour récupérer les correctifs de l'image de base.

## 4. Soutenance finale (30 min)

### Checklist avant de commencer

```bash
cp .env.example .env                                     # mettre POSTGRES_PASSWORD
docker compose -f docker-compose.prod.yml up --build -d
docker compose -f docker-compose.prod.yml ps             # tous "healthy"
ollama run mistral:7b-instruct "ok"                      # LLM chargé
```

- http://localhost:3000 : poser une question test, vérifier le flux et les badges cliquables.
- http://localhost:8000/docs ouvert dans un onglet.
- Un terminal prêt : `cd backend && pytest -v`.
- Le dépôt GitHub ouvert sur l'onglet Actions (workflow vert).

### 10 min — Pitch architecture

1. Cas d'usage : assistant de diagnostic et d'entretien bilingue, manuels F-150 2017 + 469 codes OBD-II, citations obligatoires, refus hors périmètre.
2. Choix : recherche hybride dense + BM25 fusionnée par RRF (k = 60), cross-encoder multilingue, coupure de pertinence, FastAPI async + SSE, PostgreSQL pour l'historique et l'audit.
3. Métriques : rapport Ragas (`docs/eval/ragas_report.md`), golden dataset, latences par étape, red-team. Annoncer honnêtement ce qui n'atteint pas la cible et pourquoi (TTFT sur CPU).

### 10 min — Démo live

1. Question complexe dans l'UI conteneurisée (par exemple « My scanner shows P0171 and the engine runs rough, what should I check? »).
2. Montrer le streaming, les étapes, puis ouvrir une citation dans le drawer (PDF à la page).
3. `pytest -v` en direct, puis le workflow CI vert sur GitHub.

### 10 min — Questions du jury (à préparer)

- **Event loop** : pourquoi rien ne bloque (CPU dans `to_thread`, LLM en `astream`, `asyncio.gather` pour les recherches).
- **HNSW** : graphe de proximité à plusieurs niveaux, recherche approximative en O(log n) ; paramètres `m` et `ef`.
- **Cross-encoder vs bi-encoder** : le cross-encoder lit question et chunk ensemble (plus précis, plus lent), d'où son usage sur 30 candidats seulement.
- **Charge** : HPA sur le CPU, LLM externalisé sur GPU, cache sémantique Redis optionnel.
- **Résilience** : probes, RollingUpdate sans interruption, base indisponible → la réponse est servie quand même et `/health` le signale.

### Plan B

Si le build ou un conteneur échoue : lancer la version dev (`docker compose up -d`, `uvicorn app.main:app --app-dir backend`, `npm run dev`). Si Ollama est lent : question de code OBD (réponse courte) ou question hors périmètre (refus immédiat).
