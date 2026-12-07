# Séance 5 : Frontend UI streaming et analytics

## 1. Livrables demandés

| # | Exigence (slides S5) | Statut | Où |
|---|---|---|---|
| 1 | Next.js + TypeScript strict, `fetch-event-source` en POST avec `AbortController` | ✅ | `frontend/src/hooks/useChatStream.ts` |
| 2 | Séparation hook / composants de présentation (ChatWindow, SourceDrawer, panneau analytics) | ✅ | `src/hooks/`, `src/components/` |
| 3 | États affichés : « Recherche… », « Reranking… », « Génération… » | ✅ (événements SSE `status` émis par le backend) | `ChatWindow.tsx`, `rag_engine.py` |
| 4 | Tokens bufferisés dans un `useRef`, vidés à chaque `requestAnimationFrame` | ✅ | `useChatStream.ts` |
| 5 | Curseur clignotant pendant la frappe | ✅ | `globals.css`, `ChatWindow.tsx` |
| 6 | Bouton Stop qui interrompt aussi la coroutine backend | ✅ (abort → déconnexion → `CancelledError` côté FastAPI, flux LLM fermé, annulation journalisée) | `useChatStream.ts`, `routes.py` |
| 7 | Badges `[1]` cliquables ; survol = aperçu du passage ; score en % (cross-encoder) | ✅ | `AnswerMarkdown.tsx`, `lib/api.ts` |
| 8 | Drawer : chunk complet, titre, page, date d'ingestion, SHA-256, lien vers le PDF, export | ✅ | `SourceDrawer.tsx`, `GET /api/v1/documents/{name}` |
| 9 | KPIs : TTFT, latence totale, tokens/s, confiance moyenne | ✅ | `TelemetryBar.tsx` |
| 10 | Jauge de confiance : vert > 0,85, orange 0,70–0,85, rouge < 0,70 ; alerte confiance faible | ✅ | `TelemetryBar.tsx`, `ChatWindow.tsx` |
| 11 | Histogramme des latences par étape (dense, BM25, cross-encoder, LLM) | ✅ | `StageHistogram` dans `TelemetryBar.tsx` |
| 12 | Toast d'erreur avec Retry, coloration syntaxique, responsive, `.env.local` | ✅ | `ErrorToast.tsx`, `rehype-highlight`, `frontend/.env.example` |

## 2. Ce qui a été fait

### Architecture

```
frontend/src/
├── hooks/useChatStream.ts     état du chat + streaming SSE (aucun rendu)
├── lib/api.ts, types.ts       client API typé, conversion score → pertinence, seuils de couleur
├── lib/citations.ts           transforme "(fichier, p.N)" en badges [n]
└── components/
    ├── ChatWindow.tsx         messages, étape en cours, curseur, alertes, 👍/👎
    ├── AnswerMarkdown.tsx     Markdown (GFM + coloration) avec badges de citation
    ├── SourceDrawer.tsx       volet latéral d'inspection d'une source
    ├── TelemetryBar.tsx       TTFT, total, tokens/s, jauge, histogramme par étape
    ├── Composer.tsx           saisie + Stop
    └── ErrorToast.tsx         erreur réseau / backend avec Retry
```

### Cycle de vie d'une réponse

1. `send()` crée un `AbortController` et ouvre `fetchEventSource` en POST sur `/api/v1/chat/stream`.
2. Événements `status` → l'étape affichée passe de « Recherche… » à « Reranking… » puis « Génération… ».
3. `sources` → les badges et le drawer sont prêts avant le premier token.
4. Chaque `token` est ajouté à un tampon `useRef` (pas de re-rendu). Un seul `requestAnimationFrame` vide le tampon dans l'état React : au plus un rendu par image (~60/s), même si le LLM émet plus vite.
5. `done` → latences par étape, tokens, coût ; la télémétrie calcule TTFT, total, tokens/s et la pertinence moyenne des chunks cités.
6. Stop → `abort()` : la requête HTTP est fermée, Starlette annule le générateur, le flux vers Ollama est fermé (plus aucun token généré) et l'annulation est journalisée côté serveur.

### Score de pertinence affiché

Le cross-encoder renvoie un logit (non borné). L'UI l'affiche en pourcentage via une sigmoïde (`relevance(score) = 1 / (1 + e^-score)`), puis applique les seuils de la slide : vert > 85 %, orange 70–85 %, rouge < 70 % (alerte « confiance faible » sous la réponse).

## 3. Résultats mesurés

| Vérification | Résultat |
|---|---|
| `npm run lint` | 0 erreur, 0 avertissement |
| `npm run build` (TypeScript strict) | OK, page `/` pré-rendue statiquement |
| Pré-vol CORS depuis `http://localhost:3000` | 200, `access-control-allow-origin: http://localhost:3000`, en-tête `X-Session-Id` exposé |
| Flux réel (API + Qdrant + PostgreSQL + Ollama), « How often should I replace the engine air filter? » | 4 `status` (guardrail → retrieval → rerank → generation), 1 `sources`, 78 `token`, 1 `done` ; réponse « every 30000 miles (48000 km) … p.547 » |
| Métadonnées d'une source (drawer) | `doc_title`, page, `dense_score` 0,81, `hybrid_rank` 2, `rerank_score` 5,19, `doc_sha256`, `ingested_at` présents |
| Latences par étape (histogramme) | encodage 116 ms, dense 271 ms, BM25 270 ms, recherche 610 ms, reranking 1 445 ms, TTFT 12,4 s, total 23,1 s |
| 👍 (`POST /api/v1/feedback`), lien PDF (`GET /api/v1/documents/…`), historique | 200 / 200 `application/pdf` / l'échange est dans `/api/v1/history` |

Le TTFT affiché sur le poste de dev (CPU, Mistral 7B via Ollama) est de l'ordre de 10 s. L'objectif < 800 ms suppose un GPU pour le LLM (voir séance 7).

## 4. Script de démo (4 minutes)

### Préparation

```bash
docker compose up -d
uvicorn app.main:app --app-dir backend --port 8000
cd frontend && npm run dev        # http://localhost:3000
```

Pré-charger le modèle (`ollama run mistral:7b-instruct "ok"`) pour éviter le temps de chargement pendant la démo.

### Min 1 — Streaming

Poser « What does diagnostic code P0420 mean? ». Montrer les étapes Recherche → Reranking → Génération, puis le texte qui arrive token par token avec le curseur clignotant. Relancer une question longue (« How do I jump-start the vehicle? ») et cliquer **Stop** : le flux s'arrête immédiatement.

### Min 2 — Citations et drawer

Survoler un badge `[1]` : aperçu du passage. Cliquer : le drawer affiche le chunk complet, le fichier, la page, la similarité cosinus, le rang hybride, la date d'ingestion et le SHA-256. Cliquer « Open PDF at p.N ↗ » : le manuel s'ouvre à la page citée. Cliquer « Export evidence (JSON) ».

### Min 3 — Télémétrie

Montrer TTFT, latence totale, tokens/s, la jauge de confiance (couleur) et l'histogramme par étape (dense, BM25, cross-encoder, LLM). Poser « Quel est le prix d'une assurance auto pour un F-150 au Québec ? » : refus, sans appel au LLM.

### Min 4 — Questions / réponses

- **Pourquoi un buffer + rAF** : un `setState` par token provoquerait des dizaines de rendus par seconde ; on regroupe les tokens à la cadence de l'écran.
- **Pourquoi `fetch-event-source`** : `EventSource` natif ne fait que du GET, sans corps JSON ni `AbortController`.
- **Erreurs** : coupure réseau ou erreur backend → toast avec Retry, la question est rejouée.

### Plan B

Si Ollama est lent : poser une question hors sujet (refus immédiat, sans LLM) pour montrer le drawer et la télémétrie, ou une question de code OBD (réponse courte).
