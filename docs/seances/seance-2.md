# Séance 2 : Ingestion, chunking, embeddings et base vectorielle

## 1. Livrables demandés

| # | Livrable (slides S2) | Statut | Où |
|---|---|---|---|
| 1 | `docker-compose.yml` : service `qdrant` (volume `qdrant_data`), service `db` PostgreSQL 16 (volume `postgres_data`), réseau `backend-net`, healthchecks | ✅ | `docker-compose.yml` |
| 2 | `.env` ignoré par git, `.env.example` versionné | ✅ | `.gitignore`, `.env.example` |
| 3 | Script d'ingestion : chargement, chunking, embeddings, insertion par lots | ✅ | `scripts/ingest.py` |
| 4 | Payload de chaque point : `doc_id`, `source`, `page`, `chunk_id`, catégorie | ✅ (+ `language`, `doc_title`, `doc_sha256`, `ingested_at`) | `scripts/ingest.py` |
| 5 | Stratégies de chunking comparées | ✅ récursif, sémantique, table-aware ; parent-document non retenu (§2) | `scripts/ingest.py`, `docs/benchmark_s2.md` |
| 6 | Démo recherche top-k avec scores | ✅ | `scripts/search.py` |

## 2. Ce qui a été fait

### Infrastructure

`docker compose up -d` démarre deux services sur le réseau privé `backend-net` :

| Service | Image | Port hôte | Volume | Healthcheck |
|---|---|---|---|---|
| `qdrant` | `qdrant/qdrant:v1.20.0` | 6333 (REST + UI `/dashboard`), 6334 (gRPC) | `qdrant_data` | connexion TCP sur 6333 |
| `db` | `postgres:16` | **5433** | `postgres_data` | `pg_isready` |
| `redis` (profil `cache`) | `redis/redis-stack-server` | **6380** | `redis_data` | `redis-cli ping` |

Les ports sont liés à `127.0.0.1` uniquement. PostgreSQL est exposé sur 5433 et Redis sur 6380 parce que 5432 et 6379 sont déjà occupés sur le poste de développement (un relais WSL et un autre Redis) ; dans le conteneur, les ports restent les ports standard.

### Chunking (`scripts/ingest.py`)

| Stratégie | Principe | Utilisation |
|---|---|---|
| **Récursive** (défaut) | `RecursiveCharacterTextSplitter` mesuré en tokens du modèle d'embedding (256 tokens, chevauchement 32), séparateurs `\n\n`, `\n`, `. `, espace | collection `manuals_256` |
| **Sémantique** (`--strategy semantic`) | coupure là où la similarité cosinus entre deux phrases consécutives tombe sous le 20e percentile de la page (seuil τ), ou à 512 tokens | comparée, non retenue (plus lente, pas meilleure sur nos questions) |
| **Table-aware** (actif par défaut) | sur les pages de calendrier d'entretien (≥ 2 cellules « Every N miles » / « Tous les N km »), un petit chunk par ligne du tableau, préfixé du titre de section | ajoute 37 chunks aux pages 547–549 (EN) et 626–627 (FR) |
| Parent-document | petits chunks pour la recherche, page entière envoyée au LLM | non retenu : une page de manuel mélange plusieurs sujets, ce qui diluerait le contexte du LLM |

Les codes OBD-II ne sont pas découpés : **1 code = 1 chunk** (`chunk_id` = le code, par exemple `P0420`).

Pourquoi le table-aware : pypdf aplatit le tableau d'entretien en un long bloc de texte. La ligne « Replace engine air filter | Every 30000 miles » se retrouvait dans un chunk de 981 caractères qui mélangeait une douzaine d'opérations, et le cross-encoder (séance 3) le classait trop bas. Ces questions (g04, g05, g06 du golden dataset) échouaient pour cette raison.

### Embeddings et index

- **Dense** : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions, multilingue EN/FR, distance **cosinus**, vecteurs normalisés).
- **Sparse** : BM25 (`Qdrant/bm25` via fastembed, modificateur IDF côté Qdrant, analyseur anglais ou français selon la langue du document).
- Un point Qdrant porte les deux vecteurs nommés (`dense`, `bm25`) et le payload. Son id est `uuid5(source|chunk_id)` : relancer l'ingestion écrase les mêmes points (idempotent), et le script échoue si le nombre de points ne correspond pas au nombre de chunks.
- Index de payload : `language`, `doc_type`, `category`, `source`, `chunk_id`, `doc_id` (keyword) et `page` (integer), pour filtrer sans parcourir toute la collection.

### Payload d'un chunk

```json
{
  "doc_id": "2017-F-150-Owners-Manual-English",
  "source": "2017-F-150-Owners-Manual-English.pdf",
  "doc_title": "...", "doc_sha256": "...", "ingested_at": "2026-12-07T18:..:..+00:00",
  "page": 547, "chunk_id": "2017-F-150-Owners-Manual-English_p547_t1",
  "doc_type": "manual", "category": "manual", "language": "en",
  "chunk_kind": "table_row", "text": "Scheduled Maintenance: ... Replace engine air filter.Every 30000 miles (48000 km) ..."
}
```

## 3. Résultats mesurés

| Mesure | Valeur |
|---|---|
| Chunks `manuals_256` | 1 357 (manuel EN) + 1 791 (manuel FR) + 469 codes OBD = **3 617 points** (dont 37 lignes de tableau) |
| Taille moyenne | 202 tokens (EN), 209 tokens (FR), 15 tokens (codes) ; maximum 256 |
| Benchmark 512 vs 256 tokens (10 questions, hybride, k = 5) | MRR 0,770 vs 0,767, hit@5 0,90 dans les deux cas (`docs/benchmark_s2.md`) |

Conclusion du benchmark : les deux tailles sont équivalentes sur ce petit échantillon. La recherche dense seule ne distingue pas les codes OBD (P0420 absent du top 5 dense, rang 1 en hybride), d'où le choix d'une recherche hybride dès cette séance.

## 4. Script de démo (4 minutes)

### Préparation

```bash
docker compose up -d
docker compose ps                 # qdrant et db : "healthy"
```

### Min 1 — Corpus et chunking

Montrer `data/raw/README.md` (fiche de données : 2 manuels F-150 2017, EN 599 p. et FR 683 p., 469 codes OBD-II) puis le tableau du §2 : chunking récursif à 256 tokens, 1 code = 1 chunk, lignes de tableau pour le calendrier d'entretien.

### Min 2 — Docker et UI Qdrant

```bash
docker compose ps
```

Ouvrir http://localhost:6333/dashboard → collection `manuals_256` → 3 617 points → ouvrir un point et montrer le payload (`doc_id`, `source`, `page`, `chunk_id`, `category`, `doc_sha256`).

### Min 3 — Recherche top-k en direct

```bash
python scripts/search.py "What does P0420 mean?" --collection manuals_256 -k 5 --mode dense
python scripts/search.py "What does P0420 mean?" --collection manuals_256 -k 5 --mode hybrid
python scripts/search.py "Comment vérifier le niveau d'huile moteur ?" --collection manuals_256 -k 5 --language fr
```

Résultat attendu : en dense, P0420 n'est pas en tête (les codes se ressemblent tous en vecteur) ; en hybride, `P0420: Catalyst System Efficiency Below Threshold (Bank 1)` est au rang 1. La 3e requête montre le filtre de payload sur la langue.

### Min 4 — Questions / réponses

- **Distance cosinus** : le modèle est entraîné avec une similarité cosinus et les vecteurs sont normalisés.
- **256 tokens** : assez pour un paragraphe complet de procédure, assez court pour rester précis ; le cross-encoder limite à 512 tokens par paire (question + chunk).
- **Filtrage** : par langue ou type de document, appliqué dans Qdrant grâce aux index de payload, avant le calcul du top-k.

### Plan B

Si Qdrant ne démarre pas : `docker compose logs qdrant`. En dernier recours, montrer les résultats déjà mesurés dans `docs/benchmark_s2.md`.
