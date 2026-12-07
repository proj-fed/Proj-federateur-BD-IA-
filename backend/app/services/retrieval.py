"""Hybrid retrieval over Qdrant, cross-encoder reranking and relevance cutoff.

Pipeline for one question (the network calls are async, the CPU work runs in worker threads):

1. **Query encoding**, both at once (`asyncio.gather`): dense vector (multilingual MiniLM,
   normalized, cosine) and BM25 sparse vector (analyzer of the question's language).
2. **Three concurrent Qdrant searches** (`asyncio.gather`, AsyncQdrantClient):
   dense top-`dense_k` (20), BM25 top-`sparse_k` (20) and, when the question contains OBD-II
   codes, the exact rows of those codes by `chunk_id`.
3. **Reciprocal Rank Fusion** (`rrf_fuse`, k = 60): RRF(d) = sum over lists of 1 / (k + rank).
   Rank-based, so the unbounded BM25 scores and the bounded cosine scores never need to be
   put on the same scale. The fused list is cut to `fetch_k` (30) candidates.
4. **Rerank**: a multilingual cross-encoder reads each (question, chunk) pair with full
   attention and scores it.
5. **Relevance cutoff**: chunks scoring more than `rerank_margin` below the best one are
   dropped, then the list is cut to `top_k`.

The collection layout (named vectors `dense` and `bm25`, flat payload, payload indexes) is
created by `scripts/ingest.py`.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from functools import cache, lru_cache
from typing import TYPE_CHECKING, Any, Optional

from app.core.config import get_settings

if TYPE_CHECKING:  # qdrant_client takes ~2 s to import: loaded on first use only
    from qdrant_client import AsyncQdrantClient, models

DENSE, SPARSE = "dense", "bm25"
_BM25_LANGUAGE = {"en": "english", "fr": "french"}
CODE_RE = re.compile(r"\b([PBCU][0-9][0-9A-F]{3})\b", re.IGNORECASE)


@dataclass
class Chunk:
    text: str
    source: str
    page: Optional[int]
    doc_type: str
    language: str
    chunk_id: str
    point_id: str = ""
    fusion_score: float = 0.0  # RRF score
    dense_score: Optional[float] = None  # cosine similarity (when found by the dense search)
    sparse_score: Optional[float] = None  # BM25 score (when found by the sparse search)
    rerank_score: Optional[float] = None  # cross-encoder logit
    hybrid_rank: Optional[int] = None  # position after RRF, before rerank
    doc_id: Optional[str] = None
    doc_title: Optional[str] = None
    doc_sha256: Optional[str] = None
    ingested_at: Optional[str] = None

    @property
    def score(self) -> float:
        """Cross-encoder score, -inf before reranking."""
        return self.rerank_score if self.rerank_score is not None else float("-inf")

    @property
    def citation(self) -> str:
        """How the LLM must cite this chunk: (file, p.N), or (file, CODE) for a code row."""
        where = f"p.{self.page}" if self.page else self.chunk_id
        return f"({self.source}, {where})"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SearchTimings:
    """Milliseconds per retrieval stage, for the telemetry and the traces."""

    embed_ms: float = 0.0
    dense_ms: float = 0.0
    sparse_ms: float = 0.0
    fusion_ms: float = 0.0
    total_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


def _ms(t: float) -> float:
    return round((time.perf_counter() - t) * 1000, 1)


# --------------------------------------------------------------------------- models (lazy)


@lru_cache(maxsize=1)
def get_client() -> AsyncQdrantClient:
    from qdrant_client import AsyncQdrantClient

    return AsyncQdrantClient(url=get_settings().qdrant_url, timeout=30)


@lru_cache(maxsize=1)
def get_dense_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(get_settings().embedding_model, device="cpu")


@cache
def get_sparse_model(language: str):
    from fastembed import SparseTextEmbedding

    return SparseTextEmbedding(get_settings().sparse_model, language=_BM25_LANGUAGE.get(language, "english"))


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(get_settings().reranker_model, device="cpu", max_length=512)


def warm_up() -> None:
    """Load every model once (first load takes several seconds)."""
    get_dense_model()
    for lang in _BM25_LANGUAGE:
        get_sparse_model(lang)
    get_reranker()


# --------------------------------------------------------------------------- fusion (pure)


def extract_codes(query: str) -> list[str]:
    return sorted({c.upper() for c in CODE_RE.findall(query or "")})


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: RRF(d) = sum_m 1 / (k + rank_m(d)), ranks starting at 1.

    Returns (id, score) best first; ties keep the order of first appearance.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


# --------------------------------------------------------------------------- search


def _to_chunk(point: Any) -> Chunk:
    p = point.payload or {}
    return Chunk(
        text=p.get("text", ""),
        source=p.get("source", ""),
        page=p.get("page"),
        doc_type=p.get("doc_type", ""),
        language=p.get("language", ""),
        chunk_id=str(p.get("chunk_id", "")),
        point_id=str(point.id),
        doc_id=p.get("doc_id"),
        doc_title=p.get("doc_title"),
        doc_sha256=p.get("doc_sha256"),
        ingested_at=p.get("ingested_at"),
    )


def encode_dense(query: str) -> list[float]:
    return get_dense_model().encode(query, normalize_embeddings=True).tolist()


def encode_sparse(query: str, language: str) -> models.SparseVector:
    from qdrant_client import models

    sp = next(iter(get_sparse_model(language).query_embed(query)))
    return models.SparseVector(indices=sp.indices.tolist(), values=sp.values.tolist())


def category_filter(category: Optional[str]) -> Optional[models.Filter]:
    from qdrant_client import models

    if not category:
        return None
    return models.Filter(
        must=[models.FieldCondition(key="doc_type", match=models.MatchValue(value=category))]
    )


async def _timed(coro: Any) -> tuple[Any, float]:
    t = time.perf_counter()
    result = await coro
    return result, _ms(t)


async def hybrid_search(
    query: str,
    language: str,
    limit: Optional[int] = None,
    category: Optional[str] = None,
    timings: Optional[SearchTimings] = None,
) -> list[Chunk]:
    """Dense top-20 + BM25 top-20 (+ exact codes), concurrently, fused by RRF (k=60)."""
    from qdrant_client import models

    s = get_settings()
    limit = limit or s.fetch_k
    timings = timings if timings is not None else SearchTimings()
    t0 = time.perf_counter()

    dense, sparse = await asyncio.gather(
        asyncio.to_thread(encode_dense, query), asyncio.to_thread(encode_sparse, query, language)
    )
    timings.embed_ms = _ms(t0)

    client, coll, flt = get_client(), s.qdrant_collection, category_filter(category)
    searches = [
        _timed(
            client.query_points(
                coll, query=dense, using=DENSE, query_filter=flt, limit=s.dense_k, with_payload=True
            )
        ),
        _timed(
            client.query_points(
                coll, query=sparse, using=SPARSE, query_filter=flt, limit=s.sparse_k, with_payload=True
            )
        ),
    ]
    codes = extract_codes(query)
    if codes and category in (None, "obd_code"):
        code_filter = models.Filter(
            must=[
                models.FieldCondition(key="doc_type", match=models.MatchValue(value="obd_code")),
                models.FieldCondition(key="chunk_id", match=models.MatchAny(any=codes)),
            ]
        )
        searches.append(
            _timed(
                client.query_points(
                    coll,
                    query=dense,
                    using=DENSE,
                    query_filter=code_filter,
                    limit=len(codes),
                    with_payload=True,
                )
            )
        )
    results = await asyncio.gather(*searches)
    timings.dense_ms, timings.sparse_ms = results[0][1], results[1][1]

    t = time.perf_counter()
    chunks: dict[str, Chunk] = {}
    rankings: list[list[str]] = []
    for i, (res, _) in enumerate(results):
        ids = []
        for point in res.points:
            pid = str(point.id)
            c = chunks.setdefault(pid, _to_chunk(point))
            if i == 0:
                c.dense_score = float(point.score)
            elif i == 1:
                c.sparse_score = float(point.score)
            ids.append(pid)
        rankings.append(ids)
    fused = rrf_fuse(rankings, k=s.rrf_k)[:limit]
    out = []
    for rank, (pid, score) in enumerate(fused, start=1):
        c = chunks[pid]
        c.fusion_score, c.hybrid_rank = round(score, 6), rank
        out.append(c)
    timings.fusion_ms = _ms(t)
    timings.total_ms = _ms(t0)
    return out


# --------------------------------------------------------------------------- rerank + cutoff


def rerank(query: str, chunks: list[Chunk]) -> list[Chunk]:
    """Score every (query, chunk) pair with the cross-encoder; return chunks best first."""
    if not chunks:
        return []
    scores = get_reranker().predict([(query, c.text) for c in chunks], batch_size=16, show_progress_bar=False)
    for c, sc in zip(chunks, scores, strict=True):
        c.rerank_score = float(sc)
    return sorted(chunks, key=lambda c: c.score, reverse=True)


def apply_cutoff(ranked: list[Chunk], margin: Optional[float], top_k: int) -> list[Chunk]:
    """Keep chunks within `margin` of the best reranker score, at most `top_k` of them.

    The best chunk always survives (the cutoff is relative); `margin=None` disables it.
    """
    if not ranked:
        return []
    if margin is not None:
        floor = ranked[0].score - margin
        ranked = [c for c in ranked if c.score >= floor]
    return ranked[:top_k]


async def retrieve(
    query: str, language: str, top_k: Optional[int] = None, category: Optional[str] = None
) -> tuple[list[Chunk], list[Chunk]]:
    """Full retrieval. Returns (selected chunks for the prompt, all reranked candidates)."""
    s = get_settings()
    candidates = await hybrid_search(query, language, s.fetch_k, category)
    ranked = await asyncio.to_thread(rerank, query, candidates)
    return apply_cutoff(ranked, s.rerank_margin, top_k or s.top_k), ranked
