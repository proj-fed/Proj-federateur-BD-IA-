"""Hybrid retrieval over Qdrant, cross-encoder reranking and relevance cutoff.

Pipeline for one question:

1. **Hybrid search** (one Qdrant query): a dense prefetch (multilingual MiniLM, cosine) and a
   BM25 prefetch (sparse vector with the IDF modifier, analyzer of the question's language),
   fused with Reciprocal Rank Fusion. When the question contains an OBD-II code (e.g. P0420),
   a third prefetch fetches that exact row by `chunk_id`, so the code is always a candidate.
2. **Rerank**: a multilingual cross-encoder reads (question, chunk) pairs and scores them.
   RRF gives the #1 of each list the same score, so an exact code row can tie with the dense
   best guess; the cross-encoder breaks the tie.
3. **Relevance cutoff**: chunks scoring more than `rerank_margin` below the best one are
   dropped, then the list is cut to `top_k`.

The collection layout (named vectors `dense` and `bm25`, flat payload) is created by
`scripts/ingest.py`.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from functools import cache, lru_cache
from typing import Optional

from qdrant_client import QdrantClient, models

from app.core.config import get_settings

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
    fusion_score: float = 0.0
    rerank_score: Optional[float] = None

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


# --------------------------------------------------------------------------- models (lazy)

@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    return QdrantClient(url=get_settings().qdrant_url, timeout=30)


@lru_cache(maxsize=1)
def get_dense_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(get_settings().embedding_model, device="cpu")


@cache
def get_sparse_model(language: str):
    from fastembed import SparseTextEmbedding
    return SparseTextEmbedding(get_settings().sparse_model,
                               language=_BM25_LANGUAGE.get(language, "english"))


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


# --------------------------------------------------------------------------- search

def extract_codes(query: str) -> list[str]:
    return sorted({c.upper() for c in CODE_RE.findall(query or "")})


def _to_chunk(point) -> Chunk:
    p = point.payload or {}
    return Chunk(text=p.get("text", ""), source=p.get("source", ""), page=p.get("page"),
                 doc_type=p.get("doc_type", ""), language=p.get("language", ""),
                 chunk_id=str(p.get("chunk_id", "")), fusion_score=float(point.score or 0.0))


def hybrid_search(query: str, language: str, limit: Optional[int] = None,
                  query_filter: Optional[models.Filter] = None) -> list[Chunk]:
    """Dense + BM25 (+ exact code) prefetches fused with RRF in a single Qdrant query."""
    s = get_settings()
    limit = limit or s.fetch_k
    dense = get_dense_model().encode(query, normalize_embeddings=True).tolist()
    sp = next(iter(get_sparse_model(language).query_embed(query)))
    sparse = models.SparseVector(indices=sp.indices.tolist(), values=sp.values.tolist())

    prefetch = [
        models.Prefetch(query=dense, using=DENSE, filter=query_filter, limit=limit),
        models.Prefetch(query=sparse, using=SPARSE, filter=query_filter, limit=limit),
    ]
    codes = extract_codes(query)
    if codes:
        code_filter = models.Filter(must=[
            models.FieldCondition(key="doc_type", match=models.MatchValue(value="obd_code")),
            models.FieldCondition(key="chunk_id", match=models.MatchAny(any=codes)),
        ])
        prefetch.append(models.Prefetch(query=dense, using=DENSE, filter=code_filter,
                                        limit=len(codes)))

    points = get_client().query_points(
        s.qdrant_collection, prefetch=prefetch,
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit, with_payload=True,
    ).points
    return [_to_chunk(p) for p in points]


# --------------------------------------------------------------------------- rerank + cutoff

def rerank(query: str, chunks: list[Chunk]) -> list[Chunk]:
    """Score every (query, chunk) pair with the cross-encoder; return chunks best first."""
    if not chunks:
        return []
    scores = get_reranker().predict([(query, c.text) for c in chunks],
                                    batch_size=16, show_progress_bar=False)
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


def retrieve(query: str, language: str) -> tuple[list[Chunk], list[Chunk]]:
    """Full retrieval. Returns (selected chunks for the prompt, all reranked candidates)."""
    s = get_settings()
    ranked = rerank(query, hybrid_search(query, language, s.fetch_k))
    return apply_cutoff(ranked, s.rerank_margin, s.top_k), ranked
