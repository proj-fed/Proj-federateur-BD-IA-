"""Semantic answer cache in Redis (Redis Stack: vector search).

A new question reuses a stored answer only when ALL of these hold:
- same language (an answer is never served in the other language);
- exactly the same set of identifiers (OBD-II codes): "P0420" and "P0455" are close in
  embedding space but must never share an answer;
- cosine similarity of the question embeddings >= `cache_threshold` (0.95 by default).

Only grounded answers are stored (LLM called, not refused, at least one cited chunk), with a
TTL. Any Redis failure is logged and ignored: the cache can only make answers faster, never
break them.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from typing import Any, Optional

import numpy as np

from app.core.config import get_settings
from app.schemas import DoneEvent, SourceChunk
from app.services import retrieval

log = logging.getLogger("app.cache")

INDEX = "vda_cache_idx"
PREFIX = "vda:cache:"


def codes_key(question: str) -> str:
    """Canonical tag of the identifiers in the question: sorted codes, or 'none'."""
    codes = sorted(set(retrieval.extract_codes(question)))
    return "_".join(codes) if codes else "none"


def normalize_question(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower())


def entry_key(question: str, language: str) -> str:
    digest = hashlib.sha1(f"{language}|{normalize_question(question)}".encode()).hexdigest()
    return f"{PREFIX}{digest}"


def embed(question: str) -> np.ndarray:
    vec = retrieval.get_dense_model().encode(question, normalize_embeddings=True)
    return np.asarray(vec, dtype=np.float32)


class SemanticCache:
    def __init__(self, client: Any, threshold: float, ttl_s: int, dim: int = 384):
        self.client = client
        self.threshold = threshold
        self.ttl_s = ttl_s
        self.dim = dim
        self._ready = False

    async def ensure_index(self) -> None:
        if self._ready:
            return
        from redis.commands.search.field import TagField, VectorField
        from redis.commands.search.index_definition import IndexDefinition, IndexType

        try:
            await self.client.ft(INDEX).info()
        except Exception:
            await self.client.ft(INDEX).create_index(
                [
                    TagField("language"),
                    TagField("codes"),
                    VectorField(
                        "embedding", "HNSW", {"TYPE": "FLOAT32", "DIM": self.dim, "DISTANCE_METRIC": "COSINE"}
                    ),
                ],
                definition=IndexDefinition(prefix=[PREFIX], index_type=IndexType.HASH),
            )
        self._ready = True

    async def lookup(self, question: str, language: str) -> Optional[dict]:
        """Best stored answer for this question, or None. Adds `similarity` to the entry."""
        from redis.commands.search.query import Query

        await self.ensure_index()
        vec = await asyncio.to_thread(embed, question)
        q = (
            Query(
                f"(@language:{{{language}}} @codes:{{{codes_key(question)}}})"
                "=>[KNN 1 @embedding $vec AS dist]"
            )
            .sort_by("dist")
            .return_fields("dist", "payload")
            .dialect(2)
        )
        res = await self.client.ft(INDEX).search(q, query_params={"vec": vec.tobytes()})
        if not res.docs:
            return None
        doc = res.docs[0]
        similarity = 1.0 - float(doc.dist)
        if similarity < self.threshold:
            return None
        entry = json.loads(doc.payload)
        entry["similarity"] = round(similarity, 4)
        return entry

    async def store(self, question: str, language: str, sources: list[SourceChunk], done: DoneEvent) -> None:
        await self.ensure_index()
        vec = await asyncio.to_thread(embed, question)
        payload = json.dumps(
            {
                "question": question,
                "sources": [s.model_dump() for s in sources],
                "done": done.model_dump(exclude={"session_id", "query_id"}),
            },
            ensure_ascii=False,
        )
        key = entry_key(question, language)
        await self.client.hset(
            key,
            mapping={
                "language": language,
                "codes": codes_key(question),
                "embedding": vec.tobytes(),
                "payload": payload,
            },
        )
        await self.client.expire(key, self.ttl_s)


_cache: Optional[SemanticCache] = None


def get_cache() -> Optional[SemanticCache]:
    """The cache when enabled in the settings, else None."""
    global _cache
    s = get_settings()
    if not s.cache_enabled:
        return None
    if _cache is None:
        import redis.asyncio as redis

        _cache = SemanticCache(redis.from_url(s.redis_url), s.cache_threshold, s.cache_ttl_s)
    return _cache


def cacheable(done: DoneEvent) -> bool:
    return done.llm_called and not done.refused and bool(done.cited_chunk_ids)
