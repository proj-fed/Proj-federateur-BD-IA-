"""Test doubles: no Qdrant, no model download, no Ollama, no Redis, no network.

Every external I/O of the RAG pipeline is replaced by a deterministic async double, so the
suite is fast, free and reproducible (the semantic quality is measured separately by
eval/run_eval.py with Ragas).
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest
from langchain_core.messages import AIMessageChunk

from app.services import retrieval
from app.services.retrieval import Chunk


def make_chunks() -> list[Chunk]:
    return [
        Chunk(
            text="P0420: Catalyst System Efficiency Below Threshold (Bank 1)",
            source="obd_codes.json",
            page=None,
            doc_type="obd_code",
            language="en",
            chunk_id="P0420",
            dense_score=0.71,
            hybrid_rank=1,
        ),
        Chunk(
            text="P0600: Serial Communication Link Malfunction",
            source="obd_codes.json",
            page=None,
            doc_type="obd_code",
            language="en",
            chunk_id="P0600",
            hybrid_rank=2,
        ),
        Chunk(
            text="Remove the dipstick and wipe it with a clean, lint-free cloth.",
            source="2017-F-150-Owners-Manual-English.pdf",
            page=325,
            doc_type="manual",
            language="en",
            chunk_id="en_p325_c0",
            dense_score=0.42,
            hybrid_rank=3,
        ),
    ]


class FakeReranker:
    """Deterministic cross-encoder: scores chosen per chunk text."""

    def __init__(self, scores: dict[str, float]):
        self.scores = scores

    def predict(self, pairs, **_):
        return [self.scores.get(text[:5], -10.0) for _, text in pairs]


class FakeLLM:
    """Streams fixed tokens like ChatOllama.astream; records the prompt it received."""

    def __init__(self, tokens: list[str], usage: dict | None = None):
        self.tokens = tokens
        self.usage = usage
        self.calls: list = []

    async def astream(self, messages):
        self.calls.append(messages)
        for i, t in enumerate(self.tokens):
            last = i == len(self.tokens) - 1
            yield AIMessageChunk(content=t, usage_metadata=self.usage if last and self.usage else None)


@pytest.fixture
def fake_search(monkeypatch):
    """Hybrid search returns the 3 sample chunks; the reranker puts P0420 first."""

    async def search(query, language, limit=None, category=None, timings=None):
        if timings is not None:
            timings.embed_ms, timings.dense_ms, timings.sparse_ms, timings.total_ms = 5, 3, 2, 11
        return make_chunks()

    monkeypatch.setattr(retrieval, "hybrid_search", search)
    reranker = FakeReranker({"P0420": 9.0, "P0600": 2.0, "Remov": -3.0})
    monkeypatch.setattr(retrieval, "get_reranker", lambda: reranker)
    return reranker


# --------------------------------------------------------------------------- Qdrant double


def point(
    pid: str, score: float, text: str, chunk_id: str, doc_type: str = "manual", page: int | None = 1
) -> SimpleNamespace:
    return SimpleNamespace(
        id=pid,
        score=score,
        payload={
            "text": text,
            "source": "manual.pdf" if doc_type == "manual" else "obd_codes.json",
            "page": page,
            "doc_type": doc_type,
            "language": "en",
            "chunk_id": chunk_id,
            "doc_sha256": "ab" * 32,
            "ingested_at": "2026-12-07T00:00:00+00:00",
        },
    )


class FakeQdrant:
    """AsyncQdrantClient.query_points double: one fixed result list per named vector."""

    def __init__(self, dense, sparse, codes=()):
        self.results = {"dense": dense, "bm25": sparse, "codes": list(codes)}
        self.calls: list[dict] = []

    async def query_points(self, collection, *, query, using, query_filter=None, limit=10, with_payload=True):
        self.calls.append({"using": using, "filter": query_filter, "limit": limit})
        is_code = query_filter is not None and any(
            getattr(c, "key", "") == "chunk_id" for c in (query_filter.must or [])
        )
        pts = self.results["codes"] if is_code else self.results[using]
        return SimpleNamespace(points=pts[:limit])


@pytest.fixture
def fake_qdrant(monkeypatch):
    """Real hybrid_search code path (concurrency, RRF, scores) on an in-memory Qdrant double."""
    monkeypatch.setattr(retrieval, "encode_dense", lambda q: [0.1] * 384)
    monkeypatch.setattr(retrieval, "encode_sparse", lambda q, lang: None)

    def install(client: FakeQdrant) -> FakeQdrant:
        monkeypatch.setattr(retrieval, "get_client", lambda: client)
        return client

    return install


# --------------------------------------------------------------------------- Redis double


class _Doc(SimpleNamespace):
    pass


class FakeRedisSearch:
    """Redis Stack (hash + vector index) double for the semantic cache."""

    def __init__(self) -> None:
        self.hashes: dict[str, dict] = {}
        self.expiry: dict[str, int] = {}
        self.index_created = False

    def ft(self, _name):
        return self

    async def info(self):
        if not self.index_created:
            raise RuntimeError("Unknown index name")
        return {}

    async def create_index(self, fields, definition=None):
        self.index_created = True

    async def hset(self, key, mapping):
        self.hashes[key] = mapping

    async def expire(self, key, ttl):
        self.expiry[key] = ttl

    async def search(self, query, query_params):
        qs = query.query_string()
        lang = re.search(r"@language:\{(\w+)\}", qs).group(1)
        codes = re.search(r"@codes:\{([\w]+)\}", qs).group(1)
        vec = np.frombuffer(query_params["vec"], dtype=np.float32)
        docs = []
        for key, h in self.hashes.items():
            if h["language"] != lang or h["codes"] != codes:
                continue
            other = np.frombuffer(h["embedding"], dtype=np.float32)
            dist = 1.0 - float(np.dot(vec, other))
            docs.append(_Doc(id=key, dist=str(dist), payload=h["payload"]))
        docs.sort(key=lambda d: float(d.dist))
        return SimpleNamespace(docs=docs[:1])
