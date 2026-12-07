"""Test doubles: no Qdrant, no model download, no Ollama call."""
from __future__ import annotations

import pytest
from langchain_core.messages import AIMessageChunk

from app.services import retrieval
from app.services.retrieval import Chunk


def make_chunks() -> list[Chunk]:
    return [
        Chunk(text="P0420: Catalyst System Efficiency Below Threshold (Bank 1)",
              source="obd_codes.json", page=None, doc_type="obd_code", language="en",
              chunk_id="P0420"),
        Chunk(text="P0600: Serial Communication Link Malfunction", source="obd_codes.json",
              page=None, doc_type="obd_code", language="en", chunk_id="P0600"),
        Chunk(text="Remove the dipstick and wipe it with a clean, lint-free cloth.",
              source="2017-F-150-Owners-Manual-English.pdf", page=325, doc_type="manual",
              language="en", chunk_id="en_p325_c0"),
    ]


class FakeReranker:
    """Deterministic cross-encoder: scores chosen per chunk text."""
    def __init__(self, scores: dict[str, float]):
        self.scores = scores

    def predict(self, pairs, **_):
        return [self.scores.get(text[:5], -10.0) for _, text in pairs]


class FakeLLM:
    """Streams fixed tokens like ChatOllama.astream; records the prompt it received."""
    def __init__(self, tokens: list[str]):
        self.tokens = tokens
        self.calls: list = []

    async def astream(self, messages):
        self.calls.append(messages)
        for t in self.tokens:
            yield AIMessageChunk(content=t)


@pytest.fixture
def fake_search(monkeypatch):
    """Hybrid search returns the 3 sample chunks; reranker puts P0420 first."""
    monkeypatch.setattr(retrieval, "hybrid_search", lambda q, lang, limit=None: make_chunks())
    reranker = FakeReranker({"P0420": 9.0, "P0600": 2.0, "Remov": -3.0})
    monkeypatch.setattr(retrieval, "get_reranker", lambda: reranker)
    return reranker
