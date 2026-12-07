"""API: DTO validation (422), SSE stream format, sync endpoint, history, health."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import history, routes
from app.main import app
from app.schemas import DoneEvent, ErrorEvent, Latency, SourceChunk, SourcesEvent, TokenEvent

SRC = SourceChunk(rank=1, chunk_id="P0420", text="P0420: Catalyst System Efficiency Below Threshold (Bank 1)",
                  source="obd_codes.json", page=None, doc_type="obd_code", language="en",
                  rerank_score=9.0)
LAT = Latency(retrieval_ms=10, rerank_ms=5, ttft_ms=20, generation_ms=30, total_ms=45)


async def fake_query_rag(question, language="auto", **_):
    yield SourcesEvent(language="en", sources=[SRC])
    for t in ["P0420 ", "means ", "Catalyst."]:
        yield TokenEvent(content=t)
    yield DoneEvent(answer="P0420 means Catalyst.", language="en", refused=False, llm_called=True,
                    cited_chunk_ids=["P0420"], latency=LAT)


async def failing_query_rag(question, language="auto", **_):
    yield ErrorEvent(stage="retrieval", message="ConnectionError: qdrant down")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(routes.rag_engine, "query_rag", fake_query_rag)
    history.clear()
    # no lifespan: models are not loaded in tests
    return TestClient(app)


@pytest.mark.parametrize("body", [
    {"question": ""},
    {"question": "hi"},
    {"question": "x" * 1001},
    {"question": "What does P0420 mean?", "language": "de"},
    {"question": "What does P0420 mean?", "top_k": 50},      # extra field forbidden
    {},
])
def test_invalid_request_is_422(client, body):
    r = client.post("/api/v1/chat/stream", json=body)
    assert r.status_code == 422
    assert r.json()["detail"]


def test_stream_is_sse_with_typed_events(client):
    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            async with ac.stream("POST", "/api/v1/chat/stream",
                                 json={"question": "What does P0420 mean?"}) as resp:
                assert resp.status_code == 200
                assert resp.headers["content-type"].startswith("text/event-stream")
                return [line async for line in resp.aiter_lines() if line]
    lines = asyncio.run(run())
    events = [l.removeprefix("event: ") for l in lines if l.startswith("event:")]
    data = [json.loads(l.removeprefix("data: ")) for l in lines if l.startswith("data:")]
    assert events == ["sources", "token", "token", "token", "done"]
    assert [d["type"] for d in data] == events
    assert data[0]["sources"][0]["rerank_score"] == 9.0
    assert data[-1]["latency"]["ttft_ms"] == 20


def test_sync_returns_query_response_and_records_history(client):
    r = client.post("/api/v1/chat/sync", json={"question": "  What does P0420 mean?  "})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "P0420 means Catalyst." and body["sources"][0]["chunk_id"] == "P0420"
    assert body["question"] == "What does P0420 mean?"          # whitespace stripped by the DTO
    h = client.get("/api/v1/history?limit=5&offset=0").json()
    assert h["total"] == 1 and h["items"][0]["best_rerank_score"] == 9.0


def test_sync_returns_503_when_backend_down(client, monkeypatch):
    monkeypatch.setattr(routes.rag_engine, "query_rag", failing_query_rag)
    r = client.post("/api/v1/chat/sync", json={"question": "What does P0420 mean?"})
    assert r.status_code == 503


def test_history_pagination_validated(client):
    assert client.get("/api/v1/history?limit=0").status_code == 422
    assert client.get("/api/v1/history?offset=-1").status_code == 422


def test_health_reports_dependencies(client, monkeypatch):
    async def ok():
        return "ok"
    async def down():
        return "down (ConnectError)"
    monkeypatch.setattr(routes, "_check_qdrant", ok)
    monkeypatch.setattr(routes, "_check_ollama", down)
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "degraded", "qdrant": "ok",
                                                 "ollama": "down (ConnectError)"}


def test_openapi_documents_the_contract(client):
    spec = client.get("/openapi.json").json()
    for path in ["/health", "/api/v1/chat/stream", "/api/v1/chat/sync", "/api/v1/history"]:
        assert path in spec["paths"]
    req = spec["components"]["schemas"]["QueryRequest"]
    assert req["properties"]["question"]["minLength"] == 3
    assert req["properties"]["question"]["maxLength"] == 1000
    assert req["additionalProperties"] is False
