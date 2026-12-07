"""API tests: DTO validation (422), SSE stream, sync, persistence (sessions, history, cited
chunks), ingest jobs, health, OpenAPI contract.

httpx.AsyncClient + ASGITransport call the app in-process (no server); the RAG engine is
replaced by a fake and PostgreSQL by an in-memory SQLite database (same SQLAlchemy models).
"""

from __future__ import annotations

import json
import os
import uuid

import httpx
import pytest

from app.api import routes
from app.db import database
from app.main import app
from app.schemas import (
    DoneEvent,
    ErrorEvent,
    Latency,
    SourceChunk,
    SourcesEvent,
    StatusEvent,
    TokenEvent,
)
from app.services import ingest_jobs

SRC = [
    SourceChunk(
        rank=1,
        chunk_id="P0420",
        text="P0420: Catalyst System Efficiency Below Threshold (Bank 1)",
        source="obd_codes.json",
        page=None,
        doc_type="obd_code",
        language="en",
        rerank_score=9.0,
    ),
    SourceChunk(
        rank=2,
        chunk_id="en_p325_c0",
        text="Remove the dipstick and wipe it.",
        source="2017-F-150-Owners-Manual-English.pdf",
        page=325,
        doc_type="manual",
        language="en",
        rerank_score=6.5,
    ),
]
LAT = Latency(retrieval_ms=10, rerank_ms=5, ttft_ms=20, generation_ms=30, total_ms=45)


CALLS: list[dict] = []


async def fake_query_rag(question, language="auto", **kwargs):
    CALLS.append({"question": question, "language": language, **kwargs})
    yield StatusEvent(stage="retrieval")
    yield SourcesEvent(language="en", sources=SRC)
    for t in ["P0420 ", "means ", "Catalyst."]:
        yield TokenEvent(content=t)
    yield DoneEvent(
        answer="P0420 means Catalyst. (obd_codes.json, P0420)",
        language="en",
        refused=False,
        llm_called=True,
        cited_chunk_ids=["P0420"],
        latency=LAT,
        input_tokens=500,
        output_tokens=12,
        model="mistral:7b-instruct",
        cost_usd=0.0,
    )


async def failing_query_rag(question, language="auto", **_):
    yield ErrorEvent(stage="retrieval", message="ConnectionError")


TEST_DB = os.environ.get("TEST_DATABASE_URL", "sqlite+aiosqlite://")


@pytest.fixture
async def client(monkeypatch):
    # in-memory SQLite by default; CI sets TEST_DATABASE_URL to a real PostgreSQL service
    engine = database.init_engine(TEST_DB)
    async with engine.begin() as conn:
        await conn.run_sync(database.Base.metadata.drop_all)
    await database.create_tables()
    monkeypatch.setattr(routes.rag_engine, "query_rag", fake_query_rag)
    transport = httpx.ASGITransport(app=app)  # no lifespan: models are not loaded in tests
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    await database.dispose()


def parse_sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


# --------------------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "body",
    [
        {"question": ""},
        {"question": "hi"},
        {"question": "x" * 1001},
        {"question": "What does P0420 mean?", "language": "de"},
        {"question": "What does P0420 mean?", "temperature": 2},  # extra field forbidden
        {"question": "What does P0420 mean?", "session_id": "not-a-uuid"},
        {"question": "What does P0420 mean?", "top_k": 0},
        {"question": "What does P0420 mean?", "top_k": 21},
        {"question": "What does P0420 mean?", "category": "faq"},
        {},
    ],
)
async def test_invalid_request_is_422(client, body):
    r = await client.post("/api/v1/chat/stream", json=body)
    assert r.status_code == 422
    assert r.json()["error"] == "validation_error" and r.json()["detail"][0]["msg"]


# --------------------------------------------------------------------------- stream


async def test_stream_is_sse_with_typed_events(client):
    async with client.stream(
        "POST", "/api/v1/chat/stream", json={"question": "What does P0420 mean?"}
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        session_id = resp.headers["x-session-id"]
        body = "".join([chunk async for chunk in resp.aiter_text()])
    events = parse_sse(body)
    assert [e for e, _ in events] == ["status", "sources", "token", "token", "token", "done"]
    assert all(d["type"] == e for e, d in events)
    assert events[1][1]["sources"][0]["rerank_score"] == 9.0
    done = events[-1][1]
    assert done["latency"]["ttft_ms"] == 20
    assert done["session_id"] == session_id and done["query_id"] == 1


async def test_stream_persists_exchange_and_cited_chunks(client):
    sid = str(uuid.uuid4())
    for _ in range(2):  # two questions in the same conversation
        r = await client.post(
            "/api/v1/chat/stream", json={"question": "What does P0420 mean?", "session_id": sid}
        )
        assert r.status_code == 200
    s = (await client.get(f"/api/v1/sessions/{sid}")).json()
    assert s["id"] == sid and len(s["queries"]) == 2
    q = s["queries"][0]
    assert q["status"] == "done" and q["answer"].endswith("(obd_codes.json, P0420)")
    assert q["best_rerank_score"] == 9.0 and q["ttft_ms"] == 20
    assert [(c["chunk_id"], c["cited"]) for c in q["chunks"]] == [("P0420", True), ("en_p325_c0", False)]


async def test_stream_error_is_an_event_and_is_stored(client, monkeypatch):
    monkeypatch.setattr(routes.rag_engine, "query_rag", failing_query_rag)
    r = await client.post("/api/v1/chat/stream", json={"question": "What does P0420 mean?"})
    events = parse_sse(r.text)
    assert events == [("error", {"type": "error", "stage": "retrieval", "message": "ConnectionError"})]
    s = (await client.get(f"/api/v1/sessions/{r.headers['x-session-id']}")).json()
    assert s["queries"][0]["status"] == "error"


async def test_stream_still_answers_when_database_is_down(client, monkeypatch):
    async def broken(*a, **k):
        raise ConnectionRefusedError

    monkeypatch.setattr(routes.repository, "save_exchange", broken)
    r = await client.post("/api/v1/chat/stream", json={"question": "What does P0420 mean?"})
    done = parse_sse(r.text)[-1]
    assert done[0] == "done" and done[1]["query_id"] is None


# --------------------------------------------------------------------------- sync, history


async def test_sync_returns_query_response_and_history(client):
    r = await client.post("/api/v1/chat/sync", json={"question": "  What does P0420 mean?  "})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"].startswith("P0420 means Catalyst.")
    assert body["sources"][0]["chunk_id"] == "P0420"
    assert body["question"] == "What does P0420 mean?"  # whitespace stripped by the DTO
    assert uuid.UUID(body["session_id"]) and body["query_id"] == 1
    h = (await client.get("/api/v1/history?limit=5&offset=0")).json()
    assert h["total"] == 1 and h["items"][0]["best_rerank_score"] == 9.0
    assert h["items"][0]["sources"] == ["obd_codes.json P0420", "2017-F-150-Owners-Manual-English.pdf p.325"]


async def test_sync_returns_503_when_backend_down(client, monkeypatch):
    monkeypatch.setattr(routes.rag_engine, "query_rag", failing_query_rag)
    r = await client.post("/api/v1/chat/sync", json={"question": "What does P0420 mean?"})
    assert r.status_code == 503
    assert r.json() == {"error": "http_503", "detail": "retrieval unavailable: ConnectionError"}


async def test_history_pagination_validated(client):
    assert (await client.get("/api/v1/history?limit=0")).status_code == 422
    assert (await client.get("/api/v1/history?offset=-1")).status_code == 422


async def test_unknown_session_is_404_and_bad_id_is_422(client):
    r = await client.get(f"/api/v1/sessions/{uuid.uuid4()}")
    assert r.status_code == 404 and r.json()["error"] == "http_404"
    assert (await client.get("/api/v1/sessions/123")).status_code == 422


# --------------------------------------------------------------------------- ingest


async def test_ingest_starts_a_background_job(client, monkeypatch):
    seen = {}

    def fake_run(cmd):
        seen["cmd"] = cmd
        return 0, ["Upserted 120 chunks", "Point count matches: 120"]

    monkeypatch.setattr(ingest_jobs, "_run", fake_run)
    r = await client.post(
        "/api/v1/ingest", json={"collection": "test_ci", "limit_pages": 5, "recreate": True}
    )
    assert r.status_code == 202 and r.json()["status"] == "running"
    job_id = r.json()["job_id"]
    for task in list(ingest_jobs._tasks):
        await task
    job = (await client.get(f"/api/v1/ingest/{job_id}")).json()
    assert job["status"] == "succeeded" and job["return_code"] == 0
    assert seen["cmd"][1].endswith("ingest.py")
    assert seen["cmd"][2:] == [
        "--collection",
        "test_ci",
        "--chunk-size",
        "256",
        "--overlap",
        "32",
        "--recreate",
        "--limit-pages",
        "5",
    ]


async def test_ingest_rejects_bad_input_and_concurrent_jobs(client, monkeypatch):
    assert (await client.post("/api/v1/ingest", json={"collection": "bad name!"})).status_code == 422
    assert (await client.post("/api/v1/ingest", json={"chunk_size": 10})).status_code == 422
    monkeypatch.setattr(
        ingest_jobs, "running", lambda: ingest_jobs.IngestJob.model_construct(job_id="abc", status="running")
    )
    r = await client.post("/api/v1/ingest", json={})
    assert r.status_code == 409 and "abc" in r.json()["detail"]
    assert (await client.get("/api/v1/ingest/nope")).status_code == 404


async def test_ingest_requires_api_key_when_configured(client, monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "ingest_api_key", "secret")
    assert (await client.post("/api/v1/ingest", json={})).status_code == 401
    monkeypatch.setattr(
        ingest_jobs,
        "start",
        lambda req: ingest_jobs.IngestJob(
            job_id="j1", status="running", request=req, started_at="2026-01-01T00:00:00Z"
        ),
    )
    r = await client.post("/api/v1/ingest", json={}, headers={"X-API-Key": "secret"})
    assert r.status_code == 202


# --------------------------------------------------------------------------- health, contract


async def test_health_reports_dependencies(client, monkeypatch):
    async def ok():
        return "ok"

    async def down():
        return "down (ConnectError)"

    monkeypatch.setattr(routes, "_check_qdrant", ok)
    monkeypatch.setattr(routes, "_check_ollama", down)
    r = await client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "degraded",
        "qdrant": "ok",
        "postgres": "ok",
        "ollama": "down (ConnectError)",
    }


async def test_openapi_documents_the_contract(client):
    spec = (await client.get("/openapi.json")).json()
    for path in [
        "/api/v1/health",
        "/api/v1/chat/stream",
        "/api/v1/chat/sync",
        "/api/v1/sessions/{session_id}",
        "/api/v1/history",
        "/api/v1/ingest",
        "/api/v1/ingest/{job_id}",
    ]:
        assert path in spec["paths"], path
    req = spec["components"]["schemas"]["QueryRequest"]
    assert req["properties"]["question"]["minLength"] == 3
    assert req["properties"]["question"]["maxLength"] == 1000
    assert req["additionalProperties"] is False
    assert "202" in spec["paths"]["/api/v1/ingest"]["post"]["responses"]


# --------------------------------------------------------------------------- aliases, options


@pytest.mark.parametrize("field", ["question", "query", "prompt"])
async def test_question_field_aliases(client, field):
    CALLS.clear()
    r = await client.post(
        "/api/v1/chat/sync", json={field: "What does P0420 mean?", "top_k": 3, "category": "obd_code"}
    )
    assert r.status_code == 200
    assert CALLS[0]["question"] == "What does P0420 mean?"
    assert CALLS[0]["top_k"] == 3 and CALLS[0]["category"] == "obd_code"


# --------------------------------------------------------------------------- audit, feedback


async def test_audit_log_records_model_tokens_and_cost(client):
    from sqlalchemy import select

    from app.db.models import AuditLog

    await client.post("/api/v1/chat/sync", json={"question": "What does P0420 mean?"})
    async with database.session_factory()() as db:
        rows = (await db.execute(select(AuditLog))).scalars().all()
    assert [(a.event, a.model, a.input_tokens, a.output_tokens, a.cost_usd) for a in rows] == [
        ("llm_call", "mistral:7b-instruct", 500, 12, 0.0)
    ]


async def test_feedback_is_stored_with_the_question(client):
    body = (await client.post("/api/v1/chat/sync", json={"question": "What does P0420 mean?"})).json()
    r = await client.post(
        "/api/v1/feedback", json={"query_id": body["query_id"], "rating": 1, "comment": "clear"}
    )
    assert r.status_code == 200 and r.json() == {"query_id": body["query_id"], "rating": 1}
    s = (await client.get(f"/api/v1/sessions/{body['session_id']}")).json()
    assert s["queries"][0]["feedback_rating"] == 1
    assert (await client.post("/api/v1/feedback", json={"query_id": 999, "rating": -1})).status_code == 404
    assert (await client.post("/api/v1/feedback", json={"query_id": 1, "rating": 5})).status_code == 422


# --------------------------------------------------------------------------- documents


async def test_documents_serves_corpus_files_only(client, monkeypatch, tmp_path):
    pdf = tmp_path / "manual.pdf"
    pdf.write_bytes(b"%PDF-1.4 test")
    monkeypatch.setattr(routes, "_documents", lambda: {"manual.pdf": pdf})
    r = await client.get("/api/v1/documents/manual.pdf")
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert r.content.startswith(b"%PDF")
    assert (await client.get("/api/v1/documents/..%2F..%2F.env")).status_code == 404
    assert (await client.get("/api/v1/documents/secret.pdf")).status_code == 404


async def test_liveness_and_readiness_probes(client, monkeypatch):
    async def ok():
        return "ok (10 points)"

    async def down():
        return "down (ConnectError)"

    assert (await client.get("/health/live")).json() == {"status": "alive"}

    monkeypatch.setattr(routes, "_check_qdrant", ok)
    monkeypatch.setattr(routes, "_check_ollama", down)
    r = await client.get("/health/ready")
    assert r.status_code == 200  # Ollama down does not make the pod unready
    assert r.json()["status"] == "degraded"

    monkeypatch.setattr(routes, "_check_qdrant", down)
    assert (await client.get("/health/ready")).status_code == 503
