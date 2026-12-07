"""API v1 routers: health, chat (SSE stream + sync), sessions, history, ingest.

Every handler is `async def`. CPU-bound work (embeddings, Qdrant client, cross-encoder) runs in
worker threads inside the RAG engine and the LLM is streamed with `astream`; PostgreSQL is
reached through SQLAlchemy async + asyncpg. The event loop never blocks: while one request
waits for Ollama, other requests are served.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Annotated, Optional

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db import repository
from app.db.database import get_db, ping, session_factory
from app.schemas import (
    DoneEvent,
    ErrorEvent,
    ErrorResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    HistoryItem,
    HistoryPage,
    IngestJob,
    IngestRequest,
    QueryRequest,
    QueryResponse,
    SessionDetail,
    SourceChunk,
    SourcesEvent,
)
from app.services import ingest_jobs, rag_engine

log = logging.getLogger("app.api")

health_router = APIRouter(tags=["health"])
router = APIRouter(prefix="/api/v1")

DB = Annotated[AsyncSession, Depends(get_db)]


# --------------------------------------------------------------------------- health


async def _check_qdrant() -> str:
    s = get_settings()
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            r = await client.get(f"{s.qdrant_url}/collections/{s.qdrant_collection}")
        if r.status_code != 200:
            return f"down (collection '{s.qdrant_collection}' not found)"
        points = r.json()["result"]["points_count"]
        return f"ok ({points} points)"
    except Exception as exc:
        return f"down ({type(exc).__name__})"


async def _check_ollama() -> str:
    s = get_settings()
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            r = await client.get(f"{s.ollama_url}/api/tags")
        names = [m["name"] for m in r.json().get("models", [])]
        return "ok" if s.llm_model in names else f"down (model {s.llm_model} not pulled)"
    except Exception as exc:
        return f"down ({type(exc).__name__})"


async def _check_postgres() -> str:
    try:
        await asyncio.wait_for(ping(), timeout=2)
        return "ok"
    except Exception as exc:
        return f"down ({type(exc).__name__})"


async def health_payload() -> HealthResponse:
    # the three dependencies are checked concurrently
    qdrant, postgres, ollama = await asyncio.gather(_check_qdrant(), _check_postgres(), _check_ollama())
    ok = all(v.startswith("ok") for v in (qdrant, postgres, ollama))
    return HealthResponse(status="ok" if ok else "degraded", qdrant=qdrant, postgres=postgres, ollama=ollama)


@health_router.get(
    "/health", response_model=HealthResponse, summary="API, Qdrant, PostgreSQL and Ollama status"
)
async def health() -> HealthResponse:
    return await health_payload()


@health_router.get("/health/live", summary="Liveness probe: the process answers")
async def live() -> dict[str, str]:
    return {"status": "alive"}


@health_router.get(
    "/health/ready",
    response_model=HealthResponse,
    summary="Readiness probe: 200 when Qdrant and PostgreSQL answer, 503 otherwise",
    responses={503: {"model": HealthResponse}},
)
async def ready(response: Response) -> HealthResponse:
    # Ollama is reported but not required: without it the pod still serves refusals, history
    # and sources, and taking every replica out of the Service would not bring the LLM back.
    payload = await health_payload()
    if not (payload.qdrant.startswith("ok") and payload.postgres.startswith("ok")):
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return payload


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["health"],
    summary="API, Qdrant, PostgreSQL and Ollama status (versioned path)",
)
async def health_v1() -> HealthResponse:
    return await health_payload()


# --------------------------------------------------------------------------- chat


def _sse(event: str, data: dict) -> str:
    """One Server-Sent Event: `event: <type>` + `data: <json>` + blank line."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _store(
    session_id: uuid.UUID,
    req: QueryRequest,
    sources: list[SourceChunk],
    done: Optional[DoneEvent] = None,
    error: Optional[str] = None,
) -> Optional[int]:
    """Persist the exchange; a database outage must not break the answer."""
    try:
        async with session_factory()() as db:
            q = await repository.save_exchange(
                db, session_id, req.question, req.language, sources, done, error
            )
            return q.id
    except Exception as exc:
        log.warning("exchange not stored (%s)", type(exc).__name__)
        return None


@router.post(
    "/chat/stream",
    tags=["chat"],
    summary="Ask a question, streamed with Server-Sent Events",
    response_class=StreamingResponse,
    responses={
        200: {
            "content": {
                "text/event-stream": {
                    "example": (
                        'event: sources\ndata: {"type": "sources", "language": "en", "sources": [...]}\n\n'
                        'event: token\ndata: {"type": "token", "content": "P0420"}\n\n'
                        'event: done\ndata: {"type": "done", "answer": "...", "session_id": "...", '
                        '"latency": {...}}\n\n'
                    )
                }
            },
            "description": "Events: `sources`, `token` (repeated), then `done` or `error`. "
            "Header `X-Session-Id` gives the conversation id.",
        },
        422: {
            "description": "Invalid request (question empty, too short/long, unknown "
            "language, extra field, malformed session id)"
        },
    },
)
async def chat_stream(req: QueryRequest) -> StreamingResponse:
    session_id = req.session_id or uuid.uuid4()

    async def event_stream() -> AsyncGenerator[str, None]:
        sources: list[SourceChunk] = []
        try:
            async for ev in rag_engine.query_rag(
                req.question, req.language, top_k=req.top_k, category=req.category, session_id=str(session_id)
            ):
                if isinstance(ev, SourcesEvent):
                    sources = ev.sources
                elif isinstance(ev, DoneEvent):
                    qid = await _store(session_id, req, sources, done=ev)
                    ev = ev.model_copy(update={"session_id": str(session_id), "query_id": qid})
                elif isinstance(ev, ErrorEvent):
                    await _store(session_id, req, sources, error=f"{ev.stage}: {ev.message}")
                yield _sse(ev.type, ev.model_dump())
        except asyncio.CancelledError:
            # client disconnected (Stop button): the cancellation closes the LLM stream, so
            # Ollama stops generating and no further tokens are produced
            log.info("stream cancelled by the client (session %s)", session_id)
            raise
        except Exception as exc:  # never leak a stack trace into the stream
            err = ErrorEvent(stage="generation", message=type(exc).__name__)
            yield _sse(err.type, err.model_dump())

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Session-Id": str(session_id)},
    )


@router.post(
    "/chat/sync",
    response_model=QueryResponse,
    tags=["chat"],
    summary="Ask a question, full answer in one JSON response (blocking)",
    responses={
        422: {"description": "Invalid request"},
        503: {"model": ErrorResponse, "description": "Qdrant or the LLM is unavailable"},
    },
)
async def chat_sync(req: QueryRequest) -> QueryResponse:
    t0 = time.perf_counter()
    session_id = req.session_id or uuid.uuid4()
    sources: list[SourceChunk] = []
    done: Optional[DoneEvent] = None
    async for ev in rag_engine.query_rag(
        req.question, req.language, top_k=req.top_k, category=req.category, session_id=str(session_id)
    ):
        if isinstance(ev, SourcesEvent):
            sources = ev.sources
        elif isinstance(ev, DoneEvent):
            done = ev
        elif isinstance(ev, ErrorEvent):
            await _store(session_id, req, sources, error=f"{ev.stage}: {ev.message}")
            raise HTTPException(status_code=503, detail=f"{ev.stage} unavailable: {ev.message}")
    if done is None:
        raise HTTPException(status_code=503, detail="generation ended without an answer")
    qid = await _store(session_id, req, sources, done=done)
    return QueryResponse(
        session_id=str(session_id),
        query_id=qid,
        question=req.question,
        answer=done.answer,
        language=done.language,
        refused=done.refused,
        sources=sources,
        cited_chunk_ids=done.cited_chunk_ids,
        latency=done.latency,
        total_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


# --------------------------------------------------------------------------- sessions, history


@router.get(
    "/sessions/{session_id}",
    response_model=SessionDetail,
    tags=["sessions"],
    summary="A conversation: its questions, answers and the chunks each answer used",
    responses={404: {"model": ErrorResponse, "description": "Unknown session"}},
)
async def get_session(session_id: uuid.UUID, db: DB) -> SessionDetail:
    session = await repository.get_session(db, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    return SessionDetail.model_validate(session)


@router.get(
    "/history",
    response_model=HistoryPage,
    tags=["sessions"],
    summary="Latest questions across all sessions (paginated)",
)
async def get_history(
    db: DB, limit: Annotated[int, Query(ge=1, le=100)] = 10, offset: Annotated[int, Query(ge=0)] = 0
) -> HistoryPage:
    total, rows = await repository.history_page(db, limit, offset)
    items = [
        HistoryItem(
            id=q.id,
            session_id=str(q.session_id),
            status=q.status,
            timestamp=q.created_at,
            question=q.question,
            answer=q.answer,
            language=q.language,
            refused=q.refused,
            total_ms=q.total_ms or 0.0,
            ttft_ms=q.ttft_ms,
            best_rerank_score=q.best_rerank_score,
            sources=[f"{c.source} {('p.' + str(c.page)) if c.page else c.chunk_id}" for c in q.chunks],
        )
        for q in rows
    ]
    return HistoryPage(total=total, limit=limit, offset=offset, items=items)


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    tags=["sessions"],
    summary="Rate an answer (thumbs up / down), stored with the question",
    responses={404: {"model": ErrorResponse, "description": "Unknown question id"}},
)
async def post_feedback(req: FeedbackRequest, db: DB) -> FeedbackResponse:
    q = await repository.save_feedback(db, req.query_id, req.rating, req.comment)
    if q is None:
        raise HTTPException(status_code=404, detail="question not found")
    return FeedbackResponse(query_id=req.query_id, rating=req.rating)


# --------------------------------------------------------------------------- documents


def _documents() -> dict[str, Path]:
    """The corpus files that can be opened from a citation (allow-list, no user paths)."""
    root = ingest_jobs.REPO_ROOT / "data" / "raw"
    files = sorted((root / "manuals").glob("*.pdf")) + [root / "obd_codes.json"]
    return {f.name: f for f in files if f.is_file()}


@router.get(
    "/documents/{name}",
    tags=["sessions"],
    response_class=FileResponse,
    summary="Source document of a citation (PDF manual or OBD-II code list)",
    responses={404: {"model": ErrorResponse, "description": "Unknown document"}},
)
async def get_document(name: str) -> FileResponse:
    path = _documents().get(name)
    if path is None:
        raise HTTPException(status_code=404, detail="document not found")
    media = "application/pdf" if path.suffix == ".pdf" else "application/json"
    return FileResponse(path, media_type=media, filename=name, content_disposition_type="inline")


# --------------------------------------------------------------------------- ingest


def _check_admin(x_api_key: Annotated[Optional[str], Header()] = None) -> None:
    expected = get_settings().ingest_api_key
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


@router.post(
    "/ingest",
    response_model=IngestJob,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["ingest"],
    dependencies=[Depends(_check_admin)],
    summary="Index the corpus (PDF manuals + OBD-II codes) into Qdrant, in the background",
    responses={
        401: {"description": "X-API-Key required (when INGEST_API_KEY is set)"},
        409: {"model": ErrorResponse, "description": "A job is already running"},
    },
)
async def start_ingest(req: IngestRequest) -> IngestJob:
    try:
        return ingest_jobs.start(req)
    except ingest_jobs.IngestBusy:
        job = ingest_jobs.running()
        raise HTTPException(
            status_code=409, detail=f"ingest job {job.job_id if job else '?'} already running"
        ) from None


@router.get(
    "/ingest/{job_id}",
    response_model=IngestJob,
    tags=["ingest"],
    summary="Status of an ingest job",
    responses={404: {"model": ErrorResponse, "description": "Unknown job"}},
)
async def ingest_status(job_id: str) -> IngestJob:
    job = ingest_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job
