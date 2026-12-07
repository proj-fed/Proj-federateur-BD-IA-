"""API v1 routers: health, chat (sync + SSE stream), history.

Every handler is `async def`. CPU-bound work (embeddings, Qdrant client, cross-encoder) runs in
worker threads inside the RAG engine and the LLM is streamed with `astream`, so the event loop
never blocks: while one request waits for Ollama, other requests are served.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncGenerator
from typing import Annotated

import httpx
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from app.api import history
from app.core.config import get_settings
from app.schemas import (DoneEvent, ErrorEvent, HealthResponse, HistoryPage, QueryRequest,
                         QueryResponse, SourcesEvent, TokenEvent)
from app.services import rag_engine

health_router = APIRouter(tags=["health"])
router = APIRouter(prefix="/api/v1", tags=["chat"])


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


async def health_payload() -> HealthResponse:
    qdrant, ollama = await asyncio.gather(_check_qdrant(), _check_ollama())  # concurrent checks
    status = "ok" if qdrant.startswith("ok") and ollama.startswith("ok") else "degraded"
    return HealthResponse(status=status, qdrant=qdrant, ollama=ollama)


@health_router.get("/health", response_model=HealthResponse, summary="API, Qdrant and Ollama status")
async def health() -> HealthResponse:
    return await health_payload()


@router.get("/health", response_model=HealthResponse, summary="Same as /health, versioned path")
async def health_v1() -> HealthResponse:
    return await health_payload()


# --------------------------------------------------------------------------- chat

def _sse(event: str, data: dict) -> str:
    """One Server-Sent Event: `event: <type>` + `data: <json>` + blank line."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post(
    "/chat/stream",
    summary="Ask a question, streamed with Server-Sent Events",
    response_class=StreamingResponse,
    responses={
        200: {"content": {"text/event-stream": {"example": (
            'event: sources\ndata: {"type": "sources", "language": "en", "sources": [...]}\n\n'
            'event: token\ndata: {"type": "token", "content": "P0420"}\n\n'
            'event: done\ndata: {"type": "done", "answer": "...", "latency": {...}}\n\n')}},
              "description": "Events: `sources`, `token` (repeated), then `done` or `error`."},
        422: {"description": "Invalid request (question empty, too short/long, unknown language, extra field)"},
    },
)
async def chat_stream(req: QueryRequest) -> StreamingResponse:
    async def event_stream() -> AsyncGenerator[str, None]:
        sources: list = []
        try:
            async for ev in rag_engine.query_rag(req.question, req.language):
                if isinstance(ev, SourcesEvent):
                    sources = ev.sources
                elif isinstance(ev, DoneEvent):
                    history.record(req.question, ev, sources)
                yield _sse(ev.type, ev.model_dump())
        except asyncio.CancelledError:      # client disconnected: stop generating
            raise
        except Exception as exc:            # never leak a stack trace into the stream
            err = ErrorEvent(stage="generation", message=type(exc).__name__)
            yield _sse(err.type, err.model_dump())

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/chat/sync", response_model=QueryResponse,
             summary="Ask a question, full answer in one JSON response (blocking)",
             responses={422: {"description": "Invalid request"},
                        503: {"description": "Qdrant or the LLM is unavailable"}})
async def chat_sync(req: QueryRequest) -> QueryResponse:
    t0 = time.perf_counter()
    sources, done = [], None
    async for ev in rag_engine.query_rag(req.question, req.language):
        if isinstance(ev, SourcesEvent):
            sources = ev.sources
        elif isinstance(ev, DoneEvent):
            done = ev
        elif isinstance(ev, ErrorEvent):
            raise HTTPException(status_code=503, detail=f"{ev.stage} unavailable: {ev.message}")
        elif isinstance(ev, TokenEvent):
            pass
    assert done is not None
    history.record(req.question, done, sources)
    return QueryResponse(question=req.question, answer=done.answer, language=done.language,
                         refused=done.refused, sources=sources,
                         cited_chunk_ids=done.cited_chunk_ids, latency=done.latency,
                         total_ms=round((time.perf_counter() - t0) * 1000, 1))


@router.get("/history", response_model=HistoryPage, summary="Paginated history of answered questions")
async def get_history(limit: Annotated[int, Query(ge=1, le=100)] = 10,
                      offset: Annotated[int, Query(ge=0)] = 0) -> HistoryPage:
    return history.page(limit, offset)
