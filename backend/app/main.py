"""FastAPI application.

uvicorn app.main:app --app-dir backend --port 8000     (from the repository root)
then open http://localhost:8000/docs
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routes import health_router, router
from app.core.config import get_settings
from app.db import database
from app.schemas import ErrorResponse

log = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tables are created if missing (idempotent). The API still starts when PostgreSQL is down:
    # answers are served, persistence is skipped and /health reports it.
    try:
        await database.create_tables()
    except Exception as exc:
        log.warning("database not ready: %s", type(exc).__name__)
    # Load the embedding, BM25 and reranker models once, off the event loop, so the first
    # request does not pay several seconds of model loading.
    from app.services import retrieval

    try:
        await asyncio.to_thread(retrieval.warm_up)
    except Exception as exc:
        log.warning("model warm-up failed: %s", exc)
    yield
    from app.core import tracing

    tracing.flush()
    await database.dispose()


app = FastAPI(
    title="Vehicle Diagnostics & Maintenance Assistant API",
    version="0.7.0",
    description="Bilingual (EN/FR) RAG over the Ford F-150 2017 owner's manuals and the "
    "OBD-II code list: hybrid search (dense + BM25, RRF), cross-encoder rerank, "
    "grounded answers with citations, streamed with Server-Sent Events. "
    "Every exchange is stored in PostgreSQL with the chunks it used.",
    lifespan=lifespan,
    openapi_tags=[
        {"name": "chat", "description": "Ask questions (SSE stream or one JSON response)"},
        {"name": "sessions", "description": "Stored conversations and history"},
        {"name": "ingest", "description": "Index the corpus into Qdrant"},
        {"name": "health", "description": "Dependency status"},
    ],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,  # the frontend only, never "*"
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
    expose_headers=["X-Session-Id"],
)


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Same JSON shape for every HTTP error (404, 401, 409, 503...)."""
    return JSONResponse(
        status_code=exc.status_code,
        headers=getattr(exc, "headers", None),
        content=ErrorResponse(error=f"http_{exc.status_code}", detail=str(exc.detail)).model_dump(),
    )


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """422 with the same envelope as the other errors; `detail` lists every invalid field."""
    errors = [{k: v for k, v in e.items() if k in ("type", "loc", "msg")} for e in exc.errors()]
    return JSONResponse(
        status_code=422, content={"error": "validation_error", "detail": jsonable_encoder(errors)}
    )


@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
    """Normalized JSON error, never a Python stack trace to the client."""
    log.exception("unhandled error on %s", request.url.path)
    return JSONResponse(
        status_code=500, content=ErrorResponse(error="internal_error", detail=type(exc).__name__).model_dump()
    )


app.include_router(health_router)
app.include_router(router)
