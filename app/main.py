"""FastAPI application: `uvicorn app.main:app --reload` then open http://localhost:8000/docs"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import health_router, router
from app.schemas import ErrorResponse

log = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the embedding, BM25 and reranker models once, off the event loop, so the first
    # request does not pay several seconds of model loading.
    from app.services import retrieval
    try:
        await asyncio.to_thread(retrieval.warm_up)
    except Exception as exc:  # the API still starts; /health reports what is down
        log.warning("model warm-up failed: %s", exc)
    yield


app = FastAPI(
    title="Vehicle Diagnostics & Maintenance Assistant API",
    version="0.4.0",
    description="Bilingual (EN/FR) RAG over the Ford F-150 2017 owner's manuals and the "
                "OBD-II code list: hybrid search (dense + BM25, RRF), cross-encoder rerank, "
                "grounded answers with citations, streamed with Server-Sent Events.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],   # the frontend only, never "*"
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
    """Normalized JSON error, never a Python stack trace to the client."""
    log.exception("unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500,
                        content=ErrorResponse(error="internal_error",
                                              detail=type(exc).__name__).model_dump())


app.include_router(health_router)
app.include_router(router)
