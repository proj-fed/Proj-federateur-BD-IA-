"""Pydantic v2 models: the events streamed by the RAG engine and the API request."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Literal, Optional, Union

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class SourceChunk(BaseModel):
    """One retrieved chunk, as shown to the user next to the answer."""

    rank: int
    chunk_id: str
    text: str
    source: str
    page: Optional[int] = None
    doc_type: str
    language: str
    rerank_score: float  # cross-encoder logit
    dense_score: Optional[float] = None  # cosine similarity, when found by the dense search
    hybrid_rank: Optional[int] = None  # rank after RRF, before reranking
    doc_id: Optional[str] = None
    doc_title: Optional[str] = None
    doc_sha256: Optional[str] = None
    ingested_at: Optional[str] = None


class Latency(BaseModel):
    retrieval_ms: float  # query encoding + hybrid search + RRF
    rerank_ms: float  # cross-encoder
    ttft_ms: Optional[float]  # question received -> first answer token
    generation_ms: float  # LLM streaming (0 when the engine refuses without the LLM)
    total_ms: float
    embed_ms: Optional[float] = None  # dense + BM25 query encoding (in parallel)
    dense_ms: Optional[float] = None  # Qdrant dense search
    sparse_ms: Optional[float] = None  # Qdrant BM25 search


class StatusEvent(BaseModel):
    """Progress of the pipeline, shown to the user while waiting for the first token."""

    type: Literal["status"] = "status"
    stage: Literal["guardrail", "cache", "retrieval", "rerank", "generation"]


class SourcesEvent(BaseModel):
    type: Literal["sources"] = "sources"
    language: str
    sources: list[SourceChunk]


class TokenEvent(BaseModel):
    type: Literal["token"] = "token"
    content: str


class DoneEvent(BaseModel):
    type: Literal["done"] = "done"
    answer: str
    language: str
    refused: bool
    llm_called: bool
    cited_chunk_ids: list[str] = []
    latency: Latency
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    model: Optional[str] = None
    cost_usd: Optional[float] = None  # estimate from the token counts (0 for a local model)
    cached: bool = False  # served from the semantic cache
    cache_similarity: Optional[float] = None
    blocked: Optional[str] = None  # guardrail that blocked the question, if any
    session_id: Optional[str] = None  # set by the API once the exchange is stored
    query_id: Optional[int] = None


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    stage: Literal["retrieval", "generation"]
    message: str


RagEvent = Annotated[
    Union[StatusEvent, SourcesEvent, TokenEvent, DoneEvent, ErrorEvent], Field(discriminator="type")
]


class QueryRequest(BaseModel):
    """Body of POST /api/v1/chat/stream. Invalid input is rejected with HTTP 422."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(
        min_length=3,
        max_length=1000,
        validation_alias=AliasChoices("question", "query", "prompt"),
        examples=["What does diagnostic code P0420 mean?"],
    )
    language: Literal["auto", "en", "fr"] = "auto"
    top_k: Optional[int] = Field(
        default=None, ge=1, le=20, description="Chunks sent to the LLM at most (default 6)"
    )
    category: Optional[Literal["manual", "obd_code"]] = Field(
        default=None, description="Search only the owner's manuals or only the OBD-II codes"
    )
    session_id: Optional[uuid.UUID] = Field(
        default=None, description="Conversation to append to; omitted = a new session is created"
    )


class QueryResponse(BaseModel):
    """Body of POST /api/v1/chat/sync."""

    session_id: Optional[str] = None
    query_id: Optional[int] = None
    question: str
    answer: str
    language: str
    refused: bool
    sources: list[SourceChunk]
    cited_chunk_ids: list[str]
    latency: Latency
    total_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    qdrant: str
    postgres: str
    ollama: str


class HistoryItem(BaseModel):
    id: int
    session_id: str
    status: str
    timestamp: datetime
    question: str
    answer: str
    language: str
    refused: bool
    total_ms: float
    ttft_ms: Optional[float]
    best_rerank_score: Optional[float]
    sources: list[str]


class HistoryPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[HistoryItem]


class CitedChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    rank: int
    chunk_id: str
    source: str
    page: Optional[int]
    doc_type: str
    language: str
    rerank_score: float
    similarity: Optional[float] = None
    hybrid_rank: Optional[int] = None
    cited: bool
    text: str


class QueryRecord(BaseModel):
    """One stored question of a session, with the chunks its answer was generated from."""

    model_config = ConfigDict(from_attributes=True)
    id: int
    created_at: datetime
    question: str
    language: str
    answer: str
    status: str
    error: Optional[str]
    refused: bool
    llm_called: bool
    best_rerank_score: Optional[float]
    ttft_ms: Optional[float]
    total_ms: Optional[float]
    cached: bool = False
    blocked: Optional[str] = None
    feedback_rating: Optional[int] = None
    chunks: list[CitedChunkOut]


class SessionDetail(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    created_at: datetime
    updated_at: datetime
    queries: list[QueryRecord]


class IngestRequest(BaseModel):
    """Body of POST /api/v1/ingest: (re)index the corpus into a Qdrant collection."""

    model_config = ConfigDict(extra="forbid")
    collection: str = Field(default="manuals_256", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    chunk_size: int = Field(default=256, ge=64, le=2048)
    overlap: int = Field(default=32, ge=0, le=512)
    recreate: bool = Field(
        default=False, description="Drop and rebuild the collection (required after a change of chunk size)"
    )
    limit_pages: Optional[int] = Field(default=None, ge=1, description="Only pages <= N (quick test)")


class IngestJob(BaseModel):
    job_id: str
    status: Literal["running", "succeeded", "failed"]
    request: IngestRequest
    started_at: datetime
    finished_at: Optional[datetime] = None
    return_code: Optional[int] = None
    log_tail: list[str] = []


class FeedbackRequest(BaseModel):
    """User rating of one answer (thumbs up / down)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query_id: int = Field(ge=1)
    rating: Literal[-1, 1]
    comment: Optional[str] = Field(default=None, max_length=500)


class FeedbackResponse(BaseModel):
    query_id: int
    rating: int


class ErrorResponse(BaseModel):
    error: str
    detail: str
