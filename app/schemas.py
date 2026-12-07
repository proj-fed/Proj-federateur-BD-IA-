"""Pydantic v2 models: the events streamed by the RAG engine and the API request."""
from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class SourceChunk(BaseModel):
    """One retrieved chunk, as shown to the user next to the answer."""
    rank: int
    chunk_id: str
    text: str
    source: str
    page: Optional[int] = None
    doc_type: str
    language: str
    rerank_score: float


class Latency(BaseModel):
    retrieval_ms: float          # embeddings + hybrid search in Qdrant
    rerank_ms: float             # cross-encoder
    ttft_ms: Optional[float]     # question received -> first answer token
    generation_ms: float         # LLM streaming (0 when the engine refuses without the LLM)
    total_ms: float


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


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    stage: Literal["retrieval", "generation"]
    message: str


RagEvent = Annotated[Union[SourcesEvent, TokenEvent, DoneEvent, ErrorEvent],
                     Field(discriminator="type")]


class QueryRequest(BaseModel):
    """Body of POST /api/v1/chat/stream. Invalid input is rejected with HTTP 422."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=3, max_length=1000,
                          examples=["What does diagnostic code P0420 mean?"])
    language: Literal["auto", "en", "fr"] = "auto"


class QueryResponse(BaseModel):
    """Body of POST /api/v1/chat/sync."""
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
    ollama: str


class HistoryItem(BaseModel):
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


class ErrorResponse(BaseModel):
    error: str
    detail: str
