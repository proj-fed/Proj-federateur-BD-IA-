"""Tables: chat sessions, the questions asked in them, the chunks each answer used, audit log.

    chat_sessions 1──n session_queries 1──n cited_chunks
    cited_chunks also reference their session directly (one join to audit a conversation)
    audit_logs: one row per LLM call (model, tokens, estimated cost in USD), errors, guardrail
    blocks and ingest jobs

Every answered (or failed) question is stored with its latencies and the exact chunks sent to
the LLM, with their reranker score and whether the answer cited them: an answer can always be
traced back to its sources.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any, Optional

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


def utcnow() -> datetime:
    return datetime.now(UTC)


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    queries: Mapped[list[SessionQuery]] = relationship(
        back_populates="session", cascade="all, delete-orphan", order_by="SessionQuery.id"
    )


class SessionQuery(Base):
    __tablename__ = "session_queries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chat_sessions.id", ondelete="CASCADE"), index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    question: Mapped[str] = mapped_column(Text)
    language: Mapped[str] = mapped_column(String(8))
    answer: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(16), default="done")  # done | error
    error: Mapped[Optional[str]] = mapped_column(Text, default=None)
    refused: Mapped[bool] = mapped_column(Boolean, default=False)
    llm_called: Mapped[bool] = mapped_column(Boolean, default=False)
    best_rerank_score: Mapped[Optional[float]] = mapped_column(Float, default=None)
    retrieval_ms: Mapped[Optional[float]] = mapped_column(Float, default=None)
    rerank_ms: Mapped[Optional[float]] = mapped_column(Float, default=None)
    ttft_ms: Mapped[Optional[float]] = mapped_column(Float, default=None)
    generation_ms: Mapped[Optional[float]] = mapped_column(Float, default=None)
    total_ms: Mapped[Optional[float]] = mapped_column(Float, default=None)
    input_tokens: Mapped[Optional[int]] = mapped_column(Integer, default=None)
    output_tokens: Mapped[Optional[int]] = mapped_column(Integer, default=None)
    cached: Mapped[bool] = mapped_column(Boolean, default=False)
    blocked: Mapped[Optional[str]] = mapped_column(String(32), default=None)  # guardrail reason
    feedback_rating: Mapped[Optional[int]] = mapped_column(Integer, default=None)  # -1 / +1
    feedback_comment: Mapped[Optional[str]] = mapped_column(Text, default=None)

    session: Mapped[ChatSession] = relationship(back_populates="queries")
    chunks: Mapped[list[CitedChunk]] = relationship(
        back_populates="query", cascade="all, delete-orphan", order_by="CitedChunk.rank"
    )


class CitedChunk(Base):
    __tablename__ = "cited_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    query_id: Mapped[int] = mapped_column(ForeignKey("session_queries.id", ondelete="CASCADE"), index=True)
    session_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chat_sessions.id", ondelete="CASCADE"), index=True
    )
    rank: Mapped[int] = mapped_column(Integer)
    chunk_id: Mapped[str] = mapped_column(String(128), index=True)
    source: Mapped[str] = mapped_column(String(255))
    page: Mapped[Optional[int]] = mapped_column(Integer, default=None)
    doc_type: Mapped[str] = mapped_column(String(32))
    language: Mapped[str] = mapped_column(String(8))
    rerank_score: Mapped[float] = mapped_column(Float)  # cross-encoder logit
    similarity: Mapped[Optional[float]] = mapped_column(Float, default=None)  # cosine (dense)
    hybrid_rank: Mapped[Optional[int]] = mapped_column(Integer, default=None)  # rank after RRF
    cited: Mapped[bool] = mapped_column(Boolean, default=False)  # cited in the answer
    text: Mapped[str] = mapped_column(Text)

    query: Mapped[SessionQuery] = relationship(back_populates="chunks")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    event: Mapped[str] = mapped_column(String(64), index=True)  # llm_call, query_error, ...
    session_id: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid, default=None)
    query_id: Mapped[Optional[int]] = mapped_column(Integer, default=None, index=True)
    model: Mapped[Optional[str]] = mapped_column(String(128), default=None)
    input_tokens: Mapped[Optional[int]] = mapped_column(Integer, default=None)
    output_tokens: Mapped[Optional[int]] = mapped_column(Integer, default=None)
    cost_usd: Mapped[Optional[float]] = mapped_column(Float, default=None)
    detail: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
