"""Database operations used by the API (all async, one transaction per operation)."""

from __future__ import annotations

import uuid
from typing import Any, Optional

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.models import AuditLog, ChatSession, CitedChunk, SessionQuery
from app.schemas import DoneEvent, SourceChunk


async def save_exchange(
    db: AsyncSession,
    session_id: uuid.UUID,
    question: str,
    language: str,
    sources: list[SourceChunk],
    done: Optional[DoneEvent] = None,
    error: Optional[str] = None,
) -> SessionQuery:
    """Store one question with its answer (or error), the chunks sent to the LLM and an audit
    entry (model, tokens, cost), in a single transaction. The session is created on its first
    question."""
    cited = set(done.cited_chunk_ids) if done else set()
    async with db.begin():
        if await db.get(ChatSession, session_id) is None:
            db.add(ChatSession(id=session_id))
            await db.flush()
        q = SessionQuery(
            session_id=session_id,
            question=question,
            language=done.language if done else language,
            answer=done.answer if done else "",
            status="done" if done else "error",
            error=error,
            refused=done.refused if done else False,
            llm_called=done.llm_called if done else False,
            cached=done.cached if done else False,
            blocked=done.blocked if done else None,
            best_rerank_score=max((s.rerank_score for s in sources), default=None),
            chunks=[
                CitedChunk(
                    session_id=session_id,
                    rank=s.rank,
                    chunk_id=s.chunk_id,
                    source=s.source,
                    page=s.page,
                    doc_type=s.doc_type,
                    language=s.language,
                    rerank_score=s.rerank_score,
                    similarity=s.dense_score,
                    hybrid_rank=s.hybrid_rank,
                    cited=s.chunk_id in cited,
                    text=s.text,
                )
                for s in sources
            ],
        )
        if done:
            lat = done.latency
            q.retrieval_ms, q.rerank_ms, q.ttft_ms = lat.retrieval_ms, lat.rerank_ms, lat.ttft_ms
            q.generation_ms, q.total_ms = lat.generation_ms, lat.total_ms
            q.input_tokens, q.output_tokens = done.input_tokens, done.output_tokens
        db.add(q)
        await db.flush()  # q.id is needed by the audit entry
        if done is None:
            db.add(
                AuditLog(
                    event="query_error",
                    session_id=session_id,
                    query_id=q.id,
                    detail={"question": question[:200], "error": error},
                )
            )
        elif done.blocked:
            db.add(
                AuditLog(
                    event="guardrail_block",
                    session_id=session_id,
                    query_id=q.id,
                    detail={"reason": done.blocked, "question": question[:200]},
                )
            )
        elif done.llm_called and not done.cached:
            db.add(
                AuditLog(
                    event="llm_call",
                    session_id=session_id,
                    query_id=q.id,
                    model=done.model,
                    input_tokens=done.input_tokens,
                    output_tokens=done.output_tokens,
                    cost_usd=done.cost_usd,
                    detail={"ttft_ms": done.latency.ttft_ms, "total_ms": done.latency.total_ms},
                )
            )
    return q


async def save_feedback(
    db: AsyncSession, query_id: int, rating: int, comment: Optional[str]
) -> Optional[SessionQuery]:
    async with db.begin():
        q = await db.get(SessionQuery, query_id)
        if q is None:
            return None
        q.feedback_rating, q.feedback_comment = rating, comment
        db.add(
            AuditLog(
                event="feedback",
                session_id=q.session_id,
                query_id=query_id,
                detail={"rating": rating, "comment": comment},
            )
        )
    return q


async def get_session(db: AsyncSession, session_id: uuid.UUID) -> Optional[ChatSession]:
    stmt = (
        select(ChatSession)
        .where(ChatSession.id == session_id)
        .options(selectinload(ChatSession.queries).selectinload(SessionQuery.chunks))
    )
    return (await db.execute(stmt)).scalar_one_or_none()


async def history_page(db: AsyncSession, limit: int, offset: int) -> tuple[int, list[SessionQuery]]:
    total = (await db.execute(select(func.count(SessionQuery.id)))).scalar_one()
    stmt = (
        select(SessionQuery)
        .options(selectinload(SessionQuery.chunks))
        .order_by(SessionQuery.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return total, list((await db.execute(stmt)).scalars())


async def audit(
    db: AsyncSession, event: str, detail: dict[str, Any], session_id: Optional[uuid.UUID] = None
) -> None:
    async with db.begin():
        db.add(AuditLog(event=event, detail=detail, session_id=session_id))
