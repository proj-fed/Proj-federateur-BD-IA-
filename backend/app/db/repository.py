"""Database operations used by the API (all async)."""
from __future__ import annotations

import uuid
from typing import Any, Optional

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.models import AuditLog, ChatSession, CitedChunk, SessionQuery
from app.schemas import DoneEvent, SourceChunk


async def save_exchange(db: AsyncSession, session_id: uuid.UUID, question: str, language: str,
                        sources: list[SourceChunk], done: Optional[DoneEvent] = None,
                        error: Optional[str] = None) -> SessionQuery:
    """Store one question with its answer (or error) and the chunks sent to the LLM.
    The session is created on its first question."""
    session = await db.get(ChatSession, session_id)
    if session is None:
        session = ChatSession(id=session_id)
        db.add(session)
    cited = set(done.cited_chunk_ids) if done else set()
    q = SessionQuery(
        session_id=session_id, question=question,
        language=done.language if done else language,
        answer=done.answer if done else "", status="done" if done else "error", error=error,
        refused=done.refused if done else False, llm_called=done.llm_called if done else False,
        best_rerank_score=max((s.rerank_score for s in sources), default=None),
        chunks=[CitedChunk(rank=s.rank, chunk_id=s.chunk_id, source=s.source, page=s.page,
                           doc_type=s.doc_type, language=s.language,
                           rerank_score=s.rerank_score, cited=s.chunk_id in cited, text=s.text)
                for s in sources],
    )
    if done:
        lat = done.latency
        q.retrieval_ms, q.rerank_ms, q.ttft_ms = lat.retrieval_ms, lat.rerank_ms, lat.ttft_ms
        q.generation_ms, q.total_ms = lat.generation_ms, lat.total_ms
        q.input_tokens, q.output_tokens = done.input_tokens, done.output_tokens
    else:
        db.add(AuditLog(event="query_error", session_id=session_id,
                        detail={"question": question[:200], "error": error}))
    db.add(q)
    await db.commit()
    return q


async def get_session(db: AsyncSession, session_id: uuid.UUID) -> Optional[ChatSession]:
    stmt = (select(ChatSession).where(ChatSession.id == session_id)
            .options(selectinload(ChatSession.queries).selectinload(SessionQuery.chunks)))
    return (await db.execute(stmt)).scalar_one_or_none()


async def history_page(db: AsyncSession, limit: int, offset: int) -> tuple[int, list[SessionQuery]]:
    total = (await db.execute(select(func.count(SessionQuery.id)))).scalar_one()
    stmt = (select(SessionQuery).options(selectinload(SessionQuery.chunks))
            .order_by(SessionQuery.id.desc()).limit(limit).offset(offset))
    return total, list((await db.execute(stmt)).scalars())


async def audit(db: AsyncSession, event: str, detail: dict[str, Any],
                session_id: Optional[uuid.UUID] = None) -> None:
    db.add(AuditLog(event=event, detail=detail, session_id=session_id))
    await db.commit()
