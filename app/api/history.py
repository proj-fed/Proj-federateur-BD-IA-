"""Query history, kept in memory for now (bounded). PostgreSQL persistence replaces it next."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from threading import Lock

from app.schemas import DoneEvent, HistoryItem, HistoryPage, SourceChunk

_MAX = 500
_items: deque[HistoryItem] = deque(maxlen=_MAX)
_lock = Lock()


def record(question: str, done: DoneEvent, sources: list[SourceChunk]) -> None:
    item = HistoryItem(
        timestamp=datetime.now(timezone.utc), question=question, answer=done.answer,
        language=done.language, refused=done.refused, total_ms=done.latency.total_ms,
        ttft_ms=done.latency.ttft_ms,
        best_rerank_score=max((s.rerank_score for s in sources), default=None),
        sources=[f"{s.source} {('p.' + str(s.page)) if s.page else s.chunk_id}" for s in sources],
    )
    with _lock:
        _items.appendleft(item)


def page(limit: int, offset: int) -> HistoryPage:
    with _lock:
        items = list(_items)
    return HistoryPage(total=len(items), limit=limit, offset=offset,
                       items=items[offset:offset + limit])


def clear() -> None:
    with _lock:
        _items.clear()
