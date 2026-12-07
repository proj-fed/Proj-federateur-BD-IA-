"""Async database access: SQLAlchemy 2 (asyncio) with asyncpg on PostgreSQL.

One engine per process, created lazily from `DATABASE_URL`. Request handlers get a session
through the `get_db` dependency; the SSE stream opens its own short session after the answer is
complete (a request-scoped session cannot outlive the start of a streaming response).
Tests call `init_engine("sqlite+aiosqlite://")` to run on an in-memory database.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any, Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


_engine: Optional[AsyncEngine] = None
_factory: Optional[async_sessionmaker[AsyncSession]] = None


def init_engine(url: Optional[str] = None) -> AsyncEngine:
    """(Re)create the engine and the session factory."""
    global _engine, _factory
    url = url or get_settings().database_url
    kwargs: dict[str, Any]
    if url.startswith("sqlite"):
        # in-memory SQLite for tests: one shared connection
        kwargs = {"connect_args": {"check_same_thread": False}, "poolclass": StaticPool}
    else:
        kwargs = {"pool_size": 5, "max_overflow": 10, "pool_pre_ping": True, "pool_recycle": 1800}
    _engine = create_async_engine(url, **kwargs)
    _factory = async_sessionmaker(_engine, expire_on_commit=False)
    return _engine


def get_engine() -> AsyncEngine:
    return _engine if _engine is not None else init_engine()


def session_factory() -> async_sessionmaker[AsyncSession]:
    get_engine()
    assert _factory is not None
    return _factory


async def create_tables() -> None:
    from app.db import models  # noqa: F401  (registers the tables on Base.metadata)

    async with get_engine().begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def ping() -> None:
    async with get_engine().connect() as conn:
        await conn.execute(text("SELECT 1"))


async def dispose() -> None:
    if _engine is not None:
        await _engine.dispose()


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency: one session per request, closed afterwards."""
    async with session_factory()() as session:
        yield session
