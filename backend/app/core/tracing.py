"""Langfuse tracing, enabled when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set.

One trace per question: a root span with child observations for the guardrail, the cache
lookup, retrieval (hybrid + rerank) and the LLM generation (model, prompt, tokens, TTFT), plus
trace scores (best reranker score, refused, cached). Without the keys, or without the
`langfuse` package, every call is a no-op: tracing never changes the answer.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from app.core.config import get_settings

log = logging.getLogger("app.tracing")


class _Noop:
    """Stands in for a Langfuse observation when tracing is off."""

    def start_observation(self, **_: Any) -> _Noop:
        return self

    def update(self, **_: Any) -> _Noop:
        return self

    def end(self, **_: Any) -> _Noop:
        return self

    def score_trace(self, **_: Any) -> None:
        return None


NOOP = _Noop()


@lru_cache(maxsize=1)
def _client() -> Any:
    s = get_settings()
    if not (s.langfuse_public_key and s.langfuse_secret_key):
        return None
    try:
        from langfuse import Langfuse

        return Langfuse(
            public_key=s.langfuse_public_key,
            secret_key=s.langfuse_secret_key,
            host=s.langfuse_host,
            environment=s.environment,
        )
    except Exception as exc:  # package missing or bad configuration
        log.warning("Langfuse disabled: %s", exc)
        return None


def start_trace(name: str, **kwargs: Any) -> Any:
    client = _client()
    if client is None:
        return NOOP
    try:
        return client.start_observation(name=name, as_type="chain", **kwargs)
    except Exception as exc:
        log.warning("trace not started: %s", exc)
        return NOOP


def enabled() -> bool:
    return _client() is not None


def flush() -> None:
    client = _client()
    if client is not None:
        client.flush()
