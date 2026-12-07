"""Consolidated RAG engine.

    async for event in query_rag("What does P0420 mean?"):
        ...

`query_rag` streams typed events (see app/schemas.py):

1. `sources`  the chunks selected for the prompt: text, file, page, reranker score;
2. `token`    answer tokens as the LLM produces them (or the refusal sentence);
3. `done`     the full answer, refusal flag, cited chunks, per-stage latency, token counts;
   or `error` if retrieval or generation fails (the stream then ends).

Pipeline: language detection -> hybrid retrieval (dense + BM25, RRF, top `fetch_k`) ->
cross-encoder rerank -> relevance cutoff -> top `top_k` -> grounded prompt ->
`ChatOllama.astream`. When nothing relevant is retrieved, the refusal sentence is returned
without calling the LLM.

CPU-bound steps (embeddings, Qdrant client, cross-encoder) run in a worker thread so the
event loop stays free for other requests.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator
from functools import lru_cache
from typing import Any, Optional

from app.core.config import get_settings
from app.schemas import (DoneEvent, ErrorEvent, Latency, RagEvent, SourceChunk, SourcesEvent,
                         TokenEvent)
from app.services import retrieval
from app.services.language import resolve_language
from app.services.prompt import REFUSAL, build_messages, cited_chunk_ids, is_refusal
from app.services.retrieval import Chunk


@lru_cache(maxsize=1)
def get_llm():
    from langchain_ollama import ChatOllama
    s = get_settings()
    return ChatOllama(model=s.llm_model, base_url=s.ollama_url, temperature=s.temperature,
                      num_predict=s.num_predict, num_ctx=s.num_ctx,
                      client_kwargs={"timeout": s.llm_timeout_s})


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _to_source(rank: int, c: Chunk) -> SourceChunk:
    return SourceChunk(rank=rank, chunk_id=c.chunk_id, text=c.text, source=c.source,
                       page=c.page, doc_type=c.doc_type, language=c.language,
                       rerank_score=round(c.rerank_score, 4))


def nothing_relevant(selected: list[Chunk], min_score: Optional[float]) -> bool:
    """True when the engine must refuse without calling the LLM."""
    if not selected:
        return True
    return min_score is not None and selected[0].rerank_score < min_score


async def query_rag(query: str, language: str = "auto", *,
                    llm: Any = None) -> AsyncGenerator[RagEvent, None]:
    """Answer `query` from the corpus, streaming typed events.

    `language` is "auto" (detected from the question), "en" or "fr". `llm` is an injection
    point (any LangChain chat model); by default the Ollama model from the settings.
    """
    s = get_settings()
    t0 = time.perf_counter()
    lang = resolve_language(query, language)

    # 1. retrieval: hybrid search, rerank, relevance cutoff -----------------------------
    try:
        t = time.perf_counter()
        candidates = await asyncio.to_thread(retrieval.hybrid_search, query, lang, s.fetch_k)
        retrieval_ms = _ms(t)
        t = time.perf_counter()
        ranked = await asyncio.to_thread(retrieval.rerank, query, candidates)
        selected = retrieval.apply_cutoff(ranked, s.rerank_margin, s.top_k)
        rerank_ms = _ms(t)
    except Exception as exc:  # Qdrant down, model download failure, ...
        yield ErrorEvent(stage="retrieval", message=f"{type(exc).__name__}: {exc}")
        return

    yield SourcesEvent(language=lang,
                       sources=[_to_source(i, c) for i, c in enumerate(selected, 1)])

    # 2. refusal without LLM when nothing relevant was retrieved -----------------------
    if nothing_relevant(selected, s.min_rerank_score):
        refusal = REFUSAL[lang]
        yield TokenEvent(content=refusal)
        yield DoneEvent(answer=refusal, language=lang, refused=True, llm_called=False,
                        latency=Latency(retrieval_ms=retrieval_ms, rerank_ms=rerank_ms,
                                        ttft_ms=_ms(t0), generation_ms=0.0, total_ms=_ms(t0)))
        return

    # 3. grounded generation, streamed ---------------------------------------------------
    llm = llm or get_llm()
    messages = build_messages(query, selected, lang)
    parts: list[str] = []
    ttft_ms: Optional[float] = None
    usage: dict = {}
    t = time.perf_counter()
    try:
        async for chunk in llm.astream(messages):
            if getattr(chunk, "usage_metadata", None):
                usage = chunk.usage_metadata
            token = chunk.content if isinstance(chunk.content, str) else ""
            if not token:
                continue
            if ttft_ms is None:
                ttft_ms = _ms(t0)
            parts.append(token)
            yield TokenEvent(content=token)
    except Exception as exc:  # Ollama down, timeout, ...
        yield ErrorEvent(stage="generation", message=f"{type(exc).__name__}: {exc}")
        return

    answer = "".join(parts).strip()
    yield DoneEvent(
        answer=answer, language=lang, refused=is_refusal(answer), llm_called=True,
        cited_chunk_ids=cited_chunk_ids(answer, selected),
        latency=Latency(retrieval_ms=retrieval_ms, rerank_ms=rerank_ms, ttft_ms=ttft_ms,
                        generation_ms=_ms(t), total_ms=_ms(t0)),
        input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
    )
