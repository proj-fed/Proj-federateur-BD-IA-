"""Consolidated RAG engine.

    async for event in query_rag("What does P0420 mean?"):
        ...

`query_rag` streams typed events (see app/schemas.py):

1. `status`   pipeline stage reached: guardrail, cache, retrieval, rerank, generation;
2. `sources`  the chunks selected for the prompt: text, file, page, scores;
3. `token`    answer tokens as the LLM produces them (or the refusal sentence);
4. `done`     the full answer, refusal flag, cited chunks, per-stage latency, tokens, cost;
   or `error` if retrieval or generation fails (the stream then ends).

Pipeline: input guardrail -> semantic cache (optional) -> language detection -> hybrid
retrieval (dense top-20 + BM25 top-20, concurrent, RRF k=60 -> top-30) -> cross-encoder rerank
-> relevance cutoff -> top_k -> grounded prompt -> `ChatOllama.astream`.
A blocked question, or a question with nothing relevant retrieved, gets the fixed refusal
without any LLM call. Every question is traced in Langfuse when it is configured.

Network I/O (Qdrant, Ollama, Redis) is awaited; CPU work (query encoding, cross-encoder) runs
in worker threads, so the event loop always stays free for other requests.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any, Optional

from app.core import tracing
from app.core.config import get_settings
from app.schemas import (
    DoneEvent,
    ErrorEvent,
    Latency,
    RagEvent,
    SourceChunk,
    SourcesEvent,
    StatusEvent,
    TokenEvent,
)
from app.services import cache as answer_cache
from app.services import guardrails, retrieval
from app.services.language import resolve_language
from app.services.prompt import REFUSAL, build_messages, cited_chunk_ids, is_refusal
from app.services.retrieval import Chunk, SearchTimings

log = logging.getLogger("app.engine")


@lru_cache(maxsize=1)
def get_llm() -> Any:
    from langchain_ollama import ChatOllama

    s = get_settings()
    return ChatOllama(
        model=s.llm_model,
        base_url=s.ollama_url,
        temperature=s.temperature,
        num_predict=s.num_predict,
        num_ctx=s.num_ctx,
        client_kwargs={"timeout": s.llm_timeout_s},
    )


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _to_source(rank: int, c: Chunk) -> SourceChunk:
    return SourceChunk(
        rank=rank,
        chunk_id=c.chunk_id,
        text=c.text,
        source=c.source,
        page=c.page,
        doc_type=c.doc_type,
        language=c.language,
        rerank_score=round(c.score, 4),
        dense_score=None if c.dense_score is None else round(c.dense_score, 4),
        hybrid_rank=c.hybrid_rank,
        doc_id=c.doc_id,
        doc_title=c.doc_title,
        doc_sha256=c.doc_sha256,
        ingested_at=c.ingested_at,
    )


def nothing_relevant(selected: list[Chunk], min_score: Optional[float]) -> bool:
    """True when the engine must refuse without calling the LLM."""
    if not selected:
        return True
    return min_score is not None and selected[0].score < min_score


def estimate_cost(input_tokens: Optional[int], output_tokens: Optional[int]) -> float:
    s = get_settings()
    return round(
        (input_tokens or 0) / 1000 * s.llm_price_input_per_1k
        + (output_tokens or 0) / 1000 * s.llm_price_output_per_1k,
        6,
    )


def _trace_chunks(chunks: list[Chunk], n: int = 30) -> list[dict]:
    return [
        {
            "chunk_id": c.chunk_id,
            "source": c.source,
            "page": c.page,
            "hybrid_rank": c.hybrid_rank,
            "rrf": c.fusion_score,
            "dense": c.dense_score,
            "bm25": c.sparse_score,
            "rerank": c.rerank_score,
        }
        for c in chunks[:n]
    ]


async def _refuse(text: str, lang: str, t0: float, **done: Any) -> AsyncGenerator[RagEvent, None]:
    yield TokenEvent(content=text)
    latency = Latency(
        retrieval_ms=done.pop("retrieval_ms", 0.0),
        rerank_ms=done.pop("rerank_ms", 0.0),
        ttft_ms=_ms(t0),
        generation_ms=0.0,
        total_ms=_ms(t0),
    )
    yield DoneEvent(
        answer=text, language=lang, refused=True, llm_called=False, latency=latency, cost_usd=0.0, **done
    )


async def query_rag(
    query: str,
    language: str = "auto",
    *,
    top_k: Optional[int] = None,
    category: Optional[str] = None,
    llm: Any = None,
    use_cache: bool = True,
    session_id: Optional[str] = None,
) -> AsyncGenerator[RagEvent, None]:
    """Answer `query` from the corpus, streaming typed events.

    `language` is "auto" (detected from the question), "en" or "fr"; `top_k` and `category`
    ("manual" / "obd_code") narrow the retrieval. `llm` is an injection point (any LangChain
    chat model); by default the Ollama model from the settings.
    """
    s = get_settings()
    t0 = time.perf_counter()
    lang = resolve_language(query, language)
    trace = tracing.start_trace(
        "rag_query",
        input={"question": query, "language": lang},
        metadata={
            "session_id": session_id,
            "top_k": top_k,
            "category": category,
            "collection": s.qdrant_collection,
        },
    )
    outcome: dict[str, Any] = {"status": "cancelled"}
    try:
        # 0. input guardrail ----------------------------------------------------------------
        if s.guardrails_enabled:
            yield StatusEvent(stage="guardrail")
            verdict = guardrails.check_input(query)
            trace.start_observation(
                name="input_guardrail",
                as_type="guardrail",
                input=query,
                output={"blocked": verdict.blocked, "reason": verdict.reason},
            ).end()
            if verdict.blocked:
                yield SourcesEvent(language=lang, sources=[])
                async for ev in _refuse(guardrails.BLOCKED_MESSAGE[lang], lang, t0, blocked=verdict.reason):
                    yield ev
                outcome = {"status": "blocked", "reason": verdict.reason}
                return

        # 1. semantic cache (default retrieval settings only) --------------------------------
        cache = answer_cache.get_cache() if use_cache and top_k is None and category is None else None
        if cache is not None:
            yield StatusEvent(stage="cache")
            try:
                hit = await cache.lookup(query, lang)
            except Exception as exc:
                log.warning("cache lookup failed: %s", type(exc).__name__)
                hit = None
            trace.start_observation(
                name="semantic_cache",
                input=query,
                output={"hit": hit is not None, "similarity": hit and hit["similarity"]},
            ).end()
            if hit is not None:
                sources = [SourceChunk(**src) for src in hit["sources"]]
                yield SourcesEvent(language=lang, sources=sources)
                answer = hit["done"]["answer"]
                for word in answer.split(" "):
                    yield TokenEvent(content=word + " ")
                done = DoneEvent(
                    **{
                        **hit["done"],
                        "cached": True,
                        "cache_similarity": hit["similarity"],
                        "cost_usd": 0.0,
                        "latency": Latency(
                            retrieval_ms=0.0,
                            rerank_ms=0.0,
                            ttft_ms=_ms(t0),
                            generation_ms=0.0,
                            total_ms=_ms(t0),
                        ),
                    }
                )
                yield done
                outcome = {"status": "cached", "similarity": hit["similarity"]}
                return

        # 2. retrieval: hybrid search, rerank, relevance cutoff -----------------------------
        timings = SearchTimings()
        try:
            yield StatusEvent(stage="retrieval")
            span = trace.start_observation(
                name="hybrid_search", as_type="retriever", input={"question": query, "language": lang}
            )
            candidates = await retrieval.hybrid_search(query, lang, s.fetch_k, category, timings)
            span.update(
                output=_trace_chunks(candidates),
                metadata={
                    "embed_ms": timings.embed_ms,
                    "dense_ms": timings.dense_ms,
                    "sparse_ms": timings.sparse_ms,
                    "fusion_ms": timings.fusion_ms,
                },
            ).end()
            retrieval_ms = timings.total_ms or _ms(t0)

            yield StatusEvent(stage="rerank")
            t = time.perf_counter()
            span = trace.start_observation(name="rerank", input={"candidates": len(candidates)})
            ranked = await asyncio.to_thread(retrieval.rerank, query, candidates)
            selected = retrieval.apply_cutoff(ranked, s.rerank_margin, top_k or s.top_k)
            rerank_ms = _ms(t)
            span.update(
                output={"ranked": _trace_chunks(ranked), "kept": [c.chunk_id for c in selected]},
                metadata={"model": s.reranker_model, "margin": s.rerank_margin},
            ).end()
        except Exception as exc:  # Qdrant down, model download failure, ...
            yield ErrorEvent(stage="retrieval", message=f"{type(exc).__name__}: {exc}")
            outcome = {"status": "error", "stage": "retrieval"}
            return

        yield SourcesEvent(language=lang, sources=[_to_source(i, c) for i, c in enumerate(selected, 1)])

        # 3. refusal without LLM when nothing relevant was retrieved -----------------------
        if nothing_relevant(selected, s.min_rerank_score):
            async for ev in _refuse(REFUSAL[lang], lang, t0, retrieval_ms=retrieval_ms, rerank_ms=rerank_ms):
                yield ev
            outcome = {"status": "refused_no_context"}
            return

        # 4. grounded generation, streamed ---------------------------------------------------
        yield StatusEvent(stage="generation")
        llm = llm or get_llm()
        messages = build_messages(query, selected, lang)
        gen = trace.start_observation(
            name="llm_generation",
            as_type="generation",
            model=s.llm_model,
            input=[{"role": r, "content": c} for r, c in messages],
            model_parameters={
                "temperature": s.temperature,
                "num_predict": s.num_predict,
                "num_ctx": s.num_ctx,
            },
        )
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
                    gen.update(completion_start_time=datetime.now(UTC))
                parts.append(token)
                yield TokenEvent(content=token)
        except Exception as exc:  # Ollama down, timeout, ...
            gen.update(level="ERROR", status_message=type(exc).__name__).end()
            yield ErrorEvent(stage="generation", message=f"{type(exc).__name__}: {exc}")
            outcome = {"status": "error", "stage": "generation"}
            return

        answer = "".join(parts).strip()
        in_tok, out_tok = usage.get("input_tokens"), usage.get("output_tokens")
        cost = estimate_cost(in_tok, out_tok)
        gen.update(
            output=answer,
            usage_details={"input": in_tok or 0, "output": out_tok or 0},
            cost_details={"total": cost},
        ).end()
        done = DoneEvent(
            answer=answer,
            language=lang,
            refused=is_refusal(answer),
            llm_called=True,
            cited_chunk_ids=cited_chunk_ids(answer, selected),
            latency=Latency(
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_ms,
                ttft_ms=ttft_ms,
                generation_ms=_ms(t),
                total_ms=_ms(t0),
                embed_ms=timings.embed_ms,
                dense_ms=timings.dense_ms,
                sparse_ms=timings.sparse_ms,
            ),
            input_tokens=in_tok,
            output_tokens=out_tok,
            model=s.llm_model,
            cost_usd=cost,
        )
        yield done
        outcome = {
            "status": "answered",
            "refused": done.refused,
            "best_rerank_score": selected[0].score,
            "ttft_ms": ttft_ms,
        }

        if cache is not None and answer_cache.cacheable(done):
            try:
                await cache.store(query, lang, [_to_source(i, c) for i, c in enumerate(selected, 1)], done)
            except Exception as exc:
                log.warning("cache store failed: %s", type(exc).__name__)
    finally:
        trace.update(output=outcome)
        for name in ("best_rerank_score", "ttft_ms"):
            if outcome.get(name) is not None:
                trace.score_trace(name=name, value=float(outcome[name]))
        if "refused" in outcome:
            trace.score_trace(name="refused", value=float(outcome["refused"]))
        trace.end()
