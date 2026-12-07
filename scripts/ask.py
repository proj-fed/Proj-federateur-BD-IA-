# scripts/ask.py : ask the RAG engine a question, streaming the answer to the terminal
#
#   python scripts/ask.py "What does P0420 mean?"
#   python scripts/ask.py "Comment vérifier le niveau d'huile ?" --sources-only   # no LLM call
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console
except Exception:
    pass

from app.schemas import DoneEvent, ErrorEvent, SourcesEvent, TokenEvent  # noqa: E402

DIM, BOLD, RESET = "\033[2m", "\033[1m", "\033[0m"


def print_sources(ev: SourcesEvent, full: bool) -> None:
    print(f"\n{BOLD}Sources ({len(ev.sources)} chunks after rerank + cutoff, "
          f"question language: {ev.language}){RESET}")
    for s in ev.sources:
        where = f"p.{s.page}" if s.page else s.chunk_id
        text = s.text if full else s.text[:110].replace("\n", " ") + "..."
        print(f"  #{s.rank}  rerank={s.rerank_score:+.2f}  {s.source} {where}")
        print(f"      {DIM}{text}{RESET}")


async def run(question: str, language: str, sources_only: bool, full: bool,
              compare: bool = False) -> int:
    from app.services import retrieval
    from app.services.rag_engine import query_rag

    print(f"{DIM}loading models...{RESET}", end="\r")
    await asyncio.to_thread(retrieval.warm_up)
    print(f"{BOLD}Question:{RESET} {question}")

    if compare:
        from app.core.config import get_settings
        from app.services.language import resolve_language
        st = get_settings()
        lang = resolve_language(question, language)
        hybrid = await retrieval.hybrid_search(question, lang, st.fetch_k)
        order = [c.chunk_id for c in hybrid]
        print(f"\n{BOLD}BEFORE rerank: hybrid search (dense top-20 + BM25 top-20, RRF k=60), top 8 of "
              f"{len(hybrid)}{RESET}")
        for i, c in enumerate(hybrid[:8], 1):
            where = f"p.{c.page}" if c.page else c.chunk_id
            cos = "  -  " if c.dense_score is None else f"{c.dense_score:.2f}"
            print(f"  #{i}  rrf={c.fusion_score:.4f} cos={cos}  {c.source} {where}  "
                  f"{DIM}{c.text[:70].replace(chr(10), ' ')}{RESET}")
        ranked = await asyncio.to_thread(retrieval.rerank, question, list(hybrid))
        kept = retrieval.apply_cutoff(ranked, st.rerank_margin, st.top_k)
        print(f"\n{BOLD}AFTER rerank: cross-encoder, cutoff {st.rerank_margin} below best, "
              f"top {st.top_k} -> {len(kept)} kept{RESET}")
        for i, c in enumerate(ranked[:8], 1):
            where = f"p.{c.page}" if c.page else c.chunk_id
            mark = "KEPT" if c in kept else "cut "
            print(f"  #{i}  {mark} rerank={c.rerank_score:+.2f} (was #{order.index(c.chunk_id) + 1})"
                  f"  {c.source} {where}  {DIM}{c.text[:60].replace(chr(10), ' ')}{RESET}")
        return 0

    if sources_only:
        from app.services.language import resolve_language
        lang = resolve_language(question, language)
        selected, _ = await retrieval.retrieve(question, lang)
        from app.services.rag_engine import _to_source
        print_sources(SourcesEvent(language=lang, sources=[_to_source(i, c) for i, c in
                                                            enumerate(selected, 1)]), full)
        return 0

    async for ev in query_rag(question, language):
        if isinstance(ev, SourcesEvent):
            print_sources(ev, full)
            print(f"\n{BOLD}Answer:{RESET} ", end="", flush=True)
        elif isinstance(ev, TokenEvent):
            print(ev.content, end="", flush=True)
        elif isinstance(ev, DoneEvent):
            lat = ev.latency
            print(f"\n\n{DIM}refused={ev.refused}  llm_called={ev.llm_called}  "
                  f"cited={ev.cited_chunk_ids}")
            print(f"retrieval {lat.retrieval_ms:.0f} ms | rerank {lat.rerank_ms:.0f} ms | "
                  f"TTFT {lat.ttft_ms or 0:.0f} ms | generation {lat.generation_ms:.0f} ms | "
                  f"total {lat.total_ms:.0f} ms | tokens in/out "
                  f"{ev.input_tokens}/{ev.output_tokens}{RESET}")
        elif isinstance(ev, ErrorEvent):
            print(f"\nERROR ({ev.stage}): {ev.message}")
            return 1
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the vehicle assistant (streams the answer)")
    ap.add_argument("question")
    ap.add_argument("--language", choices=["auto", "en", "fr"], default="auto")
    ap.add_argument("--sources-only", action="store_true", help="retrieval only, no LLM call")
    ap.add_argument("--full", action="store_true", help="print the full text of each chunk")
    ap.add_argument("--compare", action="store_true",
                    help="show the chunks before and after reranking (no LLM call)")
    a = ap.parse_args()
    sys.exit(asyncio.run(run(a.question, a.language, a.sources_only, a.full, a.compare)))


if __name__ == "__main__":
    main()
