# scripts/ask.py : ask the RAG engine a question, streaming the answer to the terminal
#
#   python scripts/ask.py "What does P0420 mean?"
#   python scripts/ask.py "Comment vérifier le niveau d'huile ?" --sources-only   # no LLM call
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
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


async def run(question: str, language: str, sources_only: bool, full: bool) -> int:
    from app.services import retrieval
    from app.services.rag_engine import query_rag

    print(f"{DIM}loading models...{RESET}", end="\r")
    await asyncio.to_thread(retrieval.warm_up)
    print(f"{BOLD}Question:{RESET} {question}")

    if sources_only:
        from app.services.language import resolve_language
        lang = resolve_language(question, language)
        selected, _ = await asyncio.to_thread(retrieval.retrieve, question, lang)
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
    a = ap.parse_args()
    sys.exit(asyncio.run(run(a.question, a.language, a.sources_only, a.full)))


if __name__ == "__main__":
    main()
