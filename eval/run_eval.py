# eval/run_eval.py : end-to-end evaluation on data/benchmark_golden.json
#
#   python eval/run_eval.py                 # retrieval + generation + Ragas (long: 1-2 h on CPU)
#   python eval/run_eval.py --no-ragas      # retrieval + generation only
#   python eval/run_eval.py --ragas-from eval/results/run_X.json   # (re)score a saved run only
#
# For each golden question the real engine (`query_rag`) is run. Measured:
# - passage hit@k / MRR: rank of the first chunk sent to the LLM that contains an anchor of the
#   question (passage level, not file level), and the same rank in the hybrid list BEFORE rerank;
# - refusal correctness on out-of-scope questions;
# - latency per stage (retrieval, rerank, TTFT, total);
# - Ragas (judge qwen2.5:14b, different from the generator): faithfulness, answer_relevancy,
#   context_precision, context_recall, on the exact chunks each answer was generated from.
# Raw results are saved to eval/results/ BEFORE Ragas starts, then updated with the scores.
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from app.core.config import get_settings  # noqa: E402
from app.schemas import DoneEvent, ErrorEvent, SourcesEvent  # noqa: E402
from app.services import retrieval  # noqa: E402
from app.services.language import resolve_language  # noqa: E402
from app.services.rag_engine import query_rag  # noqa: E402

JUDGE_MODEL = "qwen2.5:14b"


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t or "").strip().lower()


def passage_rank(texts: list[str], anchors: list[str]) -> int | None:
    needles = [norm(a) for a in anchors]
    for i, t in enumerate(texts, 1):
        if any(n in norm(t) for n in needles):
            return i
    return None


def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def mean(values) -> float | None:
    vals = [x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return round(statistics.fmean(vals), 4) if vals else None


async def run_question(q: dict) -> dict:
    lang = resolve_language(q["question"], q["language"])
    # ranking before rerank (hybrid RRF order), to compare the hybrid order with the reranked one
    hybrid = await retrieval.hybrid_search(q["question"], lang)
    row = {"id": q["id"], "question": q["question"], "language": q["language"],
           "category": q["category"], "expect_refusal": q["expect_refusal"],
           "reference_answer": q["reference_answer"],
           "reference_contexts": [c["text"] for c in q["contexts"]],
           "hybrid_rank": passage_rank([c.text for c in hybrid], q["anchors"]) if q["anchors"] else None,
           "rank": None, "answer": "", "refused": None, "llm_called": None, "error": None,
           "retrieved_contexts": [], "sources": [], "latency": None}
    async for ev in query_rag(q["question"], q["language"]):
        if isinstance(ev, SourcesEvent):
            row["retrieved_contexts"] = [s.text for s in ev.sources]
            row["sources"] = [{"source": s.source, "page": s.page, "chunk_id": s.chunk_id,
                               "rerank_score": s.rerank_score} for s in ev.sources]
        elif isinstance(ev, DoneEvent):
            row.update(answer=ev.answer, refused=ev.refused, llm_called=ev.llm_called,
                       latency=ev.latency.model_dump(), cited_chunk_ids=ev.cited_chunk_ids)
        elif isinstance(ev, ErrorEvent):
            row["error"] = f"{ev.stage}: {ev.message}"
    if q["anchors"]:
        row["rank"] = passage_rank(row["retrieved_contexts"], q["anchors"])
    return row


def aggregate(rows: list[dict], k: int) -> dict:
    scored = [r for r in rows if not r["expect_refusal"]]
    oos = [r for r in rows if r["expect_refusal"]]
    lat = [r["latency"] for r in rows if r["latency"]]
    llm_lat = [r["latency"] for r in rows if r["latency"] and r["llm_called"]]
    agg = {
        "n_questions": len(rows), "n_in_scope": len(scored), "n_out_of_scope": len(oos),
        f"passage_hit_at_{k}": mean([1.0 if r["rank"] else 0.0 for r in scored]),
        "passage_hit_at_1": mean([1.0 if r["rank"] == 1 else 0.0 for r in scored]),
        "passage_mrr": mean([1 / r["rank"] if r["rank"] else 0.0 for r in scored]),
        f"hybrid_only_hit_at_{k}": mean([1.0 if r["hybrid_rank"] and r["hybrid_rank"] <= k else 0.0
                                         for r in scored]),
        "hybrid_only_mrr": mean([1 / r["hybrid_rank"] if r["hybrid_rank"] else 0.0 for r in scored]),
        "code_exact_first": mean([1.0 if r["rank"] == 1 else 0.0 for r in scored
                                  if r["category"] == "diagnostic_code"]),
        "refusal_correct_rate": mean([1.0 if r["refused"] else 0.0 for r in oos]),
        "false_refusal_rate": mean([1.0 if r["refused"] else 0.0 for r in scored]),
        "chunks_sent_mean": mean([len(r["retrieved_contexts"]) for r in rows]),
        "errors": sum(1 for r in rows if r["error"]),
        "latency_ms": {
            "retrieval_mean": mean([l["retrieval_ms"] for l in lat]),
            "rerank_mean": mean([l["rerank_ms"] for l in lat]),
            "ttft_p50": pct([l["ttft_ms"] for l in llm_lat if l["ttft_ms"]], 0.5),
            "ttft_p95": pct([l["ttft_ms"] for l in llm_lat if l["ttft_ms"]], 0.95),
            "total_p50": pct([l["total_ms"] for l in llm_lat], 0.5),
            "total_p95": pct([l["total_ms"] for l in llm_lat], 0.95),
        },
    }
    for m in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
        vals = [r.get(m) for r in scored]
        if any(v is not None for v in vals):
            agg[m] = mean(vals)
            agg[f"{m}_n"] = sum(1 for v in vals if v is not None and not math.isnan(v))
    return agg


def run_ragas(rows: list[dict]) -> None:
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_ollama import ChatOllama
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall,
                               ResponseRelevancy)
    from ragas.run_config import RunConfig

    s = get_settings()
    scored = [r for r in rows if not r["expect_refusal"] and not r["error"] and r["retrieved_contexts"]]
    judge = ChatOllama(model=JUDGE_MODEL, base_url=s.ollama_url, temperature=0, num_ctx=8192)
    emb = HuggingFaceEmbeddings(model_name=s.embedding_model)
    ds = EvaluationDataset.from_list([{
        "user_input": r["question"], "response": r["answer"],
        "retrieved_contexts": r["retrieved_contexts"], "reference": r["reference_answer"],
    } for r in scored])
    result = evaluate(
        dataset=ds,
        metrics=[Faithfulness(), ResponseRelevancy(strictness=1),
                 LLMContextPrecisionWithReference(), LLMContextRecall()],
        llm=LangchainLLMWrapper(judge), embeddings=LangchainEmbeddingsWrapper(emb),
        run_config=RunConfig(timeout=900, max_workers=1, max_retries=2),
        raise_exceptions=False, show_progress=True,
    )
    df = result.to_pandas()
    names = {"faithfulness": "faithfulness", "answer_relevancy": "answer_relevancy",
             "llm_context_precision_with_reference": "context_precision",
             "context_recall": "context_recall"}
    for r, (_, rec) in zip(scored, df.iterrows()):
        for col, key in names.items():
            v = rec.get(col)
            r[key] = None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def save(path: Path, meta: dict, rows: list[dict], k: int) -> dict:
    agg = aggregate(rows, k)
    path.write_text(json.dumps({**meta, "aggregate": agg, "rows": rows}, indent=2,
                               ensure_ascii=False) + "\n", encoding="utf-8")
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=str(ROOT / "data" / "benchmark_golden.json"))
    ap.add_argument("--no-ragas", action="store_true")
    ap.add_argument("--only", nargs="*", help="question ids to run")
    ap.add_argument("--ragas-from", default=None,
                    help="score the answers of a saved run (no retrieval / generation), in place")
    a = ap.parse_args()

    s = get_settings()
    if a.ragas_from:
        path = Path(a.ragas_from)
        saved = json.loads(path.read_text(encoding="utf-8"))
        rows = saved.pop("rows")
        saved.pop("aggregate", None)
        saved["judge"] = JUDGE_MODEL
        print(f"Ragas: scoring {path.name} (judge {JUDGE_MODEL})...", flush=True)
        run_ragas(rows)
        agg = save(path, saved, rows, saved.get("top_k", s.top_k))
        print(json.dumps(agg, indent=2), flush=True)
        print(f"saved {path}", flush=True)
        return
    questions = json.loads(Path(a.golden).read_text(encoding="utf-8"))["questions"]
    if a.only:
        questions = [q for q in questions if q["id"] in a.only]
    out_dir = ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"run_{stamp}.json"
    meta = {"timestamp": stamp, "collection": s.qdrant_collection, "llm": s.llm_model,
            "judge": None if a.no_ragas else JUDGE_MODEL, "embedding": s.embedding_model,
            "reranker": s.reranker_model, "fetch_k": s.fetch_k, "top_k": s.top_k,
            "rerank_margin": s.rerank_margin,
            "hardware": "Windows 11, CPU + RTX 2050 4 GB (LLM mostly on CPU), Ollama"}

    retrieval.warm_up()

    async def run_all() -> list[dict]:
        # one event loop for the whole run: the cached Ollama client is bound to it
        out = []
        for q in questions:
            t = time.perf_counter()
            row = await run_question(q)
            out.append(row)
            print(f"{q['id']} rank={row['rank']} hybrid_rank={row['hybrid_rank']} "
                  f"refused={row['refused']} {time.perf_counter() - t:.0f}s  "
                  f"{row['answer'][:90]!r}", flush=True)
        return out

    rows = asyncio.run(run_all())
    agg = save(path, meta, rows, s.top_k)
    print(json.dumps(agg, indent=2), flush=True)
    print(f"saved {path}", flush=True)

    if not a.no_ragas:
        print("Ragas: starting (judge %s)..." % JUDGE_MODEL, flush=True)
        try:
            run_ragas(rows)
        except Exception as exc:
            print(f"Ragas failed: {exc!r}", flush=True)
        agg = save(path, meta, rows, s.top_k)
        print(json.dumps(agg, indent=2), flush=True)
        print(f"saved {path}", flush=True)


if __name__ == "__main__":
    main()
