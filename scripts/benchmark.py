# scripts/benchmark.py : compare collections on the gold set
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient

from ingest import QDRANT_URL
from search import search


def is_hit(payload: dict, q: dict) -> bool:
    if q["type"] == "obd":
        return payload.get("doc_type") == "obd_code" and payload.get("chunk_id") == q["code"]
    return payload.get("source") == q["source"] and payload.get("page") in q["pages"]


def evaluate(client, collection, questions, k, mode):
    search(client, collection, "warm up", 1, mode, None, "en")   # exclude model load from latency
    ranks, lats = [], []
    for q in questions:
        t = time.perf_counter()
        hits = search(client, collection, q["question"], k, mode, None, q["language"])
        lats.append((time.perf_counter() - t) * 1000)
        ranks.append(next((i for i, h in enumerate(hits, 1) if is_hit(h.payload, q)), None))
    return ranks, lats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("collections", nargs="+")
    ap.add_argument("--questions", default="data/eval/questions.json")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--mode", choices=["dense", "sparse", "hybrid"], default="hybrid")
    ap.add_argument("--out", default=None, help="write markdown report here")
    a = ap.parse_args()

    questions = json.loads(Path(a.questions).read_text(encoding="utf-8"))
    for q in questions:
        if q["type"] == "manual" and not q["pages"]:
            raise SystemExit(f"{q['id']}: fill in 'pages' first (use scripts/find_page.py)")

    client = QdrantClient(url=QDRANT_URL)
    results = {c: evaluate(client, c, questions, a.k, a.mode) for c in a.collections}

    lines = [f"## Retrieval benchmark ({len(questions)} questions, mode={a.mode}, k={a.k})\n",
             "| Collection | hit@1 | hit@3 | hit@5 | MRR | avg latency (ms) |",
             "|---|---|---|---|---|---|"]
    for c, (ranks, lats) in results.items():
        n = len(ranks)
        h = lambda m: sum(r is not None and r <= m for r in ranks) / n
        mrr = np.mean([1 / r if r else 0 for r in ranks])
        lines.append(f"| {c} | {h(1):.2f} | {h(3):.2f} | {h(5):.2f} | {mrr:.3f} | {np.mean(lats):.0f} |")

    lines += ["", "### Rank of the correct result per question ('-' = not in top-k)\n",
              "| id | question | " + " | ".join(results) + " |",
              "|---|---|" + "---|" * len(results)]
    for i, q in enumerate(questions):
        cells = " | ".join(str(r[0][i]) if r[0][i] else "-" for r in results.values())
        lines.append(f"| {q['id']} | {q['question'][:60]} | {cells} |")

    report = "\n".join(lines)
    print("\n" + report)
    if a.out:
        Path(a.out).write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()