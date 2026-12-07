# scripts/benchmark.py : compare collections (chunking strategies) on the reference questions
#
# Scoring is at PASSAGE level: a retrieved chunk is correct only if it contains one of the
# question's anchor texts (exact passage of the corpus), not merely because it comes from the
# right file or page. Before scoring, every anchor is checked to exist in each collection, so a
# chunking strategy cannot "lose" a question just because the anchor was cut in two.
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient

from ingest import QDRANT_URL
from search import search


def norm(text: str) -> str:
    """Lowercase and collapse whitespace (PDF text breaks lines mid-sentence)."""
    return re.sub(r"\s+", " ", text or "").strip().lower()


def is_hit(payload: dict, q: dict) -> bool:
    text = norm(payload.get("text", ""))
    return any(norm(a) in text for a in q["anchors"])


def anchors_present(client, collection: str, questions: list[dict]) -> dict[str, bool]:
    """True per question if at least one anchor exists in some chunk of the collection."""
    found = {q["id"]: False for q in questions}
    offset = None
    while True:
        points, offset = client.scroll(collection, limit=1000, offset=offset,
                                       with_payload=["text"], with_vectors=False)
        for p in points:
            for q in questions:
                if not found[q["id"]] and is_hit(p.payload, q):
                    found[q["id"]] = True
        if offset is None:
            return found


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
    ap.add_argument("-k", type=int, default=6)
    ap.add_argument("--mode", choices=["dense", "sparse", "hybrid"], default="hybrid")
    ap.add_argument("--out", default=None, help="write markdown report here")
    ap.add_argument("--json", default=None, help="write raw results (JSON) here")
    a = ap.parse_args()

    questions = json.loads(Path(a.questions).read_text(encoding="utf-8"))
    for q in questions:
        if not q.get("anchors"):
            raise SystemExit(f"{q['id']}: no 'anchors' (exact passage text expected in a chunk)")

    client = QdrantClient(url=QDRANT_URL)
    for c in a.collections:
        missing = [qid for qid, ok in anchors_present(client, c, questions).items() if not ok]
        if missing:
            raise SystemExit(f"{c}: anchors not found in any chunk for {missing}")
    results = {c: evaluate(client, c, questions, a.k, a.mode) for c in a.collections}

    def hit(ranks, m):
        return sum(r is not None and r <= m for r in ranks) / len(ranks)

    def mrr(ranks):
        return float(np.mean([1 / r if r else 0 for r in ranks]))

    lines = [f"## Passage-level retrieval benchmark ({len(questions)} questions, mode={a.mode}, k={a.k})\n",
             f"| Collection | hit@1 | hit@3 | hit@{a.k} | MRR | avg latency (ms) |",
             "|---|---|---|---|---|---|"]
    for c, (ranks, lats) in results.items():
        lines.append(f"| {c} | {hit(ranks, 1):.2f} | {hit(ranks, 3):.2f} | {hit(ranks, a.k):.2f} "
                     f"| {mrr(ranks):.3f} | {np.mean(lats):.0f} |")

    lines += ["", "### Rank of the first chunk containing the anchor ('-' = not in top-k)\n",
              "| id | question | " + " | ".join(results) + " |",
              "|---|---|" + "---|" * len(results)]
    for i, q in enumerate(questions):
        cells = " | ".join(str(r[0][i]) if r[0][i] else "-" for r in results.values())
        lines.append(f"| {q['id']} | {q['question'][:60]} | {cells} |")

    report = "\n".join(lines)
    print("\n" + report)
    if a.out:
        Path(a.out).write_text(report + "\n", encoding="utf-8")
    if a.json:
        raw = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": a.mode, "k": a.k, "questions": a.questions,
            "collections": {
                c: {"hit_at_1": hit(r, 1), "hit_at_3": hit(r, 3), f"hit_at_{a.k}": hit(r, a.k),
                    "mrr": mrr(r), "latency_ms_mean": float(np.mean(l)),
                    "ranks": {q["id"]: rk for q, rk in zip(questions, r)}}
                for c, (r, l) in results.items()
            },
        }
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
