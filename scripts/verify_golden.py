# scripts/verify_golden.py : check data/benchmark_golden.json against the corpus
#
#   python scripts/verify_golden.py                       # contexts vs PDFs / JSON
#   python scripts/verify_golden.py --collection manuals_256   # + anchors present in Qdrant
#
# Every context must be a verbatim passage of its source: the text of PDF page N (pypdf
# extraction, whitespace collapsed, the same extraction as ingest.py) or an OBD-II row
# "CODE: description" of obd_codes.json. Every anchor must be a substring of a context.
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


@lru_cache(maxsize=None)
def pdf_pages(name: str) -> list[str]:
    return [norm(p.extract_text() or "") for p in PdfReader(str(RAW / "manuals" / name)).pages]


@lru_cache(maxsize=1)
def obd_rows() -> set[str]:
    data = json.loads((RAW / "obd_codes.json").read_text(encoding="utf-8"))
    return {norm(f"{c['code']}: {c['description']}") for c in data["codes"]}


def check_context(ctx: dict) -> str | None:
    """Return an error message, or None if the context is a verbatim corpus passage."""
    text = norm(ctx["text"])
    if ctx["source"] == "obd_codes.json":
        return None if text in obd_rows() else "not an obd_codes.json row"
    pages = pdf_pages(ctx["source"])
    page = ctx["page"]
    if not isinstance(page, int) or not 1 <= page <= len(pages):
        return f"invalid page {page}"
    if text in pages[page - 1]:
        return None
    found = [i for i, p in enumerate(pages, 1) if text in p]
    return f"not on page {page}" + (f" (found on {found})" if found else " (not found in the file)")


def anchors_in_collection(collection: str, questions: list[dict]) -> list[str]:
    from qdrant_client import QdrantClient
    import os
    client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    todo = {q["id"]: [norm(a) for a in q["anchors"]] for q in questions if q["anchors"]}
    found: set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(collection, limit=1000, offset=offset,
                                       with_payload=["text"], with_vectors=False)
        for p in points:
            t = norm(p.payload["text"])
            found |= {qid for qid, anchors in todo.items() if any(a in t for a in anchors)}
        if offset is None:
            return sorted(set(todo) - found)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(ROOT / "data" / "benchmark_golden.json"))
    ap.add_argument("--collection", default=None, help="also check anchors exist in this Qdrant collection")
    a = ap.parse_args()

    questions = json.loads(Path(a.file).read_text(encoding="utf-8"))["questions"]
    errors: list[str] = []

    ids = Counter(q["id"] for q in questions)
    errors += [f"duplicate id {i}" for i, n in ids.items() if n > 1]
    for q in questions:
        if q["expect_refusal"]:
            if q["contexts"] or q["anchors"]:
                errors.append(f"{q['id']}: out-of-scope question must have no context")
            continue
        if not q["contexts"] or not q["anchors"] or not q["reference_answer"]:
            errors.append(f"{q['id']}: needs contexts, anchors and a reference answer")
        for ctx in q["contexts"]:
            err = check_context(ctx)
            status = "OK " if err is None else "ERR"
            loc = f"p.{ctx['page']}" if ctx["page"] else "row"
            print(f"  [{status}] {q['id']} {ctx['source']} {loc}" + (f" -> {err}" if err else ""))
            if err:
                errors.append(f"{q['id']}: context {err}")
        joined = " ".join(norm(c["text"]) for c in q["contexts"])
        for anchor in q["anchors"]:
            if norm(anchor) not in joined:
                errors.append(f"{q['id']}: anchor not in contexts: {anchor!r}")

    cats = Counter(q["category"] for q in questions)
    langs = Counter(q["language"] for q in questions)
    print(f"\n{len(questions)} questions | categories {dict(cats)} | languages {dict(langs)}")
    if len(questions) != 15:
        errors.append(f"expected 15 questions, found {len(questions)}")
    if cats["out_of_scope"] < 2:
        errors.append("at least 2 out-of-scope questions are required")
    if not {"en", "fr"} <= set(langs):
        errors.append("both languages (en, fr) are required")

    if a.collection:
        missing = anchors_in_collection(a.collection, questions)
        print(f"Anchors present in '{a.collection}': "
              f"{'all' if not missing else 'MISSING for ' + ', '.join(missing)}")
        errors += [f"{qid}: no chunk of {a.collection} contains an anchor" for qid in missing]

    if errors:
        print("\nFAILED:\n  " + "\n  ".join(errors))
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
