# scripts/ingest.py  (part 1: loaders)
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()
DATA_DIR = Path(os.getenv("DATA_DIR", "data/raw"))

Record = dict  # {"text": str, "metadata": {...}}


def normalize(text: str) -> str:
    """Fix PDF line-wrap hyphenation and collapse whitespace."""
    text = re.sub(r"-\n(?=\w)", "", text)          # "mainte-\nnance" -> "maintenance"
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def detect_language(path: Path) -> str:
    name = path.name.lower()
    return "fr" if "french" in name or "francais" in name else "en"


def load_pdf(path: Path) -> Iterator[Record]:
    """One record per page. Empty pages are skipped."""
    reader = PdfReader(str(path))
    lang = detect_language(path)
    for i, page in enumerate(reader.pages, start=1):
        text = normalize(page.extract_text() or "")
        if not text:
            continue
        yield {
            "text": text,
            "metadata": {
                "doc_id": path.stem,
                "source": path.name,
                "page": i,
                "doc_type": "manual",
                "language": lang,
            },
        }


def load_codes(path: Path) -> Iterator[Record]:
    """One record per OBD-II code (1 code = 1 chunk)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):                      # tolerate {"codes": [...]}
        data = next(v for v in data.values() if isinstance(v, list))
    for item in data:
        code, desc = item["code"].strip(), item["description"].strip()
        yield {
            "text": f"{code}: {desc}",
            "metadata": {
                "doc_id": path.stem,
                "source": path.name,
                "page": None,
                "doc_type": "obd_code",
                "language": "en",
                "chunk_id": code,
            },
        }


def load_corpus(data_dir: Path = DATA_DIR) -> Iterator[Record]:
    for pdf in sorted((data_dir / "manuals").glob("*.pdf")):
        yield from load_pdf(pdf)
    yield from load_codes(data_dir / "obd_codes.json")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest corpus into Qdrant")
    ap.add_argument("--inspect", action="store_true", help="load only, print stats")
    args = ap.parse_args()

    if args.inspect:
        from collections import Counter
        stats, sample = Counter(), {}
        for r in load_corpus():
            m = r["metadata"]
            key = (m["source"], m["doc_type"], m["language"])
            stats[key] += 1
            sample.setdefault(key, r)
        for key, n in stats.items():
            print(f"{n:>5} records  {key}")
            print("      sample:", sample[key]["text"][:120].replace("\n", " "), "\n")


if __name__ == "__main__":
    main()