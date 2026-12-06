# scripts/find_page.py : find the PDF page index of a keyword (same indexing as ingest.py)
import argparse
import json
from pathlib import Path

from pypdf import PdfReader


def page_texts(pdf: Path) -> list[str]:
    cache = Path("data/processed") / f"{pdf.stem}.pages.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    texts = [(p.extract_text() or "") for p in PdfReader(str(pdf)).pages]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    return texts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", choices=["en", "fr"])
    ap.add_argument("keyword")
    ap.add_argument("--max", type=int, default=15)
    a = ap.parse_args()
    name = "English" if a.lang == "en" else "French"
    pdf = Path(f"data/raw/manuals/2017-F-150-Owners-Manual-{name}.pdf")
    kw = a.keyword.lower()
    shown = 0
    for i, t in enumerate(page_texts(pdf), start=1):
        pos = t.lower().find(kw)
        if pos >= 0:
            snippet = t[max(0, pos - 60): pos + 140].replace("\n", " ")
            print(f"page {i}: ...{snippet}...")
            shown += 1
            if shown >= a.max:
                break