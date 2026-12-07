# scripts/ingest.py  (part 1: loaders)
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv
from pypdf import PdfReader


# for chunking
from functools import lru_cache
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

# for embedding

import uuid
from qdrant_client import QdrantClient, models
from tqdm import tqdm



load_dotenv()  # before reading any setting, so .env values apply

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
SPARSE_MODEL = os.getenv("SPARSE_MODEL", "Qdrant/bm25")
LANG_NAME = {"en": "english", "fr": "french"}

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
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


INGESTED_AT = datetime.now(timezone.utc).isoformat(timespec="seconds")


_PLACEHOLDER_TITLES = {"", "untitled", "document", "microsoft word"}


def readable_title(stem: str) -> str:
    """'2017-F-150-Owners-Manual-English' -> "2017 F-150 Owner's Manual (English)"."""
    m = re.match(r"(\d{4})-(.+?)-Owners-Manual-(\w+)$", stem)
    if m:
        return f"{m.group(1)} {m.group(2)} Owner's Manual ({m.group(3)})"
    return stem.replace("-", " ")


def doc_meta(path: Path, title: str | None = None) -> dict:
    """Document-level provenance shown in the UI source drawer (title, SHA-256, ingestion date)."""
    # PDF metadata titles are often placeholders ("Untitled"): fall back to the file name
    if not title or title.strip().lower() in _PLACEHOLDER_TITLES:
        title = readable_title(path.stem)
    return {
        "doc_id": path.stem,
        "source": path.name,
        "doc_title": title.strip(),
        "doc_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "ingested_at": INGESTED_AT,
    }


def load_pdf(path: Path) -> Iterator[Record]:
    """One record per page. Empty pages are skipped."""
    reader = PdfReader(str(path))
    lang = detect_language(path)
    info = reader.metadata
    doc = doc_meta(path, info.title if info and info.title else None)
    for i, page in enumerate(reader.pages, start=1):
        text = normalize(page.extract_text() or "")
        if not text:
            continue
        yield {
            "text": text,
            "metadata": {
                **doc,
                "page": i,
                "doc_type": "manual",
                "category": "manual",
                "language": lang,
            },
        }


def load_codes(path: Path) -> Iterator[Record]:
    """One record per OBD-II code (1 code = 1 chunk)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):                      # tolerate {"codes": [...]}
        data = next(v for v in data.values() if isinstance(v, list))
    doc = doc_meta(path, "OBD-II diagnostic trouble codes")
    for item in data:
        code, desc = item["code"].strip(), item["description"].strip()
        yield {
            "text": f"{code}: {desc}",
            "metadata": {
                **doc,
                "page": None,
                "doc_type": "obd_code",
                "category": "obd_code",
                "language": "en",
                "chunk_id": code,
            },
        }


def load_corpus(data_dir: Path = DATA_DIR) -> Iterator[Record]:
    for pdf in sorted((data_dir / "manuals").glob("*.pdf")):
        yield from load_pdf(pdf)
    yield from load_codes(data_dir / "obd_codes.json")




@lru_cache(maxsize=1)
def get_tokenizer():
    return AutoTokenizer.from_pretrained(EMBEDDING_MODEL)  # tokenizer only, small download


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


def count_tokens(text: str) -> int:
    return len(get_tokenizer().encode(text, add_special_tokens=False))


def _with_chunk_id(meta: dict, n: int, text: str) -> Record:
    return {"text": text,
            "metadata": {**meta, "chunk_id": f"{meta['doc_id']}_p{meta['page']}_c{n}"}}


def chunk_recursive(records, size: int, overlap: int) -> Iterator[Record]:
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        get_tokenizer(), chunk_size=size, chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    for r in records:
        m = r["metadata"]
        if m["doc_type"] != "manual" or m.get("chunk_kind"):  # OBD codes, table rows: as is
            yield r
            continue
        for n, piece in enumerate(splitter.split_text(r["text"])):
            yield _with_chunk_id(m, n, piece)


_SENT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def chunk_semantic(records, max_tokens: int = 512, percentile: float = 20.0) -> Iterator[Record]:
    """Break where cosine similarity between consecutive sentences is in the lowest
    `percentile` of the page (the slide's threshold tau), or when max_tokens is hit."""
    model = get_model()
    for r in records:
        m = r["metadata"]
        if m["doc_type"] != "manual" or m.get("chunk_kind"):
            yield r
            continue
        sents = [s.strip() for s in _SENT.split(r["text"]) if s.strip()]
        if len(sents) < 3:
            yield _with_chunk_id(m, 0, r["text"])
            continue
        emb = model.encode(sents, normalize_embeddings=True, batch_size=32)
        sims = np.sum(emb[:-1] * emb[1:], axis=1)            # cosine (vectors are L2-normalized)
        tau = np.percentile(sims, percentile)
        group, tokens, n = [sents[0]], count_tokens(sents[0]), 0
        for s, sim in zip(sents[1:], sims):
            t = count_tokens(s)
            if sim < tau or tokens + t > max_tokens:
                yield _with_chunk_id(m, n, " ".join(group))
                group, tokens, n = [], 0, n + 1
            group.append(s)
            tokens += t
        yield _with_chunk_id(m, n, " ".join(group))


# Table-aware pass. The maintenance schedule is a table that pypdf flattens into one long
# run of text, so the row "Replace engine air filter | Every 30000 miles" ends up inside a
# 900-character chunk that mixes a dozen items, and the cross-encoder scores it low. On pages
# that look like a schedule (2+ interval cells) we also emit one small chunk per row: the
# interval line with its neighbours, prefixed by the page's section heading.
_INTERVAL = re.compile(r"\b(every|at|tous les|\u00e0)\s*\d[\d ,]*\s*(miles|mi|km)\b", re.I)
_PAGE_FOOTER = re.compile(r"^\d+$|F-150 \(TFC\)")


def _anchor(lines: list[str], i: int) -> bool:
    """True when an interval cell starts on line i (cells can wrap: "Every" / "96 000 km")."""
    m = _INTERVAL.search(" ".join(lines[i:i + 2]))
    return bool(m) and m.start() < len(lines[i])


def table_rows(text: str, before: int = 1, after: int = 3) -> list[str]:
    lines = [ln.strip().replace("T ous les", "Tous les") for ln in text.splitlines() if ln.strip()]
    if len(_INTERVAL.findall(" ".join(lines))) < 2:
        return []
    body = [ln for ln in lines if not _PAGE_FOOTER.search(ln)]
    heading = body[-1] if body else ""
    rows: list[str] = []
    for i in range(len(body) - 1):
        if _anchor(body, i):
            row = " ".join(body[max(0, i - before): i + after + 1])
            if row not in rows:
                rows.append(row)
    return [f"{heading}: {row}" for row in rows]


def add_table_rows(records) -> Iterator[Record]:
    """Pass every page through; after a schedule page, add one record per table row."""
    for r in records:
        yield r
        m = r["metadata"]
        if m["doc_type"] != "manual":
            continue
        for n, row in enumerate(table_rows(r["text"])):
            yield {"text": row, "metadata": {**m, "chunk_id": f"{m['doc_id']}_p{m['page']}_t{n}",
                                             "chunk_kind": "table_row"}}


def limit_pages(records, max_page: int | None):
    for r in records:
        p = r["metadata"]["page"]
        if max_page is None or p is None or p <= max_page:
            yield r


def build_chunks(args) -> Iterator[Record]:
    recs = limit_pages(load_corpus(), args.limit_pages)
    if args.table_aware:
        recs = add_table_rows(recs)
    if args.strategy == "recursive":
        return chunk_recursive(recs, args.chunk_size, args.overlap)
    return chunk_semantic(recs, max_tokens=args.chunk_size)





@lru_cache(maxsize=None)
def get_sparse(lang: str):
    from fastembed import SparseTextEmbedding
    return SparseTextEmbedding(SPARSE_MODEL, language=LANG_NAME[lang])


def ensure_collection(client: QdrantClient, name: str, recreate: bool) -> None:
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if client.collection_exists(name):
        return
    client.create_collection(
        collection_name=name,
        vectors_config={"dense": models.VectorParams(
            size=get_model().get_sentence_embedding_dimension(), distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    for field in ("language", "doc_type", "category", "source", "chunk_id", "doc_id"):
        client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(name, "page", models.PayloadSchemaType.INTEGER)


def embed_batch(batch: list[Record]) -> list[models.PointStruct]:
    texts = [c["text"] for c in batch]
    dense = get_model().encode(texts, normalize_embeddings=True, batch_size=16,
                               show_progress_bar=False)
    sparse = [None] * len(batch)
    for lang in {c["metadata"]["language"] for c in batch}:
        idx = [i for i, c in enumerate(batch) if c["metadata"]["language"] == lang]
        for i, emb in zip(idx, get_sparse(lang).embed([texts[i] for i in idx])):
            sparse[i] = emb
    points = []
    for c, d, s in zip(batch, dense, sparse):
        m = c["metadata"]
        points.append(models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{m['source']}|{m['chunk_id']}")),
            vector={
                "dense": d.tolist(),
                "bm25": models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist()),
            },
            payload={**m, "text": c["text"]},
        ))
    return points


def ingest(args) -> None:
    client = QdrantClient(url=QDRANT_URL)
    ensure_collection(client, args.collection, args.recreate)
    get_model().max_seq_length = 512
    batch: list[Record] = []
    n_chunks = 0
    for c in tqdm(build_chunks(args), desc="chunks"):
        batch.append(c)
        n_chunks += 1
        if len(batch) >= args.batch_size:
            client.upsert(args.collection, embed_batch(batch), wait=True)
            batch = []
    if batch:
        client.upsert(args.collection, embed_batch(batch), wait=True)
    n = client.count(args.collection, exact=True).count
    print(f"\nCollection '{args.collection}': {n} points for {n_chunks} chunks")
    # Point ids are uuid5(source|chunk_id): re-running the same configuration overwrites the
    # same points (idempotent). A different count means points left over from another chunking
    # configuration (or duplicates): fail loudly instead of searching a polluted collection.
    if n != n_chunks:
        raise SystemExit(f"ERROR: {n} points != {n_chunks} chunks. "
                         f"Re-run with --recreate to rebuild '{args.collection}' from scratch.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest corpus into Qdrant")
    ap.add_argument("--inspect", action="store_true", help="chunk only, print stats")
    ap.add_argument("--strategy", choices=["recursive", "semantic"], default="recursive")
    ap.add_argument("--chunk-size", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--limit-pages", type=int, default=None, help="only pages <= N (fast tests)")
    ap.add_argument("--collection", default="manuals_512")
    ap.add_argument("--recreate", action="store_true", help="drop and recreate the collection")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--no-table-aware", dest="table_aware", action="store_false",
                    help="skip the extra per-row chunks on maintenance-schedule pages")
    args = ap.parse_args()

    if args.inspect:
        from collections import defaultdict
        sizes, sample, ids = defaultdict(list), {}, set()
        for c in build_chunks(args):
            m = c["metadata"]
            key = (m["source"], m["doc_type"])
            sizes[key].append(count_tokens(c["text"]))
            sample.setdefault(key, c)
            assert m["chunk_id"] not in ids, f"duplicate chunk_id {m['chunk_id']}"
            ids.add(m["chunk_id"])
        for key, s in sizes.items():
            print(f"{len(s):>6} chunks  avg={np.mean(s):.0f}  max={max(s)} tokens  {key}")
            print("       sample:", sample[key]["text"][:150].replace("\n", " "), "\n")
        return

    ingest(args)


if __name__ == "__main__":
    main()