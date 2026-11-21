# scripts/search.py  (top-k retrieval demo)
from __future__ import annotations

import argparse
import re

from qdrant_client import QdrantClient, models

from ingest import QDRANT_URL, get_model, get_sparse   # reuses the same models as ingestion

FR_HINTS = {"le", "la", "les", "des", "du", "un", "une", "que", "quoi", "est", "sont", "comment",
            "pour", "dans", "sur", "mon", "ma", "avec", "quel", "quelle", "signifie", "témoin"}


def guess_lang(q: str) -> str:
    words = set(re.findall(r"\w+", q.lower()))
    return "fr" if re.search(r"[éèêàùçôîû]", q.lower()) or len(words & FR_HINTS) >= 2 else "en"


def build_filter(language: str | None, doc_type: str | None) -> models.Filter | None:
    must = []
    if language:
        must.append(models.FieldCondition(key="language", match=models.MatchValue(value=language)))
    if doc_type:
        must.append(models.FieldCondition(key="doc_type", match=models.MatchValue(value=doc_type)))
    return models.Filter(must=must) if must else None


def search(client, collection, query, k, mode, flt, qlang):
    dense = get_model().encode(query, normalize_embeddings=True).tolist()
    sp = list(get_sparse(qlang).query_embed(query))[0]
    sparse = models.SparseVector(indices=sp.indices.tolist(), values=sp.values.tolist())

    if mode == "dense":
        return client.query_points(collection, query=dense, using="dense",
                                   query_filter=flt, limit=k, with_payload=True).points
    if mode == "sparse":
        return client.query_points(collection, query=sparse, using="bm25",
                                   query_filter=flt, limit=k, with_payload=True).points
    return client.query_points(
        collection,
        prefetch=[
            models.Prefetch(query=dense, using="dense", filter=flt, limit=20),
            models.Prefetch(query=sparse, using="bm25", filter=flt, limit=20),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=k, with_payload=True,
    ).points


def main() -> None:
    ap = argparse.ArgumentParser(description="Top-k search in Qdrant")
    ap.add_argument("query")
    ap.add_argument("--collection", default="test_512")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--mode", choices=["dense", "sparse", "hybrid"], default="hybrid")
    ap.add_argument("--language", choices=["en", "fr"], default=None, help="filter on payload")
    ap.add_argument("--doc-type", choices=["manual", "obd_code"], default=None)
    args = ap.parse_args()

    qlang = args.language or guess_lang(args.query)
    client = QdrantClient(url=QDRANT_URL)
    flt = build_filter(args.language, args.doc_type)
    hits = search(client, args.collection, args.query, args.k, args.mode, flt, qlang)

    print(f'\nQuery: "{args.query}"  mode={args.mode}  bm25_lang={qlang}  '
          f'filter={args.language or "-"}/{args.doc_type or "-"}\n')
    for rank, h in enumerate(hits, 1):
        p = h.payload
        loc = f"p.{p['page']}" if p.get("page") else p["chunk_id"]
        text = p["text"][:220].replace("\n", " ")
        print(f"#{rank}  score={h.score:.4f}  [{p['doc_type']}/{p['language']}]  {p['source']} {loc}")
        print(f"    {text}\n")


if __name__ == "__main__":
    main()