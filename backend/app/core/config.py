"""Application settings, read from environment variables (and `.env`).

Every value can be overridden with an environment variable of the same name in upper case,
e.g. `QDRANT_COLLECTION=manuals_512` or `RERANK_MARGIN=none` (disables the relevance cutoff).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_parse_none_str="none")

    # vector database (Qdrant server from docker-compose)
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "manuals_256"

    # encoders: must match the ones used by scripts/ingest.py for this collection
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    sparse_model: str = "Qdrant/bm25"

    # retrieval: hybrid (dense + BM25, RRF fusion in Qdrant) -> cross-encoder -> cutoff -> top_k
    dense_k: int = 20  # dense (cosine) search depth
    sparse_k: int = 20  # BM25 search depth
    rrf_k: int = 60  # RRF smoothing constant: 1 / (k + rank)
    fetch_k: int = 30  # fused candidates sent to the reranker
    top_k: int = 6  # chunks sent to the LLM at most
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    # Relevance cutoff, relative to the best chunk of the same question: raw cross-encoder
    # scores are not comparable across questions, so the threshold is a margin below the best.
    rerank_margin: Optional[float] = 4.0
    # Absolute floor on the best reranker score: below it, nothing is relevant and the engine
    # refuses without calling the LLM. None = only refuse when retrieval returns nothing.
    min_rerank_score: Optional[float] = None

    # generation (Ollama)
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "mistral:7b-instruct"
    temperature: float = 0.1
    num_predict: int = 512
    num_ctx: int = 4096
    llm_timeout_s: int = 120
    # USD per 1,000 tokens, for the cost estimate in the audit log. 0 for a local model;
    # set the price of a hosted equivalent to compare.
    llm_price_input_per_1k: float = 0.0
    llm_price_output_per_1k: float = 0.0

    # persistence (PostgreSQL 16 from docker-compose, async driver asyncpg)
    database_url: str = "postgresql+asyncpg://vda:vda_dev_password@127.0.0.1:5433/vda"

    # browser origins allowed by CORS (the Next.js frontend)
    cors_origins: list[str] = ["http://localhost:3000"]

    # POST /api/v1/ingest requires the header X-API-Key with this value when it is set
    ingest_api_key: Optional[str] = None

    # input guardrails (prompt injection / jailbreak), see app/services/guardrails.py
    guardrails_enabled: bool = True

    # semantic cache (Redis Stack). Off by default; same language + same identifiers required
    cache_enabled: bool = False
    redis_url: str = "redis://127.0.0.1:6380/0"
    cache_threshold: float = 0.95
    cache_ttl_s: int = 86400

    # Langfuse tracing: on when both keys are set
    langfuse_public_key: Optional[str] = None
    langfuse_secret_key: Optional[str] = None
    langfuse_host: str = "http://localhost:3001"
    environment: str = "development"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
