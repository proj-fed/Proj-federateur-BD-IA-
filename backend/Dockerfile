# Backend image (FastAPI + RAG engine). Build from the repository root:
#   docker build -f backend/Dockerfile -t vda-backend .
#
# Stage 1 compiles the dependencies into /install, stage 2 downloads the three models,
# stage 3 is the slim runtime: no compiler, no pip cache, non-root user 10001.

# ---------------------------------------------------------------- 1. builder
FROM python:3.11-slim AS builder
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY backend/requirements.txt .
# One resolution with the CPU wheel index added: torch "x.y.z+cpu" ranks above the PyPI
# "x.y.z" (CUDA, +2 GB with triton/nvidia-*), so the CPU build is chosen. Two separate pip
# calls would not work: the second one does not see /install and pulls the CUDA torch.
RUN pip install --no-cache-dir --prefix=/install \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      torch -r requirements.txt

# ---------------------------------------------------------------- 2. models
# Baked into the image: a new pod (HPA scale-up) is ready without downloading 1 GB.
FROM python:3.11-slim AS models
COPY --from=builder /install /usr/local
ENV HF_HOME=/models/hf FASTEMBED_CACHE_PATH=/models/fastembed
ARG EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
ARG RERANKER_MODEL=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
ARG SPARSE_MODEL=Qdrant/bm25
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
from fastembed import SparseTextEmbedding; \
SentenceTransformer('${EMBEDDING_MODEL}'); CrossEncoder('${RERANKER_MODEL}'); \
SparseTextEmbedding('${SPARSE_MODEL}', language='english'); SparseTextEmbedding('${SPARSE_MODEL}', language='french')"

# ---------------------------------------------------------------- 3. runtime
FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/hf \
    FASTEMBED_CACHE_PATH=/models/fastembed \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    WEB_CONCURRENCY=2
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
COPY --from=builder /install /usr/local
COPY --from=models --chown=10001:10001 /models /models
# Same layout as the repository: the API serves data/raw/*.pdf and can run scripts/ingest.py
WORKDIR /app
COPY --chown=10001:10001 backend/app backend/app
COPY --chown=10001:10001 scripts/ingest.py scripts/ingest.py
COPY --chown=10001:10001 data/raw data/raw
WORKDIR /app/backend
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=5 \
  CMD curl -fsS http://127.0.0.1:8000/health/live || exit 1
# One process per worker; WEB_CONCURRENCY (default 2) sets the number of cores used.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers ${WEB_CONCURRENCY} --proxy-headers --forwarded-allow-ips='*' --timeout-graceful-shutdown 30"]
