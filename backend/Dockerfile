# syntax=docker/dockerfile:1.6
# Build context = backend/.   docker build -t sourcescope-api backend/
# The vector index is built INSIDE the image, so the container starts ready: no downloads or indexing at runtime.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf TOKENIZERS_PARALLELISM=false

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch: the default wheel drags in ~2 GB of CUDA libraries that a CPU host never uses.
COPY requirements-prod.txt ./
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements-prod.txt

COPY app ./app
COPY scripts ./scripts
# The cached documentation pages (commit them: python scripts/fetch_docs.py). They make the build reproducible and offline.
COPY data/raw ./data/raw
RUN test -f data/raw/first-steps.md || (echo "ERROR: backend/data/raw is empty. Run 'python scripts/fetch_docs.py' and commit the result." && exit 1)

# Build the Chroma collections for both chunking strategies and download the embedding model into the image.
RUN python scripts/build_index.py --strategy all

# Optional: also bake in the ~1 GB cross-encoder (only if you will run with RERANK=true).
ARG PRELOAD_RERANKER=false
RUN if [ "$PRELOAD_RERANKER" = "true" ]; then python -c "from sentence_transformers import CrossEncoder; CrossEncoder('BAAI/bge-reranker-base')"; fi

# Published evaluation results (the /eval page reads these JSON summaries; .dockerignore drops the bulky raw files).
COPY eval/results ./eval/results

RUN useradd --create-home app && mkdir -p /var/data && chown -R app:app /app /opt/hf /var/data
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import os,urllib.request as u; u.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT','8000'), timeout=4)"

# --proxy-headers: behind Render/Railway the real client IP arrives in X-Forwarded-For (used by the rate limiter).
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
