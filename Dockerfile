# syntax=docker/dockerfile:1.7
FROM python:3.11-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.10.7 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra dense --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --extra dense

FROM python:3.11-slim
RUN useradd --create-home --uid 10001 rag
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY examples ./examples
RUN mkdir -p /app/models && chown rag:rag /app/models
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PORT=8000 \
    FASTEMBED_CACHE_PATH=/app/models RAGBENCH_PRELOAD=/app/examples/corpus.jsonl
USER rag
# Bake the ONNX models into the image so cold starts don't download them.
RUN python -c "from ragbench.dense import DenseIndex, CrossEncoderReranker; DenseIndex(); CrossEncoderReranker()"
EXPOSE 8000
CMD ["sh", "-c", "uvicorn ragbench.server:app --host 0.0.0.0 --port ${PORT}"]
