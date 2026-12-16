# rag-chatbot: the API (FastAPI). All three models run in llama.cpp containers on the GPU (see docker-compose.yml): this
# image holds only the Python app, no ML framework and no models.
FROM python:3.13-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.9.30 /uv /bin/uv
ENV UV_NO_CACHE=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies from the lockfile alone, so code and README edits don't reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev

RUN useradd --system --uid 10001 --home-dir /app rag \
 && mkdir -p /data /app/knowledge && chown rag:rag /data
ENV KNOWLEDGE_DIR=/app/knowledge DB_PATH=/data/rag.db HOST=0.0.0.0 PORT=8000
USER rag
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import json,sys,urllib.request; sys.exit(0 if json.load(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4))['ready'] else 1)"
CMD ["rag-chatbot", "serve"]
