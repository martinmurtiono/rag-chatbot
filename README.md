# rag-chatbot

A self-hosted **retrieval-augmented generation (RAG)** service that answers questions about one person from their
own documents (resume, bio, notes). Runs three models, all in [llama.cpp](https://github.com/ggml-org/llama.cpp) on the
GPU through Vulkan: **BAAI/bge-small-en-v1.5** for embeddings, **BAAI/bge-reranker-v2-m3** for reranking and the relevance
gate, and **Qwen2.5-3B-Instruct** for answers. No hosted AI API, and no ML framework in the service itself: it is a
small Python app that talks to the three llama.cpp servers.

It answers; it does not decide who may ask. It keeps no visitor state and has no rate limits: put it behind a
backend that handles sign-in, limits and conversations, and sends the conversation so far with each question. The
[portfolio site](../portfolio-app) does that (`backend/src/chat`).

```
ingest   knowledge/*.pdf|md|txt ─▶ text (pypdf for PDFs) ─▶ chunks (by heading/paragraph, ≤ 1,200 chars,
         ~180 chars overlap, heading kept; in a resume, one chunk per dated role/degree, headed
         "SECTION › Company › Role, dates") ─▶ embeddings (bge-small-en-v1.5, 384 dims)
         ─▶ SQLite (vectors as BLOBs + an FTS5 keyword index). At startup and whenever the folder changes.

answer   follow-ups ("what did he do there?") are searched together with the previous question
         ─▶ hybrid retrieval: dense (cosine, top 20) + sparse (BM25 via FTS5, top 20), merged with
            Reciprocal Rank Fusion
         ─▶ reranking: bge-reranker-v2-m3 scores every candidate against the question (0–1), reading
            "About <name>." + heading + passage, and the question with he/his replaced by the name
         ─▶ relevance gate: the passages scoring ≥ RELEVANCE_THRESHOLD, best first, at most 4; none → a fixed
            reply and no LLM call (off-topic and prompt-injection questions stop here)
         ─▶ grounded prompt (short rules, fenced passages, last 2 turns) ─▶ Qwen2.5-3B-Instruct (Q4_K_M)
         ─▶ streamed as Server-Sent Events
```

The corpus is one person's documents (a few hundred chunks), so vector search is a brute-force dot product over a
matrix in memory: no vector database.

## Layout

| Path | |
| --- | --- |
| `src/rag_chatbot/api.py` | The HTTP API (FastAPI), API key check |
| `src/rag_chatbot/service.py` | Lifecycle (wait for the embedding server, index, watch the folder, warm up the LLM) and answering |
| `src/rag_chatbot/ingest.py`, `chunking.py`, `store.py` | Documents → chunks → embeddings → SQLite |
| `src/rag_chatbot/retrieve.py` | Hybrid search, RRF, relevance gate |
| `src/rag_chatbot/models.py`, `llm.py` | Clients for the two llama.cpp servers: embeddings; chat completions with a queue |
| `src/rag_chatbot/prompt.py` | The grounded prompt and fixed replies |
| `src/rag_chatbot/cli.py`, `config.py` | `rag-chatbot serve \| ingest \| eval`; settings |
| `knowledge/` | Your documents (git-ignored apart from its README) |
| `eval/` | Questions to grade a running service with (`questions.example.json`; yours in `questions.json`, git-ignored) |
| `tests/` | pytest, with a fake embedder and a fake LLM server |

## Run (Docker)

The compose file is set up for an **NVIDIA** GPU with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
(that's how Docker hands an NVIDIA card to a container). llama.cpp itself uses Vulkan, not CUDA, so AMD and Intel
GPUs work too, with different container settings: no `driver: nvidia` reservation, `NVIDIA_DRIVER_CAPABILITIES`
or `__GL_SHADER_DISK_CACHE_*`; instead pass `/dev/dri` into the three model services (`devices: [/dev/dri]`, plus
the host's `video`/`render` groups) and point Mesa's shader cache at the volume (`MESA_SHADER_CACHE_DIR`). That
variant is untested here.

```sh
cp .env.example .env               # set API_KEY: openssl rand -hex 32
# put documents in knowledge/
docker compose up -d --build       # rag-chatbot on :8095; the model servers are internal only
docker compose logs -f rag         # "embedding server ready", index built, "LLM ready"
curl -s localhost:8095/health      # "ready": true once it can answer
```

| Service | |
| --- | --- |
| `rag` | The API (image ~380 MB: Python and the app). The only published port. |
| `llm` | Qwen2.5-3B-Instruct in `llama-server` (Vulkan build), every layer on the GPU. |
| `embed` | bge-small-en-v1.5 in `llama-server --embedding --pooling cls` (same image), on the GPU. |
| `rerank` | bge-reranker-v2-m3 (f16) in `llama-server --reranking` (same image), on the GPU. |
| `models` | Downloads the three GGUF files into the `llm-models` volume once, checking their SHA-256, then exits. |

All three model servers use llama.cpp's **Vulkan** image (1.3 GB). Vulkan is vendor-neutral: the image ships no
CUDA (or ROCm) libraries and uses whichever GPU driver is passed in; here that's the NVIDIA driver, which supports
Vulkan as well as CUDA, passed in by the Container Toolkit. On an RTX 2060 (6 GB) it reads a
~1,400-token prompt in under a second (~1,800 tokens/s) and writes ~65 tokens/s; reranking ~20 candidates takes
~120 ms. Together the three take ~3.2 GB of VRAM (Qwen ~2.1 GB, reranker ~0.9 GB, bge-small ~0.25 GB). The index
lives in the `rag-data` volume.

**The reranker's GGUF** must be a correct conversion: `sinjab/bge-reranker-v2-m3-F16-GGUF` gives BAAI's published
reference scores (model card: `[-8.1875, 5.26171875]` for its panda example) to within f16 rounding, as does a fresh
conversion with llama.cpp's `convert_hf_to_gguf.py`. The older, much-downloaded `gpustack/bge-reranker-v2-m3-GGUF`
(2024) is off by up to 0.7; don't use it. To check a file: `/v1/rerank` on the rerank server with that example.

**Startup time.** Nothing is downloaded after the first run. On the very first start the GPU driver compiles
llama.cpp's shaders (about a minute: the service sends question-sized warm-ups to the reranker and the LLM before it
reports `ready`, so no visitor waits for it). They are kept in one volume per model server (`shader-cache-llm`,
`-embed`, `-rerank`: a cache shared between the three gets locked by one and ignored by the others), so later
starts, even of recreated containers, are ready in ~8 s. They are compiled again only after a driver or llama.cpp
image update.

**Rebuilding** the `rag` image takes seconds: dependencies are installed from `pyproject.toml` + `uv.lock` alone.

## API

Every `/v1` call needs `Authorization: Bearer <API_KEY>`. The port is published on all interfaces by default so
containers on this host can reach it through `host.docker.internal`; set `RAG_BIND=127.0.0.1` to keep it local.

| | |
| --- | --- |
| `GET /health` | `{ status, ready, chunks, llm, indexed, models }`. No key; no content. `ready` = documents indexed and LLM warmed up. |
| `POST /v1/answer` | `{ question, history?: [{ question, answer }] }` (≤ 6 turns, the last 2 are used) → SSE: `queued {ahead}`…, `token {text}`…, then `done {outcome, answer?}` (`answered`, `off-topic`, `not-covered`) or `error {error: busy \| unavailable, message}`. `503` until ready. |
| `POST /v1/retrieve` | `{ question }` → the passages found, with ranks, similarities, reranker relevance and timings (debugging, evals, tuning). |
| `POST /v1/reindex` | Index the knowledge folder now. |

The GPU answers one question at a time: up to `MAX_QUEUE` wait (and get `queued` events with their place), more
get `error: busy` right away. Each answer is logged as one JSON line (`"event": "answer"`: question, candidates with
their ranks, similarities and relevance, passages used, timings, outcome).

## The relevance threshold

`RELEVANCE_THRESHOLD` (default 0.03) is the reranker relevance (0–1) a passage needs to be used. It decides what
gets answered, so check it against your own documents: `/v1/retrieve` returns `bestScore` for any question.
Measured on a real resume plus `site-facts.md` (2026-12-16): 24 questions about the person scored 0.08–0.9997
(most above 0.4); 17 off-topic and prompt-injection questions 0.0000–0.009. 0.03 sits in the middle of that gap on
a log scale. A general question on a topic the person worked on ("Explain how rate limiting works", 0.24) passes,
since a passage really is about it. `rag-chatbot eval` checks both sides (answers and refusals).

Embedding similarity alone (the gate before the reranker) couldn't separate them: injection prompts full of
technical words scored as high as real questions against a resume (0.52–0.63 vs 0.54–0.84). And the reranker needs
both sides to say who they are about: with bare resume bullets and "he" in the question, real questions scored
0.001–0.06; with "About <name>." and the name in the question, 0.08–0.9997.

## Settings

In `.env` (see `.env.example`; only `API_KEY` is required).

| Setting | |
| --- | --- |
| `API_KEY` | Bearer token for `/v1`. |
| `RAG_PORT`, `RAG_BIND` | Host port (8095) and interface (`0.0.0.0`), compose only. |
| `SUBJECT_NAME`, `SUBJECT_FIRST_NAME`, `SUBJECT_PRONOUNS` | Who the chatbot is about (prompt and fixed replies). |
| `EMBED_URL`, `EMBED_QUERY_PREFIX` | The embedding server (compose sets `http://embed:8080`); bge's query instruction. |
| `RERANK_URL` | The reranking server (compose sets `http://rerank:8080`). |
| `RELEVANCE_THRESHOLD`, `TOP_K`, `CANDIDATES` | See above (0.03); passages given to the LLM (4); candidates per search (20). |
| `CHUNK_MAX_CHARS`, `CHUNK_OVERLAP_CHARS` | 1,200 and 180. |
| `LLM_URL`, `LLM_MODEL`, `LLM_API_KEY` | Any OpenAI-compatible server (compose sets `http://llm:8080`). |
| `LLM_MAX_TOKENS`, `LLM_TEMPERATURE`, `LLM_TIMEOUT_SECONDS`, `MAX_QUEUE` | 350, 0.2, 60 s, 8. |
| `LLM_MODEL_*`, `EMBED_MODEL_*`, `RERANK_MODEL_*` (`_FILE`, `_URL`, `_SHA256`) | The GGUF files the `models` service downloads. |

## Develop

Python 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync                       # ~100 MB
uv run pytest                 # fake embedder and fake LLM server: no GPU, downloads or network
uv run ruff check . && uv run ruff format --check .
uv run rag-chatbot serve      # needs the two model servers at EMBED_URL and LLM_URL
uv run rag-chatbot eval       # ask a running service eval/questions.json and grade the answers
```

Without installing anything locally:

```sh
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e UV_CACHE_DIR=/tmp/uvc -e UV_PROJECT_ENVIRONMENT=/tmp/venv \
  -v "$PWD":/app -w /app ghcr.io/astral-sh/uv:0.9.30-python3.13-bookworm-slim \
  sh -c 'uv sync --frozen -q && uv run pytest -p no:cacheprovider && uv run ruff check --no-cache .'
```
