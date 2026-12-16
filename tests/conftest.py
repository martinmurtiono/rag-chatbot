"""Fakes: bag-of-words "embeddings", a word-overlap "reranker" and a scripted OpenAI-compatible LLM server, so the tests need no GPU, no
downloads and no network."""

import asyncio
import json
import re

import httpx
import numpy as np
import pytest

from rag_chatbot.config import Settings

DIMS = 4096  # wide enough that different words practically never share a slot
_SKIP = {"what", "does", "the", "and", "his", "about", "martin"}  # the subject is in every passage: no signal


def words(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 2 and w not in _SKIP]


def hash_vector(text: str) -> np.ndarray:
    v = np.zeros(DIMS, dtype=np.float32)
    for w in words(text):
        h = 0
        for ch in w:
            h = (h * 31 + ord(ch)) & 0xFFFFFFFF
        v[h % DIMS] += 1
    n = np.linalg.norm(v)
    return v / n if n else v


class FakeEmbedder:
    model = "fake-embedder"

    def embed_query(self, query):
        return hash_vector(query)

    def __init__(self):
        self.down = False

    def healthy(self):
        return not self.down

    def embed_passages(self, passages):
        return np.stack([hash_vector(p) for p in passages]) if passages else np.zeros((0, DIMS), np.float32)


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


class FakeReranker:
    """Relevance = the share of the query's words found in the passage."""

    model = "fake-reranker"

    def __init__(self):
        self.down = False
        self.calls: list[tuple[str, list[str]]] = []

    def healthy(self):
        return not self.down

    def rerank(self, query, passages):
        self.calls.append((query, passages))
        q = set(words(query))
        return [len(q & set(words(p))) / len(q) if q else 0.0 for p in passages]


@pytest.fixture
def fake_reranker() -> FakeReranker:
    return FakeReranker()


RESUME = """# Experience

Martin Murtiono is a software engineer in Austin, Texas. He builds backend systems and APIs with Node.js and Go.

He built an emulator orchestrator that streams Android phones into the browser over scrcpy.

# Hobbies

In his free time Martin lifts weights, and he built GorillaLifts, an Android workout tracker written in Kotlin.
"""


@pytest.fixture
def knowledge(tmp_path):
    d = tmp_path / "knowledge"
    d.mkdir()
    (d / "bio.md").write_text(RESUME)
    (d / "README.md").write_text("Put documents here.")
    return d


@pytest.fixture
def settings(tmp_path, knowledge) -> Settings:
    return Settings(
        _env_file=None,
        api_key="test-key",
        knowledge_dir=knowledge,
        db_path=tmp_path / "rag.db",
        relevance_threshold=0.1,
        max_queue=1,
        reindex_interval_seconds=0,
    )


class FakeLlm:
    """An OpenAI-compatible /v1/chat/completions that streams `reply`, recording what it was asked."""

    def __init__(self):
        self.requests: list[dict] = []
        self.reply = "Martin lifts weights [1] and built GorillaLifts."
        self.delay = 0.0
        self.down = False

    async def handler(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("down", request=request)
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        body = json.loads(request.content)
        if body["max_tokens"] > 8:  # not the warm-up
            self.requests.append(body)
        reply, delay = self.reply, self.delay

        async def stream():
            await asyncio.sleep(delay)
            for i in range(0, len(reply), 6):
                yield f"data: {json.dumps({'choices': [{'delta': {'content': reply[i : i + 6]}}]})}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=stream())

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


@pytest.fixture
def fake_llm() -> FakeLlm:
    return FakeLlm()


@pytest.fixture
def anyio_backend():
    return "asyncio"
