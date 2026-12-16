import json

import httpx
import numpy as np
import pytest

from rag_chatbot.models import (
    BATCH,
    MAX_QUERY_CHARS,
    EmbedError,
    LlamaCppEmbedder,
    LlamaCppReranker,
    RerankError,
    relevance,
)


class FakeServer:
    """llama-server's /v1/embeddings: answers each input with an unnormalised vector, out of order."""

    def __init__(self):
        self.inputs: list[list[str]] = []
        self.status = 200

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(self.status)
        texts = json.loads(request.content)["input"]
        self.inputs.append(texts)
        if self.status != 200:
            return httpx.Response(self.status, text="boom")
        data = [{"index": i, "embedding": [float(len(t)), 3.0, 4.0]} for i, t in enumerate(texts)]
        return httpx.Response(200, json={"data": list(reversed(data))})


@pytest.fixture
def server():
    return FakeServer()


@pytest.fixture
def embedder(server):
    return LlamaCppEmbedder(
        "http://embed", "bge", query_prefix="Q: ", passage_prefix="", transport=httpx.MockTransport(server.handler)
    )


def test_batches_keeps_order_and_normalises(embedder, server):
    passages = [f"p{'x' * i}" for i in range(BATCH + 5)]
    v = embedder.embed_passages(passages)
    assert v.shape == (BATCH + 5, 3)
    assert [len(b) for b in server.inputs] == [BATCH, 5]
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1, rtol=1e-6)
    assert v[0, 0] < v[-1, 0]  # longer text, bigger first component: order kept despite the shuffled reply


def test_query_gets_the_prefix_and_is_cut_to_fit(embedder, server):
    embedder.embed_query("y" * 5000)
    sent = server.inputs[-1][0]
    assert sent.startswith("Q: ") and len(sent) == 3 + MAX_QUERY_CHARS


def test_errors_and_health(embedder, server):
    assert embedder.healthy()
    server.status = 503
    assert not embedder.healthy()
    with pytest.raises(EmbedError, match="503"):
        embedder.embed_query("hi")
    assert embedder.embed_passages([]).size == 0


class FakeRerankServer:
    """llama-server's /v1/rerank: raw scores (logits), best first, as llama.cpp returns them."""

    def __init__(self):
        self.bodies: list[dict] = []
        self.status = 200
        self.drop_one = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(self.status)
        body = json.loads(request.content)
        self.bodies.append(body)
        if self.status != 200:
            return httpx.Response(self.status, text="boom")
        results = [{"index": i, "relevance_score": 2.0 - 4 * i} for i in range(len(body["documents"]))]
        if self.drop_one:
            results.pop()
        return httpx.Response(200, json={"results": sorted(results, key=lambda r: -r["relevance_score"])[::-1]})


def test_reranker_returns_relevance_in_passage_order():
    server = FakeRerankServer()
    reranker = LlamaCppReranker("http://rerank", "bge-reranker", transport=httpx.MockTransport(server.handler))
    scores = reranker.rerank("q" * (MAX_QUERY_CHARS + 50), ["a", "b", "c"])
    assert scores == pytest.approx([relevance(2.0), relevance(-2.0), relevance(-6.0)])
    assert scores[0] > 0.8 and scores[2] < 0.01
    assert server.bodies[0] == {"query": "q" * MAX_QUERY_CHARS, "documents": ["a", "b", "c"]}
    assert reranker.rerank("q", []) == [] and len(server.bodies) == 1  # nothing to score: no request


def test_relevance_is_the_sigmoid_of_the_raw_score():
    assert relevance(0) == 0.5
    assert relevance(5.2768) == pytest.approx(0.9949, abs=1e-4)  # BAAI's panda example
    assert relevance(-8.1876) == pytest.approx(0.000278, abs=1e-6)


def test_reranker_errors_and_health():
    server = FakeRerankServer()
    reranker = LlamaCppReranker("http://rerank", "bge-reranker", transport=httpx.MockTransport(server.handler))
    assert reranker.healthy()
    server.drop_one = True
    with pytest.raises(RerankError, match="scored 2 of 3"):
        reranker.rerank("q", ["a", "b", "c"])
    server.status = 503
    assert not reranker.healthy()
    with pytest.raises(RerankError, match="503"):
        reranker.rerank("q", ["a"])

    def unreachable(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(RerankError, match="unreachable"):
        LlamaCppReranker("http://x", "m", transport=httpx.MockTransport(unreachable)).rerank("q", ["a"])
