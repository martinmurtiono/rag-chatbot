import json
import time

import pytest
from fastapi.testclient import TestClient

from rag_chatbot.api import create_app
from rag_chatbot.llm import LlmClient
from rag_chatbot.service import RagService

AUTH = {"Authorization": "Bearer test-key"}


def sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        out.append((lines["event"], json.loads(lines["data"])))
    return out


@pytest.fixture
def client(settings, fake_embedder, fake_reranker, fake_llm):
    llm = LlmClient(settings.llm_url, transport=fake_llm.transport(), max_queue=settings.max_queue)
    service = RagService(settings, embedder=fake_embedder, reranker=fake_reranker, llm=llm)
    with TestClient(create_app(settings, service)) as c:
        for _ in range(200):
            if c.get("/health").json()["ready"]:
                break
            time.sleep(0.01)
        yield c


def ask(client, question, history=None):
    res = client.post("/v1/answer", json={"question": question, "history": history or []}, headers=AUTH)
    assert res.status_code == 200, res.text
    return sse(res.text)


def test_needs_an_api_key(settings):
    settings.api_key = ""
    with pytest.raises(RuntimeError, match="API_KEY"):
        create_app(settings)


def test_health_and_auth(client):
    h = client.get("/health").json()
    assert h["ready"] is True and h["chunks"] == 2 and h["models"]["embed"]
    assert client.post("/v1/answer", json={"question": "hi"}).status_code == 401
    assert (
        client.post("/v1/answer", json={"question": "hi"}, headers={"Authorization": "Bearer nope"}).status_code == 401
    )
    assert client.post("/v1/answer", json={"question": ""}, headers=AUTH).status_code == 422


def test_streams_a_grounded_answer(client, fake_llm):
    events = ask(client, "What does Martin do for fun? Does he lift weights?")
    assert [e for e, _ in events][-1] == "done"
    assert {e for e, _ in events} == {"token", "done"}
    text = "".join(d["text"] for e, d in events if e == "token")
    assert text == "Martin lifts weights and built GorillaLifts."  # "[1]" removed
    assert events[-1][1] == {"outcome": "answered", "answer": text}
    prompt = fake_llm.requests[0]["messages"]
    assert prompt[0]["role"] == "system"
    assert "<passages>" in prompt[-1]["content"] and "lifts weights" in prompt[-1]["content"]


def test_off_topic_and_not_covered_skip_the_llm(client, fake_llm):
    off = ask(client, "What is the capital of France?")
    assert "only answer questions about Martin" in off[0][1]["text"]
    assert off[-1] == ("done", {"outcome": "off-topic"})
    uncovered = ask(client, "What is Martin's favourite colour?")
    assert "don't have that in Martin's documents" in uncovered[0][1]["text"]
    assert uncovered[-1] == ("done", {"outcome": "not-covered"})
    assert fake_llm.requests == []


def test_follow_ups_use_the_history(client, fake_llm):
    ask(
        client,
        "What Android tracker did he write for that?",
        [{"question": "Does Martin lift weights?", "answer": "Yes."}],
    )
    roles = [m["role"] for m in fake_llm.requests[0]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


def test_only_words_pointing_back_add_the_previous_question_to_the_search(client, fake_reranker):
    history = [{"question": "Does Martin lift weights?", "answer": "Yes."}]
    ask(client, "What Android tracker did he write for that?", history)
    assert fake_reranker.calls[-1][0] == "Does Martin lift weights? What Android tracker did Martin write for that?"
    ask(client, "What are his hobbies?", history)  # "his" is the subject, not the previous question
    assert fake_reranker.calls[-1][0] == "What are Martin's hobbies?"


def test_llm_down_is_an_unavailable_error(client, fake_llm):
    fake_llm.down = True
    events = ask(client, "Does Martin lift weights?")
    assert events[-1][0] == "error" and events[-1][1]["error"] == "unavailable"


def test_retrieve_shows_the_pipeline(client):
    r = client.post("/v1/retrieve", json={"question": "Does Martin lift weights?"}, headers=AUTH).json()
    assert r["relevant"] and r["passages"][0]["doc"] == "bio.md"
    assert set(r["timingsMs"]) == {"embed", "vector", "keyword", "rerank"}
    assert 0 < r["passages"][0]["similarity"] <= 1
    assert 0 < r["passages"][0]["relevance"] <= 1


def test_embedding_server_down_is_an_unavailable_error(client, fake_embedder):
    from rag_chatbot.models import EmbedError

    def down(_query):
        raise EmbedError("embedding server unreachable")

    fake_embedder.embed_query = down
    events = ask(client, "Does Martin lift weights?")
    assert events == [
        ("error", {"error": "unavailable", "message": "The assistant isn't available right now. Try again later."})
    ]


def test_reranking_server_down_is_an_unavailable_error(client, fake_reranker):
    from rag_chatbot.models import RerankError

    def down(_query, _passages):
        raise RerankError("reranking server unreachable")

    fake_reranker.rerank = down
    events = ask(client, "Does Martin lift weights?")
    assert events == [
        ("error", {"error": "unavailable", "message": "The assistant isn't available right now. Try again later."})
    ]
    r = client.post("/v1/retrieve", json={"question": "Does Martin lift weights?"}, headers=AUTH)
    assert r.status_code == 503
