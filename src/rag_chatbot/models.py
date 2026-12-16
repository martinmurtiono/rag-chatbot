"""The two retrieval models, each served by llama.cpp's server on the GPU.

- Embeddings: BAAI/bge-small-en-v1.5 (384 dimensions, CLS pooling; `llama-server --embedding --pooling cls`).
  Vectors are L2-normalised, so a dot product is the cosine similarity. Queries get bge's instruction prefix so they
  land near the passages that answer them; passages are embedded as they are.
- Reranking: BAAI/bge-reranker-v2-m3 (`llama-server --reranking`), a cross-encoder: it reads the question and a
  passage together and scores how well the passage answers it. Its raw score is a logit; `relevance` maps it to 0–1
  with a sigmoid (what BAAI's own `normalize=True` does).

`Embedder` and `Reranker` are protocols so tests can use fakes.
"""

import math
from typing import Protocol

import httpx
import numpy as np

# bge-small reads at most 512 tokens; ~4 characters a token in English, so this keeps a query well inside it.
MAX_QUERY_CHARS = 1500
BATCH = 32


class Embedder(Protocol):
    model: str

    def embed_query(self, query: str) -> np.ndarray: ...

    def embed_passages(self, passages: list[str]) -> np.ndarray: ...

    def healthy(self) -> bool: ...


class ModelError(Exception):
    """A model server is unreachable or failed."""


class EmbedError(ModelError):
    """The embedding server is unreachable or failed."""


class RerankError(ModelError):
    """The reranking server is unreachable or failed."""


class Reranker(Protocol):
    model: str

    def rerank(self, query: str, passages: list[str]) -> list[float]: ...

    def healthy(self) -> bool: ...


class LlamaCppEmbedder:
    def __init__(
        self,
        url: str,
        model: str,
        *,
        query_prefix: str = "",
        passage_prefix: str = "",
        timeout_seconds: float = 30,
        transport: httpx.BaseTransport | None = None,
    ):
        self.model = model
        self._query_prefix = query_prefix
        self._passage_prefix = passage_prefix
        self._http = httpx.Client(base_url=url.rstrip("/"), timeout=timeout_seconds, transport=transport)

    def close(self) -> None:
        self._http.close()

    def healthy(self) -> bool:
        """The server is up and its model loaded."""
        try:
            return self._http.get("/health", timeout=3).status_code == 200
        except httpx.HTTPError:
            return False

    def _embed(self, texts: list[str]) -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), BATCH):
            try:
                res = self._http.post("/v1/embeddings", json={"input": texts[i : i + BATCH]})
            except httpx.HTTPError as err:
                raise EmbedError(f"embedding server unreachable: {err}") from err
            if res.status_code != 200:
                raise EmbedError(f"embedding server returned {res.status_code}: {res.text[:200]}")
            data = sorted(res.json()["data"], key=lambda d: d["index"])
            out += [d["embedding"] for d in data]
        vectors = np.asarray(out, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)

    def embed_query(self, query: str) -> np.ndarray:
        return self._embed([self._query_prefix + query[:MAX_QUERY_CHARS]])[0]

    def embed_passages(self, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.zeros((0, 0), dtype=np.float32)
        return self._embed([self._passage_prefix + p for p in passages])


def embedder_from(settings) -> LlamaCppEmbedder:
    return LlamaCppEmbedder(
        settings.embed_url,
        settings.embed_model,
        query_prefix=settings.embed_query_prefix,
        passage_prefix=settings.embed_passage_prefix,
        timeout_seconds=settings.embed_timeout_seconds,
    )


def relevance(logit: float) -> float:
    """The reranker's raw score as 0–1."""
    return 1 / (1 + math.exp(-logit))


class LlamaCppReranker:
    def __init__(
        self,
        url: str,
        model: str,
        *,
        timeout_seconds: float = 30,
        transport: httpx.BaseTransport | None = None,
    ):
        self.model = model
        self._http = httpx.Client(base_url=url.rstrip("/"), timeout=timeout_seconds, transport=transport)

    def close(self) -> None:
        self._http.close()

    def healthy(self) -> bool:
        try:
            return self._http.get("/health", timeout=3).status_code == 200
        except httpx.HTTPError:
            return False

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        """Each passage's relevance to the query (0–1), in the passages' order."""
        if not passages:
            return []
        try:
            res = self._http.post("/v1/rerank", json={"query": query[:MAX_QUERY_CHARS], "documents": passages})
        except httpx.HTTPError as err:
            raise RerankError(f"reranking server unreachable: {err}") from err
        if res.status_code != 200:
            raise RerankError(f"reranking server returned {res.status_code}: {res.text[:200]}")
        scores = {r["index"]: r["relevance_score"] for r in res.json()["results"]}
        if set(scores) != set(range(len(passages))):
            raise RerankError(f"reranking server scored {len(scores)} of {len(passages)} passages")
        return [relevance(scores[i]) for i in range(len(passages))]


def reranker_from(settings) -> LlamaCppReranker:
    return LlamaCppReranker(settings.rerank_url, settings.rerank_model, timeout_seconds=settings.rerank_timeout_seconds)
