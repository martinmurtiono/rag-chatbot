"""Retrieval: find the passages that answer a question, in four steps.

1. Hybrid search. Two searches that fail differently: dense (bge-small embedding similarity) finds passages that mean
   the same thing in other words ("hobbies" → "in his free time he lifts"); sparse (BM25 over the FTS5 keyword index)
   finds exact terms embeddings blur (names, technologies, acronyms).
2. Reciprocal Rank Fusion merges the two rankings using ranks only (their scores aren't comparable):
   score = Σ 1 / (k + rank). A passage near the top of both lists wins.
3. Reranking: bge-reranker-v2-m3 reads the question together with each candidate (heading included) and scores how
   well the passage answers it (0–1). Embedding similarity only says "same topic"; the reranker tells "answers it"
   apart from "uses the same words", which is what the gate needs. It must see who both are about: a resume bullet
   ("Integrated a Redis caching layer") names nobody, and "Has he worked with Redis?" doesn't say who "he" is, so
   it scores them as unrelated. So each passage is labelled "About <name>." and the question's pronouns become the
   name ("Has Martin worked with Redis?"), for the reranker only.
4. Relevance gate: the passages scoring at least the threshold, best first, go to the LLM. If none does, the
   documents don't answer the question, and the LLM isn't asked at all.
"""

import re
import time
from dataclasses import dataclass, field

import numpy as np

from .chunking import passage_text
from .models import Embedder, Reranker
from .store import Store

RRF_K = 60

STOPWORDS = set(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "him",
        "his",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "she",
        "so",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "about",
        "tell",
    ]
)


@dataclass
class Passage:
    id: int
    doc: str
    heading: str
    text: str
    vector_rank: int | None  # 1-based rank in each search; None = not among its candidates
    keyword_rank: int | None
    fused_score: float
    similarity: float  # cosine similarity to the question (bge-small)
    relevance: float = 0.0  # how well it answers the question, 0–1 (bge-reranker-v2-m3)


@dataclass
class Retrieval:
    passages: list[Passage]  # what the LLM gets
    candidates: list[Passage]  # everything either search found, most relevant first (for the log)
    best_score: float  # the highest reranker relevance among the candidates
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def relevant(self) -> bool:
        return bool(self.passages)


def keyword_query(question: str) -> str:
    """An FTS5 query matching any of the question's words (quoted, so FTS5 syntax in the question is just text)."""
    words = re.findall(r"[^\W_][\w'+#.-]*", question.lower())
    terms: list[str] = []
    for w in words:
        t = re.sub(r"'s$", "", w.rstrip("'."))
        if t and t not in STOPWORDS and t not in terms:
            terms.append(t)
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)


def name_subject(question: str, first_name: str, pronouns: tuple[str, str, str]) -> str:
    """The question with the subject's pronouns replaced by their name: "What was his major?" → "What was Martin's
    major?". With an ambiguous possessive (her/her) the name is used without "'s"."""
    subject, obj, possessive = (p.lower() for p in pronouns)
    names = {subject: first_name, obj: first_name}
    names.setdefault(possessive, f"{first_name}'s")
    pattern = re.compile(r"\b(" + "|".join(re.escape(p) for p in sorted(names, key=len, reverse=True)) + r")\b", re.I)
    return pattern.sub(lambda m: names[m.group(1).lower()], question)


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for i, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + i + 1)
    return scores


def retrieve(
    store: Store,
    embedder: Embedder,
    reranker: Reranker,
    query: str,
    *,
    threshold: float,
    candidates: int = 20,
    top_k: int = 4,
    rerank_query: str | None = None,
    subject_label: str = "",
) -> Retrieval:
    """`rerank_query` (default: the query) is what the reranker reads, `subject_label` the line above each passage."""

    def ms(a: float, b: float) -> float:
        return round((b - a) * 1000, 1)

    t0 = time.perf_counter()
    query_vector = embedder.embed_query(query)
    t1 = time.perf_counter()

    chunks, matrix = store.vectors()
    row = {c.id: i for i, c in enumerate(chunks)}
    sims = matrix @ query_vector if chunks else np.zeros(0, dtype=np.float32)
    vector_ranking = [chunks[i].id for i in np.argsort(-sims)[:candidates]]
    t2 = time.perf_counter()

    keyword_ranking = store.keyword_search(keyword_query(query), candidates)
    t3 = time.perf_counter()

    shortlist: list[Passage] = []
    for chunk_id, score in sorted(
        reciprocal_rank_fusion([vector_ranking, keyword_ranking]).items(), key=lambda kv: -kv[1]
    ):
        i = row.get(chunk_id)
        if i is None:
            continue
        c = chunks[i]
        shortlist.append(
            Passage(
                id=c.id,
                doc=c.doc,
                heading=c.heading,
                text=c.text,
                vector_rank=vector_ranking.index(chunk_id) + 1 if chunk_id in vector_ranking else None,
                keyword_rank=keyword_ranking.index(chunk_id) + 1 if chunk_id in keyword_ranking else None,
                fused_score=score,
                similarity=float(sims[i]),
            )
        )

    texts = [subject_label + passage_text(p.heading, p.text) for p in shortlist]
    for p, score in zip(shortlist, reranker.rerank(rerank_query or query, texts), strict=True):
        p.relevance = score
    shortlist.sort(key=lambda p: -p.relevance)  # stable: ties keep the fused order
    t4 = time.perf_counter()

    return Retrieval(
        passages=[p for p in shortlist if p.relevance >= threshold][:top_k],
        candidates=shortlist,
        best_score=max((p.relevance for p in shortlist), default=0.0),
        timings_ms={"embed": ms(t0, t1), "vector": ms(t1, t2), "keyword": ms(t2, t3), "rerank": ms(t3, t4)},
    )
