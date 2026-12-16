"""The RAG service: owns the index and the clients for its three models (embeddings, reranker, LLM), and answers one
question at a time. All three run in llama.cpp on the GPU.

    ingest   knowledge/ → text → chunks → embeddings (bge-small-en-v1.5) → SQLite (+ FTS5)
    answer   hybrid retrieval (dense + BM25, fused with RRF) → reranking (bge-reranker-v2-m3) → relevance gate
             → grounded prompt → LLM (Qwen2.5-3B-Instruct) → streamed answer

It keeps no visitor state: the caller sends the conversation so far (and decides who may ask, and how often).
"""

import asyncio
import contextlib
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import asdict

from .config import Settings
from .ingest import IngestReport, ingest, snapshot
from .llm import LlmBusy, LlmClient, LlmError, Queued
from .models import Embedder, ModelError, Reranker, embedder_from, reranker_from
from .prompt import MarkerFilter, Prompts, Turn, clean_answer
from .retrieve import Retrieval, name_subject, retrieve
from .store import Store

log = logging.getLogger("rag_chatbot")

# Words that point back at the previous question ("what did he do there?"). Not the subject's own pronouns: those
# are replaced by the name for the reranker, so "What was his major?" stands on its own.
_FOLLOW_UP_WORDS = {"it", "its", "that", "this", "there", "they", "them", "those", "these", "then"}

# About as long as a real prompt (system rules + 4 passages + question), so the large-batch shaders are ready too.
_WARM_UP_PROMPT = "Reply with one word. " + " ".join(
    f"Passage {i}: notes about projects and skills." for i in range(120)
)

Event = tuple[str, dict]  # (event name, data): queued / token / done / error


class RagService:
    def __init__(
        self,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        llm: LlmClient | None = None,
    ):
        self.settings = settings
        self.prompts = Prompts(settings)
        self.store = Store(settings.db_path)
        self.llm = llm or LlmClient(
            settings.llm_url,
            model=settings.llm_model,
            api_key=settings.llm_api_key,
            timeout_seconds=settings.llm_timeout_seconds,
            max_queue=settings.max_queue,
            temperature=settings.llm_temperature,
        )
        self.embedder: Embedder = embedder or embedder_from(settings)
        self.reranker: Reranker = reranker or reranker_from(settings)
        self.indexed = False
        self.llm_ready = False
        self._warming = False
        self.startup_error: str | None = None
        self._tasks: list[asyncio.Task] = []
        self._ingest_lock = asyncio.Lock()
        follow = _FOLLOW_UP_WORDS - {p.lower() for p in settings.pronouns}
        self._follow_up = re.compile(r"\b(" + "|".join(sorted(follow)) + r")\b", re.IGNORECASE)

    # ---- lifecycle

    @property
    def ready(self) -> bool:
        """Documents indexed, LLM warmed up."""
        return self.indexed and self.llm_ready and self.store.chunk_count() > 0

    async def start(self) -> None:
        """Waits for the embedding and reranking servers, indexes the knowledge folder, then keeps watching it and
        warms up the LLM."""
        try:
            await self._wait_for("embedding", self.embedder, self.settings.embed_url)
            await self._wait_for("reranking", self.reranker, self.settings.rerank_url)
            await self.reindex()
            await self._warm_up_reranker()
            self.indexed = True
        except Exception as err:
            self.startup_error = str(err)
            log.exception("could not start")
            return
        if self.settings.reindex_interval_seconds > 0:
            self._tasks.append(asyncio.create_task(self._watch()))
        self._tasks.append(asyncio.create_task(self.warm_up()))

    async def _wait_for(self, what: str, server: Embedder | Reranker, url: str) -> None:
        attempt = 0
        while not await asyncio.to_thread(server.healthy):
            if attempt % 12 == 0:
                log.info("waiting for the %s server at %s", what, url)
            attempt += 1
            await asyncio.sleep(2)
        log.info("%s server ready at %s (%s)", what, url, server.model)

    async def _warm_up_reranker(self) -> None:
        """The first reranks after the server starts are slow (seconds: the GPU driver compiles shaders for the batch
        sizes it meets), so two question-sized ones run before answering anyone."""
        started = time.perf_counter()
        for question in (f"What did {self.settings.subject_first_name} work on?", "What are his skills?"):
            with contextlib.suppress(Exception):
                await self.retrieve(question)
        log.info("reranker warmed up in %.1f s", time.perf_counter() - started)

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.llm.aclose()
        for server in (self.embedder, self.reranker):
            if close := getattr(server, "close", None):
                close()
        self.store.close()

    async def reindex(self) -> IngestReport:
        async with self._ingest_lock:
            s = self.settings
            report = await asyncio.to_thread(
                ingest, self.store, self.embedder, s.knowledge_dir, s.chunk_max_chars, s.chunk_overlap_chars
            )
        log.info(
            "index: %d chunks (%d added, %d updated, %d removed, %d unchanged, %d failed)",
            report.chunks,
            len(report.added),
            len(report.updated),
            len(report.removed),
            report.unchanged,
            len(report.failed),
        )
        if report.chunks == 0:
            log.warning("no documents in %s: not answering until there are", self.settings.knowledge_dir.resolve())
        return report

    async def _watch(self) -> None:
        """Re-indexes when a file in the knowledge folder is added, changed or removed (polling: works on any mount)."""
        seen = await asyncio.to_thread(snapshot, self.settings.knowledge_dir)
        while True:
            await asyncio.sleep(self.settings.reindex_interval_seconds)
            now = await asyncio.to_thread(snapshot, self.settings.knowledge_dir)
            if now != seen:
                seen = now
                with contextlib.suppress(Exception):
                    await self.reindex()

    async def warm_up(self) -> None:
        """The first requests after the LLM starts are slow (the GPU driver compiles shaders for each batch size it
        meets), so a question-sized one is sent before answering anyone. Retries until the LLM server is up; runs
        again whenever it stops answering."""
        if self._warming:
            return
        self._warming = True
        self.llm_ready = False
        try:
            await self._warm_up_loop()
        finally:
            self._warming = False

    async def _warm_up_loop(self) -> None:
        attempt = 0
        while True:
            try:
                if not await self.llm.healthy():
                    raise LlmError("not healthy yet")
                async for _ in self.llm.generate([{"role": "user", "content": _WARM_UP_PROMPT}], max_tokens=4):
                    pass
                self.llm_ready = True
                log.info("LLM ready at %s", self.settings.llm_url)
                return
            except (LlmError, LlmBusy) as err:
                if attempt % 12 == 0:
                    log.info("waiting for the LLM at %s (%s)", self.settings.llm_url, err)
                attempt += 1
                await asyncio.sleep(5)

    # ---- answering

    async def retrieve(self, question: str) -> Retrieval:
        s = self.settings
        return await asyncio.to_thread(
            retrieve,
            self.store,
            self.embedder,
            self.reranker,
            question,
            threshold=s.relevance_threshold,
            candidates=s.candidates,
            top_k=s.top_k,
            rerank_query=name_subject(question, s.subject_first_name, s.pronouns),
            subject_label=f"About {s.subject_name}.\n",
        )

    async def answer(self, question: str, history: list[Turn]) -> AsyncIterator[Event]:
        """Answers one question: yields ("queued", {ahead}), ("token", {text})…, then ("done", {outcome}) or
        ("error", {error, message}). Outcomes: answered, off-topic, not-covered."""
        started = time.perf_counter()
        previous = history[-1] if history else None
        search_query = f"{previous.question} {question}" if previous and self._follow_up.search(question) else question
        try:
            retrieval = await self.retrieve(search_query)
        except ModelError as err:
            log.warning(json.dumps({"event": "answer", "outcome": "retrieval-error", "error": str(err)}))
            yield (
                "error",
                {"error": "unavailable", "message": "The assistant isn't available right now. Try again later."},
            )
            return
        line: dict = {
            "event": "answer",
            "question": question[:200],
            "searchQuery": search_query[:300] if search_query != question else None,
            "bestScore": round(retrieval.best_score, 3),
            "candidates": [
                {
                    k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in asdict(p).items()
                    if k not in ("text", "heading")
                }
                for p in retrieval.candidates
            ],
            "used": [p.id for p in retrieval.passages],
            "timingsMs": retrieval.timings_ms,
        }

        def finish(outcome: str, **extra) -> None:
            line.update(outcome=outcome, totalMs=round((time.perf_counter() - started) * 1000), **extra)
            log.info(json.dumps(line))

        if not retrieval.relevant:
            # No passage is relevant: don't ask the LLM (it could only make something up).
            about = bool(self.prompts.about_subject.search(question))
            yield "token", {"text": self.prompts.not_covered if about else self.prompts.off_topic}
            outcome = "not-covered" if about else "off-topic"
            finish(outcome)
            yield "done", {"outcome": outcome}
            return

        messages = self.prompts.messages(question, retrieval.passages, history)
        markers = MarkerFilter()
        answer = ""
        first_token = 0.0
        try:
            async with contextlib.aclosing(self.llm.generate(messages, self.settings.llm_max_tokens)) as stream:
                async for piece in stream:
                    if isinstance(piece, Queued):
                        yield "queued", {"ahead": piece.ahead}
                        continue
                    first_token = first_token or time.perf_counter()
                    answer += piece
                    if text := markers.push(piece):
                        yield "token", {"text": text}
            if rest := markers.flush():
                yield "token", {"text": rest}
        except LlmBusy:
            finish("busy")
            yield "error", {"error": "busy", "message": "Lots of people are asking right now. Try again in a minute."}
            return
        except LlmError as err:
            finish("llm-error", error=str(err))
            self._tasks.append(asyncio.create_task(self.warm_up()))
            yield (
                "error",
                {"error": "unavailable", "message": "The assistant isn't available right now. Try again later."},
            )
            return

        final = clean_answer(answer)
        if not final:
            final = self.prompts.not_covered
            yield "token", {"text": final}
        finish(
            "answered",
            firstTokenMs=round((first_token - started) * 1000) if first_token else None,
            answerChars=len(final),
        )
        yield "done", {"outcome": "answered", "answer": final}
