"""The HTTP API (FastAPI).

    GET  /health        {status, ready, chunks, llm, indexed, models} — no key needed, reveals no content
    POST /v1/answer     {question, history?} → Server-Sent Events: queued*, token*, then done or error
    POST /v1/retrieve   {question} → the passages retrieval found, with ranks and scores (debugging, evals)
    POST /v1/reindex    index the knowledge folder now

Every /v1 call needs `Authorization: Bearer <API_KEY>`. The service is meant to sit behind another backend that
decides who may ask and how often (see README).
"""

import asyncio
import contextlib
import hmac
import json
import logging
from dataclasses import asdict

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import Settings
from .models import ModelError
from .prompt import Turn
from .service import RagService

log = logging.getLogger("rag_chatbot")


class TurnIn(BaseModel):
    question: str = Field(max_length=2000)
    answer: str = Field(max_length=4000)


class AnswerIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[TurnIn] = Field(default_factory=list, max_length=6)


class RetrieveIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def create_app(settings: Settings, service: RagService | None = None) -> FastAPI:
    if not settings.api_key:
        raise RuntimeError("API_KEY is not set: every /v1 call needs it (e.g. `openssl rand -hex 32`)")
    svc = service or RagService(settings)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Wait for the embedding and reranking servers, index and warm up the LLM in the background: /health answers
        # (ready: false) meanwhile.
        task = asyncio.create_task(svc.start())
        yield
        task.cancel()
        await svc.stop()

    app = FastAPI(title="rag-chatbot", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.service = svc

    def require_key(authorization: str = Header("")) -> None:
        given = authorization.removeprefix("Bearer ").strip()
        if not hmac.compare_digest(given.encode(), settings.api_key.encode()):
            raise HTTPException(401, "missing or wrong API key")

    def require_ready() -> None:
        if not svc.ready:
            raise HTTPException(503, "not ready")

    @app.get("/health")
    async def health():
        body = {
            "status": "ok" if not svc.startup_error else "error",
            "ready": svc.ready,
            "chunks": svc.store.chunk_count(),
            "llm": svc.llm_ready,
            "indexed": svc.indexed,
            "models": {
                "embed": settings.embed_model,
                "rerank": settings.rerank_model,
                "llm": settings.llm_model or None,
            },
        }
        return JSONResponse(body, status_code=500 if svc.startup_error else 200)

    @app.post("/v1/answer", dependencies=[Depends(require_key), Depends(require_ready)])
    async def answer(body: AnswerIn):
        history = [Turn(t.question, t.answer) for t in body.history[-2:]]

        async def events():
            async with contextlib.aclosing(svc.answer(body.question.strip(), history)) as stream:
                async for name, data in stream:
                    yield f"event: {name}\ndata: {json.dumps(data)}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.post("/v1/retrieve", dependencies=[Depends(require_key)])
    async def retrieve(body: RetrieveIn):
        if not svc.indexed:
            raise HTTPException(503, "not indexed yet")
        try:
            r = await svc.retrieve(body.question)
        except ModelError as err:
            raise HTTPException(503, str(err)) from err
        return {
            "relevant": r.relevant,
            "bestScore": r.best_score,
            "passages": [asdict(p) for p in r.passages],
            "candidates": [asdict(p) for p in r.candidates],
            "timingsMs": r.timings_ms,
        }

    @app.post("/v1/reindex", dependencies=[Depends(require_key)])
    async def reindex():
        if not svc.indexed:
            raise HTTPException(503, "not indexed yet")
        return asdict(await svc.reindex())

    return app
