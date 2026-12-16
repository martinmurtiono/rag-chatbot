"""The generation model, through any OpenAI-compatible chat completions server (by default llama.cpp running
Qwen2.5-3B-Instruct on the GPU; vLLM and others work the same). Answers stream token by token.

The GPU answers one question at a time, so requests wait in a queue: they learn their place in it while they wait,
and when the queue is full new questions are turned away instead of waiting for minutes.
"""

import asyncio
import json
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx


class LlmBusy(Exception):
    """The queue is full."""


class LlmError(Exception):
    """The server is unreachable or failed."""


@dataclass(frozen=True)
class Queued:
    """Yielded while waiting: how many requests are ahead (0 = next)."""

    ahead: int


_START = object()


class _Waiter:
    def __init__(self) -> None:
        self.inbox: asyncio.Queue = asyncio.Queue()


class LlmClient:
    def __init__(
        self,
        url: str,
        *,
        model: str = "",
        api_key: str = "",
        timeout_seconds: float = 60,
        max_queue: int = 8,
        temperature: float = 0.2,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._url = url.rstrip("/")
        self._model = model
        self._temperature = temperature
        self._max_queue = max_queue
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=5), headers=headers, transport=transport
        )
        self._busy = False
        self._waiting: deque[_Waiter] = deque()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def healthy(self) -> bool:
        try:
            return (await self._http.get(f"{self._url}/health", timeout=3)).is_success
        except httpx.HTTPError:
            return False

    async def generate(self, messages: list[dict], max_tokens: int) -> AsyncIterator[str | Queued]:
        """Yields Queued(ahead) while waiting for the GPU, then the answer's text, piece by piece."""
        waiter = self._enter()
        try:
            if waiter is not None:
                yield Queued(len(self._waiting) - 1)
                while (msg := await waiter.inbox.get()) is not _START:
                    yield Queued(msg)
            async for piece in self._stream(messages, max_tokens):
                yield piece
        finally:
            if waiter is not None and waiter in self._waiting:  # left (disconnected) while still waiting
                self._waiting.remove(waiter)
                self._announce()
            else:
                self._release()

    def _enter(self) -> _Waiter | None:
        if not self._busy:
            self._busy = True
            return None
        if len(self._waiting) >= self._max_queue:
            raise LlmBusy("queue full")
        waiter = _Waiter()
        self._waiting.append(waiter)
        return waiter

    def _release(self) -> None:
        if self._waiting:
            self._waiting.popleft().inbox.put_nowait(_START)  # hand the GPU straight to the next in line
            self._announce()
        else:
            self._busy = False

    def _announce(self) -> None:
        for i, w in enumerate(self._waiting):
            w.inbox.put_nowait(i)

    async def _stream(self, messages: list[dict], max_tokens: int) -> AsyncIterator[str]:
        body = {
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens,
            "temperature": self._temperature,
            "top_p": 0.9,
        }
        if self._model:
            body["model"] = self._model
        try:
            async with self._http.stream("POST", f"{self._url}/v1/chat/completions", json=body) as res:
                if not res.is_success:
                    raise LlmError(f"LLM returned {res.status_code}")
                # Server-sent events: "data: {json}" lines, ending with "data: [DONE]".
                async for line in res.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if "error" in event:
                        raise LlmError(f"LLM error: {event['error']}")
                    choices = event.get("choices") or [{}]
                    if text := (choices[0].get("delta") or {}).get("content"):
                        yield text
        except httpx.HTTPError as err:
            raise LlmError(f"LLM unreachable: {err!r}") from err
