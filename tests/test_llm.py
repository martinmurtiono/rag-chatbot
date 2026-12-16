import asyncio

import pytest

from rag_chatbot.llm import LlmBusy, LlmClient, LlmError, Queued

MSG = [{"role": "user", "content": "hi"}]


async def collect(gen):
    return [x async for x in gen]


@pytest.mark.anyio
async def test_streams_text(fake_llm):
    llm = LlmClient("http://llm", transport=fake_llm.transport())
    out = await collect(llm.generate(MSG, 100))
    assert "".join(out) == fake_llm.reply
    assert fake_llm.requests[0]["stream"] is True


@pytest.mark.anyio
async def test_one_at_a_time_with_queue_positions_and_busy_beyond_the_queue(fake_llm):
    fake_llm.delay = 0.2
    llm = LlmClient("http://llm", transport=fake_llm.transport(), max_queue=1)
    first = asyncio.create_task(collect(llm.generate(MSG, 100)))
    await asyncio.sleep(0.05)
    second = asyncio.create_task(collect(llm.generate(MSG, 100)))
    await asyncio.sleep(0.05)
    with pytest.raises(LlmBusy):
        await collect(llm.generate(MSG, 100))
    a, b = await first, await second
    assert not any(isinstance(x, Queued) for x in a)
    assert b[0] == Queued(0)
    assert "".join(x for x in b if isinstance(x, str)) == fake_llm.reply
    # The slot is free again.
    assert "".join(await collect(llm.generate(MSG, 100))) == fake_llm.reply


@pytest.mark.anyio
async def test_leaving_the_queue_frees_the_place(fake_llm):
    fake_llm.delay = 0.3
    llm = LlmClient("http://llm", transport=fake_llm.transport(), max_queue=1)
    first = asyncio.create_task(collect(llm.generate(MSG, 100)))
    await asyncio.sleep(0.05)
    waiting = asyncio.create_task(collect(llm.generate(MSG, 100)))
    await asyncio.sleep(0.05)
    waiting.cancel()
    await asyncio.sleep(0.01)
    third = asyncio.create_task(collect(llm.generate(MSG, 100)))  # not busy: the cancelled one left
    await first
    assert "".join(x for x in await third if isinstance(x, str)) == fake_llm.reply


@pytest.mark.anyio
async def test_unreachable_server_is_an_llm_error(fake_llm):
    fake_llm.down = True
    llm = LlmClient("http://llm", transport=fake_llm.transport())
    with pytest.raises(LlmError):
        await collect(llm.generate(MSG, 100))
    assert not await llm.healthy()
    fake_llm.down = False
    assert "".join(await collect(llm.generate(MSG, 100))) == fake_llm.reply  # the slot was released
