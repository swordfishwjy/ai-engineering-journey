import asyncio
import time

import pytest

from app.memory import (
    ChatService,
    Compacted,
    CompactionFailed,
    InMemoryStore,
    MemoryConfig,
    MessageTooLarge,
    OverBudget,
    SqliteStore,
    TokenCounter,
    TurnDone,
)
from app.llm import TextDelta

from .memory_fakes import FakeLLM, FakeSummarizer, msg

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def make_service(*, llm_delay=0.0, sum_delay=0.0, sum_fail=False, refuse=False, store=None, **cfg):
    counter = TokenCounter()  # no client -> exact() falls back to the estimate
    llm = FakeLLM(counter, delay=llm_delay, refuse=refuse)
    summarizer = FakeSummarizer(delay=sum_delay, fail=sum_fail)
    service = ChatService(
        stream=llm,
        summarizer=summarizer,
        store=store or InMemoryStore(),
        counter=counter,
        config=MemoryConfig(**cfg),
    )
    return service, llm, summarizer


async def run(service: ChatService, sid: str, text: str) -> list:
    return [ev async for ev in service.chat(sid, text)]


async def test_long_conversation_stays_bounded():
    service, llm, summarizer = make_service()
    events = []
    for i in range(30):
        events += await run(service, "s1", msg(i))

    s = await service.store.get("s1")
    assert s.compactions >= 2 and summarizer.calls
    assert s.folded + len(s.turns) == 30  # nothing lost: folded or kept
    assert [t.user for t in s.turns] == [msg(i) for i in range(30 - len(s.turns), 30)]  # newest, verbatim
    assert len(s.turns) >= 4
    # every request actually sent stayed under the threshold (small slack: estimates vs usage)
    sizes = [service.counter.messages(r["system"], r["messages"]) for r in llm.requests]
    assert max(sizes) <= 2000 * 1.05
    assert any(isinstance(e, Compacted) and e.mode == "summarized" for e in events)


async def test_system_prompt_never_changes_and_summary_is_in_first_user_message():
    service, llm, _ = make_service()
    for i in range(15):
        await run(service, "s1", msg(i))
    assert len({r["system"] for r in llm.requests}) == 1  # byte-identical -> cacheable prefix
    last = llm.requests[-1]["messages"]
    assert last[0]["role"] == "user"
    assert last[0]["content"][0]["text"].startswith("<conversation_summary")
    assert [m["role"] for m in last] == ["user", "assistant"] * (len(last) // 2) + ["user"]


async def test_same_session_requests_are_serialized_in_order():
    service, llm, _ = make_service(llm_delay=0.01)
    await asyncio.gather(*(run(service, "s1", msg(i)) for i in range(10)))
    s = await service.store.get("s1")
    assert llm.peak == 1  # never two model calls for one session at once
    assert s.folded + len(s.turns) == 10
    assert [t.user for t in s.turns] == [msg(i) for i in range(10 - len(s.turns), 10)]


async def test_different_sessions_run_in_parallel():
    service, llm, _ = make_service(llm_delay=0.2)
    t0 = time.perf_counter()
    await asyncio.gather(*(run(service, f"s{i}", "hi") for i in range(10)))
    assert time.perf_counter() - t0 < 0.6  # ~0.2s, not 10 x 0.2s
    assert llm.peak == 10


async def test_summarizer_failure_loses_nothing_then_sliding_window_kicks_in():
    service, llm, _ = make_service(sum_fail=True)
    events = []
    for i in range(30):
        events += await run(service, "s1", msg(i))
    s = await service.store.get("s1")
    assert any(isinstance(e, CompactionFailed) for e in events)
    assert s.folded == 0 and s.dropped > 0  # fallback dropped old turns
    assert s.dropped + len(s.turns) == 30
    sizes = [service.counter.messages(r["system"], r["messages"]) for r in llm.requests]
    assert max(sizes) <= service.cfg.hard_limit * 1.05  # bounded by the hard limit


async def test_background_compaction_does_not_block_and_keeps_new_turns():
    service, llm, summarizer = make_service(background=True, sum_delay=0.3)
    for i in range(12):
        await run(service, "s1", msg(i))
    assert service._tasks, "a background compaction should be running"

    t0 = time.perf_counter()
    for i in range(12, 14):  # chat WHILE the summarizer is still working
        await run(service, "s1", msg(i))
    assert time.perf_counter() - t0 < 0.2  # did not wait for the 0.3s summary

    await service.drain()
    s = await service.store.get("s1")
    assert s.compactions == 1 and s.folded > 0
    assert s.folded + len(s.turns) == 14
    assert [t.user for t in s.turns][-2:] == [msg(12), msg(13)]  # appended during compaction: kept


async def test_refusal_is_billed_but_not_stored():
    service, _, _ = make_service(refuse=True)
    events = await run(service, "s1", "something")
    done = events[-1]
    assert isinstance(done, TurnDone) and done.stop_reason == "refusal"
    s = await service.store.get("s1")
    assert s.turns == [] and s.usage["chat"].calls == 1


async def test_client_disconnect_stores_nothing_and_releases_lock():
    service, _, _ = make_service()
    gen = service.chat("s1", "first")
    first = await anext(gen)
    assert isinstance(first, TextDelta)
    await gen.aclose()  # what Starlette does when the client goes away

    s = await service.store.get("s1")
    assert s is None or s.turns == []
    await asyncio.wait_for(run(service, "s1", "second"), timeout=1)  # lock was released
    assert [t.user for t in (await service.store.get("s1")).turns] == ["second"]


async def test_cost_is_tracked_per_purpose():
    service, _, _ = make_service()
    for i in range(15):
        await run(service, "s1", msg(i))
    state = await service.state("s1")
    assert state["usage"]["chat"]["calls"] == 15
    assert state["usage"]["summarizer"]["calls"] >= 1
    assert state["total_cost_usd"] > 0


async def test_sqlite_store_roundtrip(tmp_path):
    store = SqliteStore(str(tmp_path / "sessions.db"))
    service, _, _ = make_service(store=store)
    for i in range(15):
        await run(service, "s1", msg(i))
    s = await store.get("s1")
    assert s.compactions >= 1 and s.summary
    assert s.usage["chat"].calls == 15
    await store.delete("s1")
    assert await store.get("s1") is None


async def test_nothing_to_fold_reports_over_budget_not_failure():
    service, llm, summarizer = make_service(threshold=300, message_ratio=2.0)
    events = await run(service, "s1", "word " * 300)  # the first message alone is over the threshold
    assert not summarizer.calls and not any(isinstance(e, CompactionFailed) for e in events)
    [over] = [e for e in events if isinstance(e, OverBudget)]
    assert over.tokens > 300 and over.message_tokens > 300
    assert isinstance(events[-1], TurnDone) and len(llm.requests) == 1  # sent anyway


async def test_oversized_message_is_rejected_before_any_call():
    service, llm, _ = make_service()  # threshold 2000 -> message limit 1000
    with pytest.raises(MessageTooLarge) as exc:
        await run(service, "s1", "word " * 2000)
    assert exc.value.limit == 1000 and not llm.requests
    assert await service.store.get("s1") is None
