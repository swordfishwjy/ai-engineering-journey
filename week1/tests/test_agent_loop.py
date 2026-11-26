"""The while loop, driven by a scripted model: message shapes, parallel calls, recovery, limits."""

import json

import pytest

from app.agent import Agent, AgentDone, Answer, ToolCall, ToolResult

from .agent_fakes import ScriptedModel, make_ctx, message, text, thinking, tool_use

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def run(agent: Agent, ctx, question: str = "q") -> list:
    return [ev async for ev in agent.run(question, ctx)]


async def test_single_tool_call_round_trip(tmp_path):
    first = message(text("Let me check."), tool_use("toolu_1", "query_order_status", {"order_id": "A-1002"}))
    model = ScriptedModel(first, message(text("A-1002 has shipped via FedEx.")))
    events = await run(Agent(model, model="m"), make_ctx(tmp_path), "Where is A-1002?")

    assert [type(e) for e in events] == [ToolCall, ToolResult, Answer, AgentDone]
    assert events[2].text == "A-1002 has shipped via FedEx."
    assert events[3].steps == 2 and events[3].tool_calls == 1 and events[3].stop_reason == "end_turn"

    msgs = model.requests[1]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[1]["content"] is first.content  # assistant turn echoed unchanged
    [block] = msgs[2]["content"]
    assert block["type"] == "tool_result" and block["tool_use_id"] == "toolu_1" and block["is_error"] is False
    assert json.loads(block["content"])["status"] == "shipped"


async def test_parallel_tool_calls_share_one_step_and_one_result_message(tmp_path):
    model = ScriptedModel(
        message(
            tool_use("toolu_a", "query_order_status", {"order_id": "A-1001"}),
            tool_use("toolu_b", "query_order_status", {"order_id": "A-1003"}),
        ),
        message(text("A-1001 delivered; A-1003 still processing.")),
    )
    events = await run(Agent(model, model="m"), make_ctx(tmp_path))
    calls = [e for e in events if isinstance(e, ToolCall)]
    assert [c.step for c in calls] == [1, 1]  # requested together

    results = model.requests[1]["messages"][2]["content"]
    assert [r["tool_use_id"] for r in results] == ["toolu_a", "toolu_b"]  # one message, every result
    assert len(model.requests[1]["messages"]) == 3


async def test_chained_calls_order_then_refund(tmp_path):
    model = ScriptedModel(
        message(tool_use("t1", "query_order_status", {"order_id": "A-1004"})),
        message(tool_use("t2", "calculate_refund", {"amount": 450.0, "days_since_purchase": 42})),
        message(text("You can get $225.00 back (50%, day 42).")),
    )
    events = await run(Agent(model, model="m"), make_ctx(tmp_path))
    done = events[-1]
    assert done.steps == 3 and done.tool_calls == 2
    refund = json.loads(model.requests[2]["messages"][-1]["content"][0]["content"])
    assert refund["refund_amount"] == 225.0


async def test_bad_arguments_are_returned_as_errors_and_the_model_recovers(tmp_path):
    model = ScriptedModel(
        message(tool_use("t1", "query_order_status", {"order_id": "order 1002"})),
        message(tool_use("t2", "query_order_status", {"order_id": "A-1002"})),
        message(text("It shipped.")),
    )
    events = await run(Agent(model, model="m"), make_ctx(tmp_path))
    results = [e.result for e in events if isinstance(e, ToolResult)]
    assert [r.ok for r in results] == [False, True]
    first_result = model.requests[1]["messages"][2]["content"][0]
    assert first_result["is_error"] is True and "pattern" in first_result["content"]


async def test_thinking_blocks_are_sent_back_unmodified(tmp_path):
    first = message(thinking(), tool_use("t1", "search_policy_docs", {"keyword": "refund"}))
    model = ScriptedModel(first, message(text("Refunds take 5 business days.")))
    await run(Agent(model, model="m"), make_ctx(tmp_path))
    echoed = model.requests[1]["messages"][1]["content"]
    assert echoed[0].type == "thinking" and echoed[0].signature == "sig-abc123"


async def test_max_steps_forces_a_text_answer(tmp_path):
    looping = [message(tool_use(f"t{i}", "search_policy_docs", {"keyword": "refund"})) for i in range(2)]
    model = ScriptedModel(*looping, message(text("Here is what I found so far.")))
    events = await run(Agent(model, model="m", max_steps=3), make_ctx(tmp_path))

    assert "tool_choice" not in model.requests[0] and "tool_choice" not in model.requests[1]
    assert model.requests[2]["tool_choice"] == {"type": "none"}
    done = events[-1]
    assert done.forced_final and done.steps == 3 and events[-2].text.startswith("Here is")


async def test_hard_stop_even_if_the_model_ignores_tool_choice(tmp_path):
    # A broken API/proxy that keeps returning tool_use on the last step must not loop forever.
    stubborn = [message(text("Checking."), tool_use(f"t{i}", "search_policy_docs", {"keyword": "refund"})) for i in range(5)]
    model = ScriptedModel(*stubborn)
    events = await run(Agent(model, model="m", max_steps=2), make_ctx(tmp_path))

    assert len(model.requests) == 2  # stopped at max_steps; 3 scripted replies left unused
    assert sum(isinstance(e, ToolCall) for e in events) == 1  # the last step's tool_use is NOT executed
    done = events[-1]
    assert done.forced_final and done.stop_reason == "tool_use" and done.steps == 2
    assert events[-2].text == "Checking."  # whatever text the last reply had


async def test_prefix_is_stable_across_steps(tmp_path):
    model = ScriptedModel(message(tool_use("t1", "search_policy_docs", {"keyword": "refund"})), message(text("ok")))
    await run(Agent(model, model="m"), make_ctx(tmp_path))
    a, b = model.requests
    assert a["system"] == b["system"] and a["tools"] == b["tools"]  # same bytes -> prompt cache hits
    assert a["cache_control"] == {"type": "ephemeral"}


async def test_refusal_and_usage_accounting(tmp_path):
    model = ScriptedModel(message(stop_reason="refusal"))
    events = await run(Agent(model, model="m"), make_ctx(tmp_path))
    assert events[-2].text.startswith("Sorry") and events[-1].stop_reason == "refusal"
    assert events[-1].usage.calls == 1 and events[-1].usage.cost_usd > 0
