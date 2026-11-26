"""The agent through the REAL SDK against a mocked HTTP transport: checks the JSON on the wire."""

import json

import anthropic
import httpx2
import pytest

from app.agent import Agent, AgentDone, Answer

from .agent_fakes import make_ctx, text, thinking, tool_use

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def body(*blocks, stop_reason):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": list(blocks),
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 500, "output_tokens": 80, "output_tokens_details": {"thinking_tokens": 20}},
    }


async def test_wire_format_of_a_parallel_tool_round_trip(tmp_path):
    replies = [
        body(
            thinking(),
            tool_use("toolu_a", "query_order_status", {"order_id": "A-1001"}),
            tool_use("toolu_b", "search_policy_docs", {"keyword": "opened electronics"}),
            stop_reason="tool_use",
        ),
        body(text("Your headphones qualify for a full refund."), stop_reason="end_turn"),
    ]
    sent: list[dict] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(req.content))
        return httpx2.Response(200, json=replies[len(sent) - 1])

    client = anthropic.AsyncAnthropic(
        api_key="test", max_retries=0, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    )
    events = [ev async for ev in Agent(client.messages.create, model="claude-haiku-5-5").run("q", make_ctx(tmp_path))]

    first, second = sent
    assert {t["name"] for t in first["tools"]} == {"query_order_status", "calculate_refund", "search_policy_docs"}
    assert all(t["strict"] is True for t in first["tools"])
    assert first["cache_control"] == {"type": "ephemeral"}

    assistant, results = second["messages"][1], second["messages"][2]
    # thinking block round-trips byte-for-byte (signature included), before the tool_use blocks
    assert assistant["content"][0] == {"type": "thinking", "thinking": "Let me look that up.", "signature": "sig-abc123"}
    assert [b["type"] for b in assistant["content"]] == ["thinking", "tool_use", "tool_use"]
    assert [b["tool_use_id"] for b in results["content"]] == ["toolu_a", "toolu_b"]
    assert all(b["type"] == "tool_result" and b["is_error"] is False for b in results["content"])

    answer, done = events[-2:]
    assert isinstance(answer, Answer) and "full refund" in answer.text
    assert isinstance(done, AgentDone) and done.usage.thinking == 40 and done.usage.calls == 2
