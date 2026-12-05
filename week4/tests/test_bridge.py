"""The bridge's translation layer with a FAKE Anthropic client ($0): MCP tools → API tools,
tool_use → call_tool, CallToolResult → tool_result (is_error included)."""

import json
from types import SimpleNamespace as NS

import pytest
from mcp import Client

from reviewer.bridge import ask
from reviewer.mcp_server import make_server

from .test_mcp_server import repo  # noqa: F401  (fixture)

pytestmark = pytest.mark.anyio


def reply(stop, *content):
    return NS(stop_reason=stop, content=list(content), usage=NS(input_tokens=1, output_tokens=1))


def tool_use(id, name, input):
    return NS(type="tool_use", id=id, name=name, input=input)


class FakeClaude:
    """Plays back scripted replies; records every request."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []
        self.messages = self

    async def create(self, **kw):
        self.requests.append({**kw, "messages": list(kw["messages"])})  # snapshot: react() appends later
        return self.replies.pop(0)


async def test_tools_and_results_cross_the_bridge(repo):  # noqa: F811
    fake = FakeClaude(
        reply("tool_use", tool_use("t1", "changed_functions", {"base": "HEAD"}), tool_use("t2", "git_diff", {"base": "-x"})),
        reply("end_turn", NS(type="text", text="Greeter.hello changed (pkg/app.py:3).")),
    )
    async with Client(make_server(repo)) as mcp:
        answer = await ask(fake, "fake-model", "what changed?", mcp)

    assert answer == "Greeter.hello changed (pkg/app.py:3)."
    first, second = fake.requests
    assert {t["name"] for t in first["tools"]} == {"git_diff", "changed_functions"}
    assert "strict" not in first["tools"][0]

    ok, bad = second["messages"][-1]["content"]  # the user turn holding both tool_results, in order
    assert (ok["tool_use_id"], ok["is_error"]) == ("t1", False)
    assert json.loads(ok["content"])["functions"][0]["name"] == "Greeter.hello"  # compact JSON, not 1 block per item
    assert (bad["tool_use_id"], bad["is_error"]) == ("t2", True)
    assert "not an option" in bad["content"]
