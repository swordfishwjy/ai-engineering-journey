"""SSE route for the agent, with a scripted model (no network)."""

import json

import pytest
from fastapi.testclient import TestClient

from app.agent import Agent
from app.main import app

from .agent_fakes import ScriptedModel, message, text, tool_use


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    from app.agent import seed

    seed(tmp_path / "orders.db")
    with TestClient(app) as c:
        app.state.settings = app.state.settings.model_copy(update={"orders_db": str(tmp_path / "orders.db")})
        yield c


def sse_events(body: str) -> list[tuple[str, dict]]:
    out = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        out.append((fields["event"], json.loads(fields["data"])))
    return out


def test_agent_chat_streams_tool_steps_and_answer(client):
    app.state.agent = Agent(
        ScriptedModel(
            message(tool_use("t1", "query_order_status", {"order_id": "A-1003"})),
            message(text("Your keyboard is still processing.")),
        ),
        model="m",
    )
    r = client.post("/v1/agent/chat", json={"message": "Where is A-1003?"})
    events = sse_events(r.text)
    assert [name for name, _ in events] == ["tool_call", "tool_result", "answer", "done"]
    assert events[1][1]["ok"] is True and json.loads(events[1][1]["content"])["status"] == "processing"
    assert events[3][1]["steps"] == 2


def test_customer_id_header_scopes_the_data(client):
    app.state.agent = Agent(
        ScriptedModel(message(tool_use("t1", "query_order_status", {"order_id": "A-2001"})), message(text("Not found."))),
        model="m",
    )
    r = client.post("/v1/agent/chat", json={"message": "A-2001?"}, headers={"x-customer-id": "c-42"})
    assert sse_events(r.text)[1][1]["ok"] is False  # c-77's order is invisible to c-42
    assert client.post("/v1/agent/chat", json={"message": "hi"}, headers={"x-customer-id": "admin"}).status_code == 422
