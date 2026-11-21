"""HTTP layer: SSE event names + session endpoints, with the fake service (no network)."""

import json

import pytest
from fastapi.testclient import TestClient

from app.main import app

from .memory_fakes import msg
from .test_memory_service import make_service


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    with TestClient(app) as c:  # runs lifespan (builds the real service; never called)
        app.state.chat, _, _ = make_service()  # swap in the fake-backed service
        yield c


def sse_events(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        out.append((fields.get("event"), json.loads(fields["data"])))
    return out


def test_chat_streams_and_compacts(client):
    names = []
    for i in range(12):
        r = client.post("/v1/sessions/abc/chat", json={"message": msg(i)})
        assert r.headers["content-type"].startswith("text/event-stream")
        names += [name for name, _ in sse_events(r.text)]
    assert "delta" in names and "done" in names and "compacted" in names

    state = client.get("/v1/sessions/abc").json()
    assert state["turns_folded"] > 0 and state["summary"]

    assert client.delete("/v1/sessions/abc").status_code == 204
    assert client.get("/v1/sessions/abc").status_code == 404


def test_rejects_bad_session_id_and_empty_message(client):
    assert client.post("/v1/sessions/bad id!/chat", json={"message": "hi"}).status_code == 422
    assert client.post("/v1/sessions/abc/chat", json={"message": ""}).status_code == 422


def test_oversized_message_is_413_before_streaming(client):
    r = client.post("/v1/sessions/abc/chat", json={"message": "word " * 2000})  # 10K chars, ~2.6K tokens
    assert r.status_code == 413 and "the limit is 1000" in r.json()["detail"]
    assert client.get("/v1/sessions/abc").status_code == 404  # nothing stored
