"""The live UI's HTTP contract, end to end: start → stream → interrupt → reject → stream → approve → done. $0."""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from reviewer.web import create_app

from .test_mcp_server import repo  # noqa: F401  (fixture: a temp repo with Greeter.hello changed)


@pytest.fixture
def client(repo):  # noqa: F811
    return TestClient(create_app(repo))


def sse(text: str) -> list[tuple[str, dict]]:
    """Parse an SSE body: blocks separated by blank lines, `event:` + `data:` lines."""
    out = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in fields:
            out.append((fields["event"], json.loads(fields["data"])))
    return out


def stream(client, tid) -> list[tuple[str, dict]]:
    r = client.get(f"/runs/{tid}/events")
    assert r.headers["content-type"].startswith("text/event-stream")
    return sse(r.text)


def started(events) -> list[str]:
    return [d["name"] for e, d in events if e == "task_start"]


def test_page_and_graph_shape(client):
    assert "EventSource" in client.get("/").text
    nodes = client.get("/graph").json()["nodes"]
    assert nodes[0] == "ingest" and "human_approval" in nodes and "__start__" not in nodes


def test_full_run_with_reject_then_approve(client):
    tid = client.post("/runs", json={"base": "HEAD", "fake_blocking": True, "delay": 0}).json()["thread_id"]

    first = stream(client, tid)
    assert started(first)[:2] == ["ingest", "parse_ast"]
    assert {"static_check", "security_scan", "logic_review", "aggregate", "propose_fix"} <= set(started(first))
    ends = {d["id"] for e, d in first if e == "task_end"}
    assert {d["id"] for e, d in first if e == "task_start"} == ends  # every start has its end
    assert any(e == "custom" and "Greeter.hello" in d["msg"] for e, d in first)  # get_stream_writer()
    [interrupt] = [d for e, d in first if e == "interrupt"]
    assert "pkg/app.py" in interrupt[0]["value"]["patch"]
    assert first[-1] == ("end", {"status": "waiting_for_approval", "outcome": None, "report": None})

    assert stream(client, tid)[-1][1]["status"] == "nothing queued"  # an EventSource reconnect can't re-run

    assert client.post(f"/runs/{tid}/resume", json={"approve": False, "feedback": "use a named param"}).json()
    second = stream(client, tid)
    assert started(second) == ["human_approval", "propose_fix", "human_approval"]  # re-runs from its start
    [interrupt] = [d for e, d in second if e == "interrupt"]
    assert "use a named param" in interrupt[0]["value"]["patch"]

    client.post(f"/runs/{tid}/resume", json={"approve": True})
    third = stream(client, tid)
    assert started(third) == ["human_approval", "apply_and_test", "report"]
    assert third[-1][1]["status"] == "done"
    assert "patch v2: tests pass" in third[-1][1]["report"]


def test_guards(client):
    assert client.post("/runs", json={"base": "--output=/tmp/x"}).status_code == 422  # git option injection
    tid = client.post("/runs", json={"base": "HEAD", "fake_blocking": False, "delay": 0}).json()["thread_id"]
    assert stream(client, tid)[-1][1]["status"] == "done"  # no blocking finding → straight to report
    assert client.post(f"/runs/{tid}/resume", json={"approve": True}).status_code == 409
    assert client.post("/runs/nope/resume", json={"approve": True}).status_code == 404


@pytest.mark.anyio
async def test_one_stream_per_run(repo):  # noqa: F811
    """Two concurrent GETs on one run: the second must NOT start a second execution of the graph."""
    app = create_app(repo)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        tid = (await c.post("/runs", json={"base": "HEAD", "delay": 0.3})).json()["thread_id"]
        first = asyncio.create_task(c.get(f"/runs/{tid}/events"))
        await asyncio.sleep(0.1)  # the first stream is now mid-run
        second = sse((await c.get(f"/runs/{tid}/events")).text)
        assert second == [("end", {"status": "already streaming"})]
        assert sse((await first).text)[-1][1]["status"] == "waiting_for_approval"
        assert started(sse((await c.get(f"/runs/{tid}/events")).text)) == []  # guard released afterwards
