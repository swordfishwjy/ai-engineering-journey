"""The live UI's HTTP contract, end to end, on the REAL graph with a fake LLM ($0)."""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from reviewer.llm_nodes import FakeLLM
from reviewer.web import create_app

from .test_mcp_server import repo  # noqa: F401  (fixture: a temp repo with Greeter.hello changed)
from .test_sandbox import pytestmark as docker_marks


@pytest.fixture
def client(repo):  # noqa: F811
    return TestClient(create_app(repo, base="HEAD"))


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
    g = client.get("/graph").json()
    assert g["nodes"][:3] == ["ingest", "parse_ast", "static_check"] and "triage" in g["nodes"]
    assert (g["llm"], g["base"]) == ("fake", "HEAD")


@docker_marks[1]
def test_full_run_with_reject_then_approve(client):
    tid = client.post("/runs", json={"base": "HEAD"}).json()["thread_id"]

    first = stream(client, tid)
    assert started(first)[:2] == ["ingest", "parse_ast"]
    assert {"static_check", "security_scan", "triage", "logic_review", "aggregate", "propose_fix"} <= set(started(first))
    assert {d["id"] for e, d in first if e == "task_start"} == {d["id"] for e, d in first if e == "task_end"}
    assert any(e == "custom" and "Greeter.hello" in d["msg"] for e, d in first)  # get_stream_writer()
    [interrupt] = [d for e, d in first if e == "interrupt"]
    assert interrupt[0]["value"]["blocking"][0]["file"] == "pkg/app.py"
    assert first[-1] == ("end", {"status": "waiting_for_approval", "outcome": None, "report": None})

    again = stream(client, tid)  # a reload / EventSource reconnect: re-sends the question, runs nothing
    assert [e for e, _ in again] == ["interrupt", "end"] and again[0][1] == interrupt
    assert again[-1][1]["status"] == "waiting_for_approval"

    client.post(f"/runs/{tid}/resume", json={"approve": False, "feedback": "try again"})
    assert started(stream(client, tid)) == ["human_approval", "propose_fix", "human_approval"]  # re-runs from its start

    client.post(f"/runs/{tid}/resume", json={"approve": True})
    third = stream(client, tid)
    assert started(third) == ["human_approval", "apply_and_test", "report"]
    assert third[-1][1]["status"] == "done"
    assert "patch v2: no tests to run" in third[-1][1]["report"]  # the temp repo has no tests: pytest exit 5


def test_guards(client):
    assert client.post("/runs", json={"base": "--output=/tmp/x"}).status_code == 422  # git option injection
    assert client.post("/runs/nope/resume", json={"approve": True}).status_code == 422  # not a thread id
    assert client.post("/runs/0123abcd/resume", json={"approve": True}).status_code == 404  # unknown thread


class SlowLLM(FakeLLM):
    async def parse(self, **kw):
        await asyncio.sleep(0.5)
        return await super().parse(**kw)


@pytest.mark.anyio
async def test_one_stream_per_run(repo):  # noqa: F811
    """Two concurrent GETs on one run: the second must NOT start a second execution of the graph."""
    app = create_app(repo, SlowLLM(), "slow-fake")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        tid = (await c.post("/runs", json={"base": "HEAD"})).json()["thread_id"]
        first = asyncio.create_task(c.get(f"/runs/{tid}/events"))
        await asyncio.sleep(0.2)  # the first stream is now mid-run (inside the slow LLM call)
        assert sse((await c.get(f"/runs/{tid}/events")).text) == [("end", {"status": "already streaming"})]
        assert sse((await first).text)[-1][1]["status"] == "waiting_for_approval"
        assert started(sse((await c.get(f"/runs/{tid}/events")).text)) == []  # guard released afterwards
