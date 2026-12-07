"""Sunday: a run paused at human_approval survives a server restart (Postgres checkpointer).

Needs `docker compose up -d --wait` (Postgres on 127.0.0.1:5433); skipped otherwise.
"""

import uuid

import httpx
import psycopg
import pytest
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from reviewer.config import get_review_settings
from reviewer.web import create_app

from .test_mcp_server import repo  # noqa: F401
from .test_sandbox import pytestmark as docker_marks
from .test_web import sse, started

URL = get_review_settings().review_db_url


def _db_up() -> bool:
    try:
        psycopg.connect(URL, connect_timeout=2).close()
    except psycopg.OperationalError:
        return False
    return True


pytestmark = [*docker_marks, pytest.mark.skipif(not _db_up(), reason="Postgres down: docker compose up -d --wait")]


async def get(c: httpx.AsyncClient, tid: str) -> list[tuple[str, dict]]:
    return sse((await c.get(f"/runs/{tid}/events")).text)


def client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def test_paused_run_survives_restart(repo):  # noqa: F811
    # Server #1: start a run; it pauses at human_approval.
    async with AsyncPostgresSaver.from_conn_string(URL) as saver:
        await saver.setup()
        async with client(create_app(repo, base="HEAD", checkpointer=saver)) as c:
            tid = (await c.post("/runs", json={"base": "HEAD"})).json()["thread_id"]
            first = await get(c, tid)
            assert first[-1][1]["status"] == "waiting_for_approval"
    # The connection is closed and the app object is gone: that's the "restart".

    # Server #2: a new app, a new connection, an empty `runs` dict. Only Postgres knows the thread.
    async with (
        AsyncPostgresSaver.from_conn_string(URL) as saver,
        client(create_app(repo, base="HEAD", checkpointer=saver)) as c,
    ):
        again = await get(c, tid)  # the page reloads with #t-<tid>
        assert [e for e, _ in again] == ["interrupt", "end"]
        [asked] = [d for e, d in first if e == "interrupt"]
        assert again[0][1] == asked  # the same proposal, read back from Postgres

        assert (await c.post(f"/runs/{tid}/resume", json={"approve": True})).json() == {"queued": True}
        done = await get(c, tid)
        assert started(done) == ["human_approval", "apply_and_test", "report"]
        assert done[-1][1]["status"] == "done"

        unknown = uuid.uuid4().hex[:8]  # valid shape, never started: not resurrected from nowhere
        assert (await c.post(f"/runs/{unknown}/resume", json={"approve": True})).status_code == 404
