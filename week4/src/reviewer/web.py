"""Ex3: a live UI for the review graph. FastAPI + SSE + one static HTML page (no build step).

    uv run python -m reviewer.web                                   # this repo, fake LLM ($0) → http://127.0.0.1:8004
    uv run python -m reviewer.web --real                            # Haiku (Week 3's cached, metered client)
    uv run python -m reviewer.web --repo .cache/cases/pr1311 --base <fix sha> --real   # an eval case (evaluate prepare)
    uv run python -m reviewer.web --memory                          # no Postgres: InMemorySaver, lost on restart

Checkpoints live in Postgres (`docker compose up -d --wait`), so a run paused at human_approval survives a
server restart: the page keeps its thread id in the URL (#t-<id>), and a GET on an unknown id rebuilds the
run from its checkpoint and re-sends the pending approval.

    browser ── POST /runs {base} ───────────────────────────→ {thread_id}            (queues the input)
            ── GET  /runs/{id}/events  (EventSource) ────────→ graph.astream(input, thread, ["tasks","updates","custom"], v2)
            ◄─ SSE: task_start · task_end · custom · interrupt · end
            ── POST /runs/{id}/resume {approve, feedback} ──→ queues Command(resume=...)
            ── GET  /runs/{id}/events  again ───────────────→ the same thread continues from its checkpoint

Why POST + GET instead of one call: EventSource can only GET, and it auto-reconnects when a stream ends.
So POSTs change state, GETs only stream, the page closes the EventSource on `end`, and a GET with nothing
queued just sends `end` (a reconnect can't start a second run).
"""

import time
import uuid
from collections.abc import AsyncIterable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException
from fastapi import Path as Path_
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from .graph import build

STATIC = Path(__file__).parent / "static"
MODES = ["tasks", "updates", "custom"]
CLIP = 4000  # chars per string in an event: the UI inspects, it doesn't need a 200 KB diff


class StartRun(BaseModel):
    base: str = Field("HEAD~1", pattern=r"^[^-]")  # a leading "-" would be a git option (argument injection)


class Resume(BaseModel):
    approve: bool
    feedback: str = ""


@dataclass
class Run:
    graph: Any
    pending: dict | Command | None  # the next input to stream; None = nothing queued
    streaming: bool = False  # one stream per thread: two would run the same graph twice, concurrently


def clip(o: Any) -> Any:
    o = jsonable_encoder(o)  # Interrupt (a dataclass), tuples, pydantic → plain JSON types
    if isinstance(o, str):
        return o if len(o) <= CLIP else o[:CLIP] + f"\n… ({len(o) - CLIP} more chars)"
    if isinstance(o, dict):
        return {k: clip(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clip(v) for v in o]
    return o


def to_sse(part: dict) -> ServerSentEvent | None:
    """One v2 stream part → one SSE event. `part` = {"type", "ns", "data"}."""
    kind, d = part["type"], part["data"]
    if kind == "tasks" and "input" in d:  # a node STARTED: the only mode that tells you this
        data = {"id": d["id"], "name": d["name"], "input": d["input"], "triggers": d["triggers"], "t": time.time()}
        return ServerSentEvent(event="task_start", data=clip(data))
    if kind == "tasks":  # a node FINISHED: result == the `updates` payload, so `updates` is skipped below
        error = repr(d["error"]) if d["error"] else None
        data = {"id": d["id"], "name": d["name"], "result": d["result"], "error": error, "t": time.time()}
        return ServerSentEvent(event="task_end", data=clip(data))
    if kind == "updates" and "__interrupt__" in d:
        return ServerSentEvent(event="interrupt", data=clip([{"id": i.id, "value": i.value} for i in d["__interrupt__"]]))
    if kind == "custom":  # get_stream_writer() inside a node
        return ServerSentEvent(event="custom", data=clip({**d, "t": time.time()}))
    return None


TID = r"^[0-9a-f]{8}$"  # what start() issues; anything else is rejected before it reaches the checkpointer


def create_app(
    root: Path, llm=None, model: str = "fake", base: str = "HEAD~1", checkpointer: BaseCheckpointSaver | None = None
) -> FastAPI:
    if llm is None:
        from .llm_nodes import FakeLLM

        llm, model = FakeLLM(), "fake"
    app = FastAPI(title="review-ui")
    saver = checkpointer or InMemorySaver()  # one checkpointer, many threads (main() passes AsyncPostgresSaver)
    runs: dict[str, Run] = {}  # in memory: after a restart, get_run() rebuilds entries from the checkpointer

    def cfg(tid: str) -> dict:
        return {"configurable": {"thread_id": tid}, "recursion_limit": 60}

    async def get_run(tid: str) -> Run | None:
        if tid in runs:
            return runs[tid]
        if await saver.aget_tuple(cfg(tid)) is None:  # never started here (or another DB)
            return None
        # A thread from before a restart: the graph object is rebuilt, its state comes from the checkpoint.
        return runs.setdefault(tid, Run(build(root, llm, model=model, checkpointer=saver), None))

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/graph")
    async def graph_shape() -> dict:
        g = build(root, llm, model=model).get_graph()
        nodes = [n for n in g.nodes if not n.startswith("__")]
        return {"nodes": nodes, "mermaid": g.draw_mermaid(), "repo": root.name, "llm": model, "base": base}

    @app.post("/runs")
    async def start(body: StartRun) -> dict:
        tid = uuid.uuid4().hex[:8]
        graph = build(root, llm, model=model, checkpointer=saver)
        runs[tid] = Run(graph, {"base": body.base})
        return {"thread_id": tid}

    @app.post("/runs/{tid}/resume")
    async def resume(tid: Annotated[str, Path_(pattern=TID)], body: Resume) -> dict:
        run = await get_run(tid) or _404(tid)
        if not (await run.graph.aget_state(cfg(tid))).interrupts:
            raise HTTPException(409, "this run is not waiting for approval")
        run.pending = Command(resume=body.model_dump())
        return {"queued": True}

    @app.get("/runs/{tid}/events", response_class=EventSourceResponse)
    async def events(tid: Annotated[str, Path_(pattern=TID)]) -> AsyncIterable[ServerSentEvent]:
        run = runs.get(tid) or await get_run(tid)  # dict hit first: no await before the guard in the common case
        if run is None:
            yield ServerSentEvent(event="end", data={"status": "unknown run"})
            return
        if run.streaming:  # a 2nd tab or an early reconnect: without this guard it would see "mid-run"
            yield ServerSentEvent(event="end", data={"status": "already streaming"})  # and run the graph again
            return
        run.streaming = True  # check-and-set with NO await in between: asyncio can't switch requests here
        try:
            state = await run.graph.aget_state(cfg(tid))
            if run.pending is not None:
                inputs, run.pending = run.pending, None
            elif state.interrupts:  # paused (a reload, or a restart): show the question again, run nothing
                yield ServerSentEvent(event="interrupt", data=clip([{"id": i.id, "value": i.value} for i in state.interrupts]))
                yield ServerSentEvent(event="end", data={"status": "waiting_for_approval", "outcome": None, "report": None})
                return
            elif state.next:
                inputs = None  # the stream was cut mid-run (tab closed): continue from the last checkpoint
            else:
                yield ServerSentEvent(event="end", data={"status": "nothing queued"})
                return
            try:
                async for part in run.graph.astream(inputs, cfg(tid), stream_mode=MODES, version="v2"):
                    if (sse := to_sse(part)) is not None:
                        yield sse
            except Exception as e:  # noqa: BLE001  (show it in the page instead of a dead stream)
                yield ServerSentEvent(event="run_error", data={"type": type(e).__name__, "message": str(e)[:CLIP]})
            state = await run.graph.aget_state(cfg(tid))
            status = "waiting_for_approval" if state.interrupts else "done" if not state.next else "stopped"
            yield ServerSentEvent(event="end", data=clip({"status": status, "outcome": state.values.get("outcome"),
                                                          "report": state.values.get("report")}))  # fmt: skip
        finally:
            run.streaming = False  # also on client disconnect (CancelledError), so a reload can continue

    return app


def _404(tid: str):
    raise HTTPException(404, f"no run {tid}")


async def serve(app_args: dict, memory: bool) -> None:
    """Run uvicorn INSIDE this event loop: AsyncPostgresSaver binds to the running loop when it's created."""
    import psycopg
    import uvicorn
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    from .config import get_review_settings

    async def run(checkpointer) -> None:
        app = create_app(**app_args, checkpointer=checkpointer)
        config = uvicorn.Config(app, host="127.0.0.1", port=8004, log_level="warning")  # localhost only
        await uvicorn.Server(config).serve()

    if memory:
        print("checkpoints: in memory (lost on restart)")
        return await run(None)
    url = get_review_settings().review_db_url
    try:
        async with AsyncPostgresSaver.from_conn_string(url) as saver:
            await saver.setup()  # idempotent: creates/migrates the checkpoint tables
            print(f"checkpoints: Postgres {url.rsplit('@', 1)[-1]}")  # host/db only, never the password
            await run(saver)
    except psycopg.OperationalError as e:  # DB down / wrong port / bad credentials
        raise SystemExit(f"Postgres unreachable ({e}).\nStart it: docker compose up -d --wait   (or run with --memory)") from e


def main() -> None:
    import argparse
    import asyncio
    import subprocess

    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, help="git checkout to review (default: this repo)")
    p.add_argument("--base", default="HEAD~1", help="default `diff against` shown in the page")
    p.add_argument("--real", action="store_true", help="call Claude (default: fake LLM, $0)")
    p.add_argument("--model", help="default: agent_model from settings (Haiku)")
    p.add_argument("--memory", action="store_true", help="InMemorySaver instead of Postgres")
    a = p.parse_args()
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True, cwd=a.repo)
    llm = model = None
    if a.real:
        from agents.config import get_settings
        from agents.llm import Claude

        s = get_settings()
        llm, model = Claude(s), a.model or s.agent_model
    print(f"review UI → http://127.0.0.1:8004  (LLM: {model or 'fake'})")
    app_args = {"root": Path(top.stdout.strip()), "llm": llm, "model": model or "fake", "base": a.base}
    try:
        asyncio.run(serve(app_args, a.memory))
    finally:
        if llm:
            print("tokens:\n" + llm.meter.report())


if __name__ == "__main__":
    main()
