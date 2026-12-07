"""Ex3: a live UI for the review graph. FastAPI + SSE + one static HTML page (no build step, no LLM: $0).

    uv run python -m reviewer.web          # → http://127.0.0.1:8004

    browser ── POST /runs {base, fake_blocking, ...} ─────────→ {thread_id}            (queues the input)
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
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from .graph import build

STATIC = Path(__file__).parent / "static"
MODES = ["tasks", "updates", "custom"]
CLIP = 4000  # chars per string in an event: the UI inspects, it doesn't need a 200 KB diff


class StartRun(BaseModel):
    base: str = Field("HEAD~1", pattern=r"^[^-]")  # a leading "-" would be a git option (argument injection)
    fake_blocking: bool = True  # stub security_scan reports a blocking finding → fix → approval
    fail_tests: bool = False
    delay: float = Field(0.6, ge=0, le=5)  # stub "work" per node, so you can watch it run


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


def create_app(root: Path) -> FastAPI:
    app = FastAPI(title="review-ui")
    saver = InMemorySaver()  # one checkpointer, many threads (Sunday: AsyncPostgresSaver)
    runs: dict[str, Run] = {}

    def cfg(tid: str) -> dict:
        return {"configurable": {"thread_id": tid}, "recursion_limit": 40}

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/graph")
    async def graph_shape() -> dict:
        g = build(root).get_graph()
        return {"nodes": [n for n in g.nodes if not n.startswith("__")], "mermaid": g.draw_mermaid()}

    @app.post("/runs")
    async def start(body: StartRun) -> dict:
        tid = uuid.uuid4().hex[:8]
        graph = build(root, fake_blocking=body.fake_blocking, fail_tests=body.fail_tests, delay=body.delay, checkpointer=saver)
        runs[tid] = Run(graph, {"base": body.base})
        return {"thread_id": tid}

    @app.post("/runs/{tid}/resume")
    async def resume(tid: str, body: Resume) -> dict:
        run = runs.get(tid) or _404(tid)
        if not (await run.graph.aget_state(cfg(tid))).interrupts:
            raise HTTPException(409, "this run is not waiting for approval")
        run.pending = Command(resume=body.model_dump())
        return {"queued": True}

    @app.get("/runs/{tid}/events", response_class=EventSourceResponse)
    async def events(tid: str) -> AsyncIterable[ServerSentEvent]:
        run = runs.get(tid)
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
            elif state.next and not state.interrupts:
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


def main() -> None:
    import subprocess

    import uvicorn

    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout
    print("review UI → http://127.0.0.1:8004")
    uvicorn.run(create_app(Path(root.strip())), host="127.0.0.1", port=8004, log_level="warning")  # localhost only


if __name__ == "__main__":
    main()
