import logging
from collections.abc import AsyncIterable
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Literal
from pathlib import Path as FilePath

import anthropic
from fastapi import Depends, FastAPI, Header, HTTPException, Path, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from .agent import AgentDone, Answer, ToolCall, ToolResult, build_agent, make_context
from .config import get_settings
from .llm import RETRYABLE, Done, Fault, TextDelta, make_client, stream_chat
from .memory import Compacted, CompactionFailed, MessageTooLarge, OverBudget, TurnDone, build_chat_service

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.client = make_client(settings)
    app.state.chat = build_chat_service(settings, app.state.client)
    app.state.agent = build_agent(settings, app.state.client)
    if not FilePath(settings.orders_db).exists():
        log.warning("%s missing: run `uv run python -m app.agent` to seed demo orders", settings.orders_db)
    yield
    await app.state.chat.drain()  # let background compactions finish before closing the client
    await app.state.client.close()


app = FastAPI(lifespan=lifespan)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    system: str | None = None
    max_tokens: int = Field(default=4096, ge=1, le=64000)


def error_event(err: anthropic.APIError) -> ServerSentEvent:
    retryable = isinstance(err, RETRYABLE)
    return ServerSentEvent(
        event="error",
        data={
            "type": type(err).__name__,
            "status": getattr(err, "status_code", None),
            "retryable": retryable,
            "message": "Upstream busy, retry later" if retryable else "Upstream request failed",
        },
    )


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/chat/stream", response_class=EventSourceResponse)
async def chat_stream(
    body: ChatRequest,
    request: Request,
    x_simulate_fault: Annotated[Fault | None, Header()] = None,
    x_simulate_fault_count: Annotated[int, Header(ge=0)] = 1,
) -> AsyncIterable[ServerSentEvent]:
    settings = request.app.state.settings
    fault = x_simulate_fault if settings.enable_fault_injection else None
    try:
        async for item in stream_chat(
            request.app.state.client,
            settings,
            messages=[m.model_dump() for m in body.messages],
            system=body.system,
            max_tokens=body.max_tokens,
            fault=fault,
            fault_count=x_simulate_fault_count,
        ):
            match item:
                case TextDelta(text=text):
                    yield ServerSentEvent(event="delta", data={"text": text})
                case Done(stop_reason="refusal"):
                    yield ServerSentEvent(
                        event="error",
                        data={"type": "refusal", "retryable": False, "message": "Request declined"},
                    )
                case Done():
                    yield ServerSentEvent(event="done", data=asdict(item))
    except anthropic.APIError as err:
        log.exception("chat stream failed")
        yield error_event(err)


# ---------------- Exercise 4: chat with server-side memory ----------------

SessionId = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{1,64}$")]


class SessionChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20_000)  # cheap char guard before tokenizing


def session_message(body: SessionChatRequest, request: Request) -> str:
    """Token guard. A dependency runs before the endpoint, so this is a real 413 response;
    an error raised inside the generator would arrive after the 200 + SSE headers."""
    try:
        request.app.state.chat.check_message(body.message)
    except MessageTooLarge as err:
        raise HTTPException(status_code=413, detail=str(err)) from err
    return body.message


MEMORY_EVENTS = {Compacted: "compacted", CompactionFailed: "compaction_failed", OverBudget: "over_budget"}


@app.post("/v1/sessions/{session_id}/chat", response_class=EventSourceResponse)
async def session_chat(
    session_id: SessionId, message: Annotated[str, Depends(session_message)], request: Request
) -> AsyncIterable[ServerSentEvent]:
    try:
        async for ev in request.app.state.chat.chat(session_id, message):
            match ev:
                case TextDelta(text=text):
                    yield ServerSentEvent(event="delta", data={"text": text})
                case Compacted() | CompactionFailed() | OverBudget():
                    yield ServerSentEvent(event=MEMORY_EVENTS[type(ev)], data=asdict(ev))
                case TurnDone(stop_reason="refusal"):
                    yield ServerSentEvent(
                        event="error",
                        data={"type": "refusal", "retryable": False, "message": "Request declined"},
                    )
                case TurnDone():
                    yield ServerSentEvent(event="done", data=asdict(ev))
    except anthropic.APIError as err:
        log.exception("session chat failed")
        yield error_event(err)


@app.get("/v1/sessions/{session_id}")
async def get_session(session_id: SessionId, request: Request) -> dict:
    state = await request.app.state.chat.state(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="session not found")
    return state


@app.delete("/v1/sessions/{session_id}", status_code=204)
async def delete_session(session_id: SessionId, request: Request) -> None:
    await request.app.state.chat.store.delete(session_id)
    
    
# ---------------- Exercise 5: function-calling agent ----------------

# Stand-in for auth. In production the customer id comes from the session/JWT, never from the model.
CustomerId = Annotated[str, Header(pattern=r"^c-\d{1,8}$")]


class AgentRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


@app.post("/v1/agent/chat", response_class=EventSourceResponse)
async def agent_chat(
    body: AgentRequest, request: Request, x_customer_id: CustomerId = "c-42"
) -> AsyncIterable[ServerSentEvent]:
    ctx = make_context(request.app.state.settings, x_customer_id)
    try:
        async for ev in request.app.state.agent.run(body.message, ctx):
            match ev:
                case ToolCall():
                    yield ServerSentEvent(event="tool_call", data=asdict(ev))
                case ToolResult(step=step, result=r):
                    yield ServerSentEvent(
                        event="tool_result",
                        data={"step": step, "id": r.tool_use_id, "name": r.name, "ok": r.ok,
                              "content": r.content, "latency_ms": round(r.latency_s * 1000)},
                    )
                case Answer(text=text):
                    yield ServerSentEvent(event="answer", data={"text": text})
                case AgentDone():
                    yield ServerSentEvent(event="done", data=asdict(ev))
    except anthropic.APIError as err:
        log.exception("agent failed")
        yield error_event(err)

