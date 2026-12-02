"""Ex4-5: POST /v1/rag/ask -> SSE: route..., retrieval, delta..., citations, done.

    uv run uvicorn rag.api:app --reload
    curl -N localhost:8000/v1/rag/ask -H 'content-type: application/json' -d '{"question": "How do I enable CORS?"}'
"""

import asyncio
import logging
from collections.abc import AsyncIterable
from contextlib import asynccontextmanager
from dataclasses import asdict

import anthropic
from fastapi import FastAPI, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field

from . import rerank as rr
from .answer import Citation, Delta, Final, stream_answer, verdict
from .config import get_settings
from .crag import Decision, Step, route
from .embed import Embedder
from .models import Chunk
from .retrieve import hybrid

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    # Models load once (seconds each), not per request
    app.state.settings = s
    app.state.embedder = Embedder(s.embed_model, s.query_prefix)
    app.state.encoder = rr.load(s.rerank_model)
    # A pool, not one shared connection: concurrent requests must not share a transaction (SET LOCAL)
    app.state.pool = AsyncConnectionPool(
        s.database_url, open=False, min_size=1, max_size=5,
        kwargs={"autocommit": True}, configure=register_vector_async,
    )
    await app.state.pool.open()
    key = s.anthropic_api_key.get_secret_value() if s.anthropic_api_key else None
    client = anthropic.AsyncAnthropic(api_key=key, max_retries=3)  # SDK retries before the stream starts
    app.state.client = client
    yield
    await app.state.pool.close()
    await client.close()  # the one we created (tests swap app.state.client for a fake)


app = FastAPI(lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


async def search(app: FastAPI, q: str) -> list[tuple[Chunk, float]]:
    s = app.state.settings
    # fastembed is sync + CPU-bound: run it in a thread so the event loop keeps serving other requests
    qvec = await asyncio.to_thread(app.state.embedder.query, q)
    async with app.state.pool.connection() as conn:
        cands = await hybrid(conn, qvec, q, s.candidates)
    return await asyncio.to_thread(rr.rerank, app.state.encoder, q, cands, s.top_k)


REFUSAL = "I can't find that in the FastAPI docs."


@app.post("/v1/rag/ask", response_class=EventSourceResponse)
async def ask(body: AskRequest, request: Request) -> AsyncIterable[ServerSentEvent]:
    app, s = request.app, request.app.state.settings
    decision: Decision | None = None
    try:
        # Ex5: decide whether retrieval is good enough *before* paying for an answer
        async for item in route(body.question, lambda q: search(app, q), app.state.client, s):
            match item:
                case Step():
                    yield ServerSentEvent(event="route", data=asdict(item))
                case Decision():
                    decision = item
    except anthropic.APIError as err:
        log.exception("routing failed")
        yield ServerSentEvent(event="error", data={"type": type(err).__name__, "status": getattr(err, "status_code", None)})
        return

    hits = decision.hits
    chunks = [c for c, _ in hits]
    sources = [{"source": c.id, "title": c.heading, "score": round(sc, 2)} for c, sc in hits]
    yield ServerSentEvent(event="retrieval", data={"query": decision.query, "chunks": sources})

    if decision.branch == "refused":
        yield ServerSentEvent(event="delta", data={"text": REFUSAL})
        yield ServerSentEvent(event="done", data={"status": "refused", "branch": "refused", "closest": sources[:3]})
        return

    citations: list[Citation] = []
    final: Final | None = None
    try:
        async for item in stream_answer(app.state.client, s.answer_model, s.answer_effort, body.question, chunks):
            match item:
                case Delta(text=text):
                    yield ServerSentEvent(event="delta", data={"text": text})
                case Citation():
                    citations.append(item)
                case Final():
                    final = item
    except anthropic.APIError as err:
        log.exception("answer failed")
        yield ServerSentEvent(event="error", data={"type": type(err).__name__, "status": getattr(err, "status_code", None)})
        return

    unique = list({c.lines: c for c in citations}.values())  # same paragraph cited twice -> once
    yield ServerSentEvent(event="citations", data=[asdict(c) for c in unique])
    reason = verdict(citations, chunks, final.stop_reason if final else None)
    yield ServerSentEvent(
        event="done",
        data={
            "status": "rejected" if reason else "answered",
            "branch": decision.branch,
            "reason": reason,
            **(asdict(final) if final else {}),
        },
    )
