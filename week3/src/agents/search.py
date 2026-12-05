"""Week 2's retrieval (hybrid SQL + cross-encoder rerank) packaged as one async callable.

No LLM here: searching is local (fastembed + Postgres), so tool calls cost $0. Only the agent's
reasoning calls are billed.
"""

import asyncio
from pathlib import Path
from typing import Self

import rag
from rag import rerank as rr
from rag.db import connect
from rag.embed import Embedder
from rag.golden import load_golden
from rag.models import Chunk
from rag.retrieve import hybrid

from .config import Settings

Hits = list[tuple[Chunk, float]]
GOLDEN = Path(rag.__file__).parents[2] / "data" / "golden.jsonl"  # week2/data/golden.jsonl


class Searcher:
    """`hits = await searcher("lifespan startup")`. Models load once (a few seconds)."""

    def __init__(self, s: Settings) -> None:
        self.s = s
        self.embedder = Embedder(s.embed_model, s.query_prefix)
        self.encoder = rr.load(s.rerank_model)
        self.conn = None

    async def __aenter__(self) -> Self:
        self.conn = await connect(self.s.database_url)  # one connection: these CLIs run one query at a time
        return self

    async def __aexit__(self, *exc) -> None:
        await self.conn.close()

    async def __call__(self, q: str) -> Hits:
        qvec = await asyncio.to_thread(self.embedder.query, q)
        cands = await hybrid(self.conn, qvec, q, self.s.candidates)
        return await asyncio.to_thread(rr.rerank, self.encoder, q, cands, self.s.top_k)


def as_text(hits: Hits) -> str:
    """What the LLM sees as a tool result. Wrapped in tags because it is DATA, not instructions."""
    return "\n\n".join(
        f'<doc source="{c.id}" score="{sc:.1f}">\n{c.path} > {c.heading}\n{c.text}\n</doc>' for c, sc in hits
    ) or "No results."


def question(arg: str) -> str:
    """'g02' -> the golden question's text; anything else is used as-is."""
    if arg[:1] == "g" and arg[1:].isdigit():
        return next(i.q for i in load_golden(GOLDEN) if i.id == arg)
    return arg
