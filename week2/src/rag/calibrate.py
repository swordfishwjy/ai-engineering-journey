"""Ex5: where should the gate thresholds go? Top rerank score per golden question, no LLM.

    uv run python -m rag.calibrate
"""

import asyncio
from pathlib import Path

from . import rerank as rr
from .config import get_settings
from .db import connect
from .embed import Embedder
from .eval_retrieval import first_hit
from .golden import expand_includes, load_golden
from .retrieve import hybrid


async def main() -> None:
    s = get_settings()
    golden = [expand_includes(g, Path("data/corpus/fastapi")) for g in load_golden(Path("data/golden.jsonl"))]
    embedder, encoder = Embedder(s.embed_model, s.query_prefix), rr.load(s.rerank_model)
    conn = await connect(s.database_url)
    rows = []
    try:
        for g in golden:
            hits = rr.rerank(encoder, g.q, await hybrid(conn, embedder.query(g.q), g.q, s.candidates), s.top_k)
            found = first_hit(g, [c for c, _ in hits]) if g.answerable else None
            rows.append((hits[0][1], g, found))
    finally:
        await conn.close()

    print(f"{'score':>6}  {'id':4} {'kind':12} {'gold in top5':12} question")
    for score, g, found in sorted(rows, key=lambda r: r[0], reverse=True):
        mark = "UNANSWERABLE" if not g.answerable else (f"rank {found}" if found else "MISSED")
        print(f"{score:6.1f}  {g.id:4} {g.kind:12} {mark:12} {g.q[:60]}")

    una = [r[0] for r in rows if not r[1].answerable]
    print(f"\nhighest unanswerable: {max(una):.1f}   lowest unanswerable: {min(una):.1f}")
    for low, high in ((s.gate_low, s.gate_high),):
        zone = lambda x: "high" if x >= high else "gray" if x >= low else "low"  # noqa: E731
        for label, keep in (("answerable", True), ("unanswerable", False)):
            zs = [zone(r[0]) for r in rows if r[1].answerable == keep]
            print(f"gate low={low} high={high}  {label:13} high {zs.count('high'):2}  gray {zs.count('gray'):2}  low {zs.count('low'):2}")


if __name__ == "__main__":
    asyncio.run(main())
