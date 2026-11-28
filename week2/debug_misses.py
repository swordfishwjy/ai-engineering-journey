"""Top-5 from dense and FTS for chosen golden questions; ✓ = overlaps a gold span.

    uv run python debug_misses.py g02 g17 g26
"""

import asyncio
import sys
from pathlib import Path

from rag.config import get_settings
from rag.db import connect
from rag.embed import Embedder
from rag.golden import expand_includes, load_golden
from rag.models import overlaps
from rag.retrieve import dense, sparse


async def main(ids: set[str]) -> None:
    s = get_settings()
    emb, conn = Embedder(s.embed_model, s.query_prefix), await connect(s.database_url)
    try:
        for g in load_golden(Path("data/golden.jsonl")):
            if g.id not in ids:
                continue
            g = expand_includes(g, Path("data/corpus/fastapi"))
            print(f"\n{g.id} [{g.kind}] {g.q}")
            print(f"  gold: {[f'{sp.path}#L{sp.lines[0]}-L{sp.lines[1]}' for sp in g.gold]}")
            for name, res in (("dense", await dense(conn, emb.query(g.q), 5)), ("fts", await sparse(conn, g.q, 5))):
                print(f"  {name}:")
                for c in res:
                    mark = "✓" if any(overlaps(c, sp) for sp in g.gold) else " "
                    print(f"    {mark} {c.id}  [{c.heading}]")
    finally:
        await conn.close()


asyncio.run(main(set(sys.argv[1:])))
