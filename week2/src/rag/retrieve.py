"""Three ways to get the top-k chunks for a question. Each returns Chunks in rank order."""

import numpy as np
import psycopg

from .db import COLUMNS, to_chunks
from .models import Chunk


async def dense(conn: psycopg.AsyncConnection, qvec: np.ndarray, k: int = 10, ef_search: int = 40) -> list[Chunk]:
    """Approximate nearest neighbours through the HNSW index (`<=>` = cosine distance)."""
    async with conn.transaction():
        # SET can't take bind parameters; int() makes the f-string safe. LOCAL = this transaction only.
        await conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
        cur = await conn.execute(f"SELECT {COLUMNS} FROM chunks ORDER BY embedding <=> %s LIMIT %s", (qvec, k))
        return to_chunks(await cur.fetchall())


async def exact(conn: psycopg.AsyncConnection, qvec: np.ndarray, k: int = 10) -> list[Chunk]:
    """Ground truth for the index: same query, index disabled -> full scan + sort."""
    async with conn.transaction():
        await conn.execute("SET LOCAL enable_indexscan = off")
        cur = await conn.execute(f"SELECT {COLUMNS} FROM chunks ORDER BY embedding <=> %s LIMIT %s", (qvec, k))
        return to_chunks(await cur.fetchall())


# plainto_tsquery ANDs every word: a 10-word question matches almost nothing. BM25-style engines
# OR the terms and let ranking sort it out, so rewrite ' & ' to ' | '.
SPARSE_SQL = f"""
WITH q AS (SELECT replace(plainto_tsquery('english', %(q)s)::text, ' & ', ' | ')::tsquery AS query)
SELECT {COLUMNS} FROM chunks, q
WHERE tsv @@ q.query
ORDER BY ts_rank(tsv, q.query) DESC
LIMIT %(k)s
"""


async def sparse(conn: psycopg.AsyncConnection, q: str, k: int = 10) -> list[Chunk]:
    """Keyword search: stemmed lexemes, GIN index, ts_rank (term frequency, heading weighted)."""
    cur = await conn.execute(SPARSE_SQL, {"q": q, "k": k})
    return to_chunks(await cur.fetchall())
