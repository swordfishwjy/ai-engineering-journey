"""Three ways to get the top-k chunks for a question. Each returns Chunks in rank order."""

import numpy as np
import psycopg

from .db import COLUMNS, to_chunks
from .models import Chunk


async def dense(conn: psycopg.AsyncConnection, qvec: np.ndarray, k: int = 10, ef_search: int = 100) -> list[Chunk]:
    """Approximate nearest neighbours through the HNSW index (`<=>` = cosine distance).
    ef_search=100: at 40, this index missed 2 golden answers that exact found at rank 1."""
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


# Reciprocal Rank Fusion: score = Σ 1/(60 + rank) over the lists a chunk appears in.
# Ranks only: cosine distances and ts_rank values live on incomparable scales, ranks don't.
HYBRID_SQL = """
WITH dense AS (
    SELECT id, row_number() OVER (ORDER BY d) AS r
    FROM (SELECT id, embedding <=> %(v)s AS d FROM chunks ORDER BY d LIMIT %(pool)s) s
),
q AS (SELECT replace(plainto_tsquery('english', %(q)s)::text, ' & ', ' | ')::tsquery AS query),
sparse AS (
    SELECT id, row_number() OVER (ORDER BY s DESC) AS r
    FROM (SELECT id, ts_rank(tsv, q.query) AS s FROM chunks, q WHERE tsv @@ q.query ORDER BY s DESC LIMIT %(pool)s) s
),
fused AS (
    SELECT coalesce(d.id, s.id) AS id,
           coalesce(1.0 / (%(rrf_k)s + d.r), 0) + coalesce(1.0 / (%(rrf_k)s + s.r), 0) AS score
    FROM dense d FULL OUTER JOIN sparse s ON d.id = s.id
)
SELECT c.path, c.start_line, c.end_line, c.kind, c.heading, c.text
FROM fused JOIN chunks c USING (id)
ORDER BY fused.score DESC, c.id
LIMIT %(k)s
"""


async def hybrid(
    conn: psycopg.AsyncConnection, qvec: np.ndarray, q: str, k: int = 30, pool: int = 50, rrf_k: int = 60
) -> list[Chunk]:
    """Dense top-`pool` + FTS top-`pool`, fused by RRF in one round trip."""
    async with conn.transaction():
        # HNSW returns at most ef_search rows: LIMIT 50 with ef_search=40 silently yields 40.
        await conn.execute(f"SET LOCAL hnsw.ef_search = {max(100, int(pool))}")
        cur = await conn.execute(HYBRID_SQL, {"v": qvec, "q": q, "pool": pool, "rrf_k": rrf_k, "k": k})
        return to_chunks(await cur.fetchall())
