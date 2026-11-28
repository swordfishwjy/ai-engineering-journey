"""Postgres + pgvector: one table holds text, metadata, the dense vector and the sparse (FTS) vector."""

from collections.abc import Sequence

import numpy as np
import psycopg
from pgvector.psycopg import register_vector_async

from .models import Chunk

DIM = 384  # bge-small-en-v1.5

SCHEMA = f"""
DROP TABLE IF EXISTS chunks;
CREATE TABLE chunks (
    id         text PRIMARY KEY,          -- "path#Lx-Ly": the citation
    path       text NOT NULL,
    start_line int  NOT NULL,
    end_line   int  NOT NULL,
    kind       text NOT NULL,
    heading    text NOT NULL,
    text       text NOT NULL,
    embedding  vector({DIM}) NOT NULL,
    -- sparse side, maintained by Postgres. Heading words weigh 'B' (0.4) vs body 'D' (0.1):
    -- measured on the golden set, 4x beat 10x ('A') and no boost.
    tsv tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', heading), 'B') || to_tsvector('english', text)
    ) STORED
)
"""

# Built after the bulk load: one pass over all rows is much faster than updating the graph per insert.
INDEXES = [
    "CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops) "
    "WITH (m = 16, ef_construction = 64)",
    "CREATE INDEX chunks_tsv_gin ON chunks USING gin (tsv)",
    "ANALYZE chunks",
]

COLUMNS = "path, start_line, end_line, kind, heading, text"


async def connect(url: str) -> psycopg.AsyncConnection:
    # autocommit: each statement stands alone; `async with conn.transaction()` scopes SET LOCAL
    conn = await psycopg.AsyncConnection.connect(url, autocommit=True)
    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    await register_vector_async(conn)  # numpy array <-> vector, both directions
    return conn


async def load(conn: psycopg.AsyncConnection, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
    """Binary COPY: one streamed command instead of 8k INSERT round trips."""
    await conn.execute(SCHEMA)
    async with conn.cursor() as cur:
        sql = f"COPY chunks (id, {COLUMNS}, embedding) FROM STDIN WITH (FORMAT BINARY)"
        async with cur.copy(sql) as copy:
            copy.set_types(["text", "text", "int4", "int4", "text", "text", "text", "vector"])
            for c, v in zip(chunks, vectors, strict=True):
                await copy.write_row((c.id, c.path, c.start_line, c.end_line, c.kind, c.heading, c.text, v))


def to_chunks(rows: list[tuple]) -> list[Chunk]:
    return [Chunk(path=r[0], start_line=r[1], end_line=r[2], kind=r[3], heading=r[4], text=r[5]) for r in rows]
