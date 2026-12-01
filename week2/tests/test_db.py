"""Against the docker Postgres, in a throwaway *database* (never touches your real `chunks` table).

    docker compose up -d && uv run pytest -m db

Why not a throwaway schema + search_path? `DROP TABLE IF EXISTS chunks` resolves the name through
search_path: while the test schema is still empty, it finds and drops public.chunks.
"""

import numpy as np
import psycopg
import pytest

from rag.config import get_settings
from rag.db import DIM, INDEXES, connect, load
from rag.models import Chunk
from rag.retrieve import dense, exact, hybrid, sparse

pytestmark = [pytest.mark.anyio, pytest.mark.db]


@pytest.fixture
def anyio_backend():
    return "asyncio"


def unit(*hot: int) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[list(hot)] = 1.0
    return v / np.linalg.norm(v)


CHUNKS = [
    Chunk(path="docs/cors.md", start_line=1, end_line=9, kind="md", heading="CORS", text="Allow cross-origin requests from a browser with CORSMiddleware."),
    Chunk(path="docs/body.md", start_line=1, end_line=9, kind="md", heading="Request Body", text="Declare a Pydantic model."),
    Chunk(path="docs/tasks.md", start_line=1, end_line=9, kind="md", heading="Background", text="Run work after the response."),
]
VECTORS = np.stack([unit(0), unit(1), unit(2)])


@pytest.fixture
async def conn():
    url = get_settings().database_url
    try:
        admin = await psycopg.AsyncConnection.connect(url, autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("Postgres not running: docker compose up -d")
    await admin.execute("DROP DATABASE IF EXISTS rag_test WITH (FORCE)")
    await admin.execute("CREATE DATABASE rag_test")
    c = await connect(url.rsplit("/", 1)[0] + "/rag_test")
    await load(c, CHUNKS, VECTORS)
    for sql in INDEXES:
        await c.execute(sql)
    yield c
    await c.close()
    await admin.execute("DROP DATABASE rag_test WITH (FORCE)")
    await admin.close()


async def test_dense_and_exact_rank_by_cosine_distance(conn):
    q = unit(1, 0)  # 45° between body and cors, 90° from tasks
    q[1] += 0.1  # ...a bit closer to body
    for search in (dense, exact):
        assert [c.path for c in await search(conn, q / np.linalg.norm(q), 3)] == ["docs/body.md", "docs/cors.md", "docs/tasks.md"]


async def test_round_trip_keeps_citation_fields(conn):
    [top] = await dense(conn, unit(0), 1)
    assert top == CHUNKS[0] and top.id == "docs/cors.md#L1-L9"


async def test_sparse_ors_terms_so_long_questions_still_match(conn):
    # AND semantics would need every word ("middleware" too) in one chunk -> no results at all
    res = await sparse(conn, "how do I allow cross origin requests with middleware", 3)
    assert res[0].path == "docs/cors.md"  # most terms matched wins
    assert await sparse(conn, "the and of", 3) == []  # stop words only -> empty query, no error


async def test_set_local_does_not_leak_out_of_the_query(conn):
    await dense(conn, unit(0), 1, ef_search=7)
    cur = await conn.execute("SHOW hnsw.ef_search")
    assert (await cur.fetchone())[0] == "40"  # server default, untouched by dense()


async def test_hybrid_rrf_rewards_chunks_found_by_both(conn):
    q = unit(1, 0)
    q[1] += 0.1  # dense ranks: body 1, cors 2, tasks 3
    q = q / np.linalg.norm(q)
    # FTS matches only cors -> cors: 1/(60+2) + 1/(60+1) beats body's 1/(60+1) alone
    res = await hybrid(conn, q, "cross origin", k=3)  # not "requests": it would match "Request Body" too
    assert [c.path for c in res] == ["docs/cors.md", "docs/body.md", "docs/tasks.md"]


async def test_hybrid_pool_bigger_than_default_ef_search(conn):
    # HNSW returns at most ef_search rows; hybrid raises it so a large pool isn't silently cut
    assert len(await hybrid(conn, unit(0), "zzz", k=3, pool=200)) == 3
