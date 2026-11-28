"""Embed data/chunks.jsonl and (re)load Postgres.

    docker compose up -d
    uv run python -m rag.index
"""

import argparse
import asyncio
import time
from pathlib import Path

from .config import get_settings
from .db import INDEXES, connect, load
from .embed import MAX_MODEL_TOKENS, Embedder, embed_cached, model_tokenizer
from .ingest import load_chunks


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=Path, default=Path("data/chunks.jsonl"))
    ap.add_argument("--cache", type=Path, default=Path("data/embeddings.npz"))
    args = ap.parse_args()
    settings = get_settings()

    chunks = load_chunks(args.chunks)
    texts = [c.embed_text() for c in chunks]

    # Guard: Ex1 sized chunks with an estimate. Anything past 512 real tokens loses its tail silently.
    tok = model_tokenizer(settings.embed_model)
    lengths = [len(e.ids) for e in tok.encode_batch(texts)]
    over = sorted(((n, c.id) for n, c in zip(lengths, chunks) if n > MAX_MODEL_TOKENS), reverse=True)
    print(f"tokens (model): max {max(lengths)}, over {MAX_MODEL_TOKENS}: {len(over)} {over[:3]}")

    t = time.perf_counter()
    vectors = embed_cached(Embedder(settings.embed_model, settings.query_prefix), texts, args.cache)
    print(f"embedded in {time.perf_counter() - t:.0f}s  shape {vectors.shape}")

    conn = await connect(settings.database_url)
    try:
        t = time.perf_counter()
        await load(conn, chunks, vectors)
        print(f"COPY {len(chunks)} rows in {time.perf_counter() - t:.1f}s")
        for sql in INDEXES:
            t = time.perf_counter()
            await conn.execute(sql)
            print(f"{time.perf_counter() - t:5.1f}s  {sql.split(' USING')[0]}")
        cur = await conn.execute(
            "SELECT pg_size_pretty(pg_table_size('chunks')), "
            "pg_size_pretty(pg_relation_size('chunks_embedding_hnsw')), "
            "pg_size_pretty(pg_relation_size('chunks_tsv_gin'))"
        )
        table, hnsw, gin = await cur.fetchone()
        print(f"sizes: table {table}, hnsw {hnsw}, gin {gin}")
    finally:
        await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
