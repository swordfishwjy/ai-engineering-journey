# Week 2 · Exercise 2: Embeddings, pgvector, Dense vs Sparse (Wed–Thu, ~4h)

> Plan mapping: Week 2 / Wed–Thu / Exercise 2 (`docs/current-week.md`, `docs/week2-plan.md`).
>
> This step needs no LLM API: local embeddings, Postgres in Docker. Every code block below was run end to end:
> - **30 tests pass** (23 from Ex1 + 7 new);
> - 8,118 chunks are indexed;
> - all numbers quoted come from your 40-question golden set.

---

## Overview

### Goal

Put the chunks in Postgres twice over (as **vectors** and as **full-text lexemes**), then let the golden set settle three questions with numbers instead of opinions:

1. How much does the HNSW index lose compared with an exact scan, and what does `ef_search` buy?
2. Dense or keyword search: which wins on which kind of question?
3. What do the misses tell you about labels, chunks, and the corpus?

### Done when

- [ ] `docker compose up -d` → pgvector Postgres is healthy
- [ ] `uv run python -m rag.index` loads about 8k chunks: embeddings, an HNSW index and a GIN index
- [ ] `uv run python -m rag.eval_retrieval` prints the method table, plus which questions each method alone gets
- [ ] `uv run python -m rag.eval_retrieval --sweep` prints the `ef_search` table, and you've checked `EXPLAIN` at the top value
- [ ] You can say in one sentence which method wins on which question type, and why
- [ ] `uv run pytest -q` → all green

> **Scale note:** the plan said 10k rows. FastAPI plus three distractor repos gives 8.1k. The exact number doesn't matter. What matters is that HNSW is genuinely approximate at this size, and the sweep shows it is.

### Pipeline

```mermaid
flowchart LR
    subgraph index [rag.index: once]
        CH[(chunks.jsonl<br/>8.1k)] --> TG{token guard<br/>model tokenizer}
        TG --> EM[fastembed<br/>bge-small, 384-d]
        EM <--> CA[(embeddings.npz<br/>cache)]
        EM --> CP[binary COPY]
        CP --> PG[(Postgres<br/>chunks table)]
        PG --> HN[HNSW index<br/>embedding]
        PG --> GI[GIN index<br/>tsv]
    end
    subgraph eval [rag.eval_retrieval]
        Q[35 answerable<br/>golden Qs] --> QE[query embed<br/>+ instruction]
        QE --> D[dense: HNSW]
        QE --> X[dense: exact scan]
        Q --> S[sparse: OR tsquery<br/>ts_rank]
        D & X & S --> M[first_hit → R@k, MRR<br/>per question kind]
    end
    HN -.-> D
    GI -.-> S
```

### Key ideas (what to actually learn)

1. **An embedding is a point; relevance is an angle.** bge-small returns unit-length vectors, so cosine distance (`<=>`) is just `1 - dot product`. Indexing and normalization are about making that cheap at scale.
2. **There are two different "recalls". Don't mix them up.**
   - *Index recall*: does HNSW return the same top-10 as an exact scan? This is a property of the index.
   - *Golden recall*: is the answer in the top-k? This is a property of the whole pipeline: embedder, chunks and labels.
   - At `ef_search=40`, index recall is 0.98 and golden recall is identical to exact search. The index is not your bottleneck.
3. **HNSW is a speed/recall dial, and the query planner holds the dial too.**
   - `ef_search` trades recall for latency per query.
   - At 200, Postgres decides a full scan is cheaper and silently skips the index. Always `EXPLAIN` before trusting a benchmark.
4. **Dense and sparse search fail on different questions.**
   - Dense won 6 questions that full-text search (FTS) missed; FTS won 2 that dense missed.
   - The union of their top-5s covers 24 of 35, against 22 for dense alone. That gap is Ex3's whole argument for hybrid search.
5. **Postgres FTS is not BM25 out of the box.**
   - `plainto_tsquery` ANDs every word. On your 35 questions, 30 returned *nothing* at all.
   - Rewriting it to OR, then ranking, is what makes it a usable retriever.
6. **Read your misses before tuning anything.** Some misses were label problems, not retrieval problems: a doc's answer embedded from `docs_src/` wasn't credited. Fixing that in the evaluation raised dense R@5 from 0.57 to 0.63, with no change to retrieval.

### Files

```
week2/
  docker-compose.yml        # NEW  pgvector/pgvector:pg17
  data/
    corpus/{fastapi,starlette,pydantic,sqlmodel}/   # pinned clones (not committed)
    embeddings.npz          # NEW  cache (not committed)
  src/rag/
    ingest.py               # CHANGED  + distractor corpora
    golden.py               # CHANGED  + expand_includes()
    config.py               # NEW  pydantic-settings
    embed.py                # NEW  fastembed wrapper, cache, tokenizer
    db.py                   # NEW  schema, connect, binary COPY
    index.py                # NEW  CLI: guard → embed → load → index
    retrieve.py             # NEW  dense / exact / sparse
    eval_retrieval.py       # NEW  CLI: method table, ef_search sweep
  tests/
    test_eval.py            # NEW  metrics + expand_includes
    test_db.py              # NEW  against Docker, throwaway database
```

### Time budget

| Step | What | Time |
|---|---|---|
| 0 | Dependencies, distractor clones, Docker | 20m |
| 1–2 | Ingest change, config, compose | 20m |
| 3–5 | Embedder, DB layer, index CLI (first embed ≈ 5 min) | 70m |
| 6–8 | Retrievers, label fix, eval CLI | 60m |
| 9 | Sweep + `EXPLAIN` | 20m |
| 10 | Tests | 30m |

---

## Step 0: Dependencies, distractors, Docker

```bash
cd week2
uv add fastembed "psycopg[binary]" pgvector pydantic-settings truststore

git clone --depth 1 --branch 1.10.0  https://github.com/encode/starlette data/corpus/starlette
git clone --depth 1 --branch v2.14.4 https://github.com/pydantic/pydantic data/corpus/pydantic
git clone --depth 1 --branch 0.0.50  https://github.com/fastapi/sqlmodel  data/corpus/sqlmodel
```

Append `data/embeddings.npz` to `week2/.gitignore` (`data/corpus/` already covers the clones).

Add a pytest marker in `pyproject.toml`:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
markers = ["db: needs the docker Postgres (docker compose up -d); skipped if it is not running"]
```

**Why distractors:** Starlette documents `CORSMiddleware`, `TestClient` and lifespan too, and SQLModel's docs are written in the same style as FastAPI's. Your retriever now has to pick the FastAPI answer out of near-duplicates, which is the realistic case. The golden set stays FastAPI-only.

**Why `truststore`:** fastembed downloads the model from Hugging Face, and your corporate TLS proxy breaks Python's default certificate check (`CERTIFICATE_VERIFY_FAILED`), the same failure as tiktoken in Week 1. `truststore.inject_into_ssl()` (in `embed.py`) makes Python trust the macOS keychain, which already trusts the proxy.

---

## Step 1: Ingest the distractors (`src/rag/ingest.py`, changed)

Replace `iter_files` and `build`, and add `DISTRACTORS` and `build_all` below `EXCLUDE`:

```python
# Ex2: neighbouring repos as distractors. They overlap FastAPI heavily (Starlette's CORSMiddleware,
# TestClient, lifespan...), so retrieval must pick the FastAPI answer out of near-duplicates.
# Their chunk paths get a "name:" prefix; FastAPI paths stay bare so golden labels keep working.
DISTRACTORS: dict[str, tuple[list[str], list[str]]] = {
    "starlette": (["docs/**/*.md", "starlette/**/*.py"], ["docs/release-notes.md"]),
    "pydantic": (["docs/**/*.md", "pydantic/**/*.py"], []),
    "sqlmodel": (["docs/**/*.md", "sqlmodel/**/*.py", "docs_src/**/*.py"], ["docs/release-notes.md"]),
}


def iter_files(root: Path, include: list[str], exclude: list[str]) -> Iterator[tuple[str, Path]]:
    for pattern in include:
        for p in sorted(root.glob(pattern)):
            rel = p.relative_to(root).as_posix()
            if p.is_file() and not any(fnmatch(rel, x) for x in exclude):
                yield rel, p


def chunk_file(rel: str, text: str) -> list[Chunk]:
    return chunk_markdown(rel, text) if rel.endswith(".md") else chunk_python(rel, text)


def build(root: Path, include: list[str] = INCLUDE, exclude: list[str] = EXCLUDE, prefix: str = "") -> list[Chunk]:
    return [
        c
        for rel, p in iter_files(root, include, exclude)
        for c in chunk_file(prefix + rel, p.read_text(encoding="utf-8"))
    ]


def build_all(corpus: Path, distractors: bool) -> list[Chunk]:
    chunks = build(corpus)
    for name, (include, exclude) in DISTRACTORS.items() if distractors else ():
        root = corpus.parent / name
        if root.is_dir():
            chunks += build(root, include, exclude, prefix=f"{name}:")
        else:
            print(f"skip distractor {name}: {root} not found")
    return chunks
```

In `main()`, add the flag and the `name:path` handling for `--show`. Then build everything:

```python
    ap.add_argument("--no-distractors", action="store_true", help="index FastAPI only")
    args = ap.parse_args()

    if args.show:
        name, _, rel = args.show.rpartition(":")
        root = args.corpus.parent / name if name else args.corpus
        for c in chunk_file(args.show, (root / rel).read_text(encoding="utf-8")):
            show(c, max_lines=6)
        return
    chunks = build_all(args.corpus, distractors=not args.no_distractors)
```

Also add one line to `report()`, under the `chunks:` line:

```python
    print(f"by source: {dict(Counter(c.path.split(':')[0] if ':' in c.path else 'fastapi' for c in chunks))}")
```

Run it:

```bash
uv run python -m rag.ingest --sample 0
# chunks: 8118 from 1009 files  {'md': 2947, 'py': 5171}
# by source: {'fastapi': 2743, 'starlette': 640, 'pydantic': 3620, 'sqlmodel': 1115}
uv run python -m rag.golden check | tail -2    # still 0 problems: FastAPI paths unchanged
```

**Design choice:** distractor paths get a `starlette:` prefix, and FastAPI paths stay bare. Bare FastAPI paths mean every Ex1 golden label keeps working untouched. The prefix also makes the source obvious in every result list.

---

## Step 2: Config and Postgres

### `src/rag/config.py`

```python
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://rag:rag@localhost:5432/rag"  # docker-compose.yml
    embed_model: str = "BAAI/bge-small-en-v1.5"
    # bge-v1.5 is asymmetric: short queries embed closer to their passages with this instruction.
    query_prefix: str = "Represent this sentence for searching relevant passages: "


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

### `docker-compose.yml`

```yaml
services:
  db:
    image: pgvector/pgvector:pg17
    environment:
      POSTGRES_USER: rag
      POSTGRES_PASSWORD: rag
      POSTGRES_DB: rag
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data
    # HNSW builds much faster when the graph fits in maintenance_work_mem (default 64MB) ...
    command: ["postgres", "-c", "maintenance_work_mem=512MB"]
    # ... and a parallel build keeps it in shared memory: Docker's default 64MB /dev/shm -> "DiskFull"
    shm_size: 1g
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U rag -d rag"]
      interval: 2s
      retries: 15

volumes:
  pgdata:
```

```bash
docker compose up -d --wait     # "Container week2-db-1 Healthy"
```

- **`shm_size` is required, not a tweak.** Without it, the HNSW build fails with `DiskFull: could not resize shared memory segment ... No space left on device`. Postgres builds the index in parallel, the build uses shared memory, and Docker's default `/dev/shm` is only 64MB.
- **pg17, not pg18.** pg18 images moved the data directory, so the classic `/var/lib/postgresql/data` volume mount no longer applies. Pinning pg17 avoids that gotcha.

---

## Step 3: Embedder (`src/rag/embed.py`)

```python
"""Local embeddings with fastembed (ONNX, CPU, no torch).

Sync and CPU-bound: from async code (Ex4's endpoint) call it via `asyncio.to_thread`.
"""

import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import truststore

truststore.inject_into_ssl()  # corporate TLS proxy: trust the macOS keychain for the model download

from fastembed import TextEmbedding  # noqa: E402  (after the SSL patch)
from huggingface_hub import hf_hub_download  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

MAX_MODEL_TOKENS = 512  # bge-small-en-v1.5: anything longer is silently truncated


class Embedder:
    def __init__(self, model: str, query_prefix: str) -> None:
        self.model_name = model
        self.query_prefix = query_prefix
        self._model = TextEmbedding(model)  # ~65MB download on first use, cached after

    def passages(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        # Sort by length so each batch pads to a similar size: ~1.6x faster than input order here.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vecs = np.stack(list(self._model.embed([texts[i] for i in order], batch_size=batch_size)))
        out = np.empty_like(vecs)
        out[order] = vecs
        return out  # unit-length float32 rows: cosine distance == 1 - dot product

    def query(self, q: str, prefix: bool = True) -> np.ndarray:
        return next(iter(self._model.embed([(self.query_prefix if prefix else "") + q])))


def embed_cached(
    embedder: Embedder, texts: list[str], cache: Path, log: Callable[[str], None] = print, step: int = 512
) -> np.ndarray:
    """Embeddings are the slow, expensive artifact: key them by content hash so re-indexing
    (new HNSW params, schema change) only embeds chunks whose text actually changed."""
    keys = [hashlib.sha1(f"{embedder.model_name}\n{t}".encode()).hexdigest() for t in texts]
    known: dict[str, np.ndarray] = {}
    if cache.exists():
        with np.load(cache) as d:
            known = dict(zip(d["keys"].tolist(), d["vectors"]))
    todo = [i for i, k in enumerate(keys) if k not in known]
    log(f"embeddings: {len(texts) - len(todo)} cached, {len(todo)} to embed")
    for start in range(0, len(todo), step):
        batch = todo[start : start + step]
        for i, v in zip(batch, embedder.passages([texts[i] for i in batch])):
            known[keys[i]] = v
        log(f"  {min(start + step, len(todo))}/{len(todo)}")
    out = np.stack([known[k] for k in keys])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, keys=np.array(keys), vectors=out)
    return out


def model_tokenizer(model: str) -> Tokenizer:
    """The embedder's real tokenizer (Ex1 sized chunks with a chars/3.5 estimate: verify it)."""
    return Tokenizer.from_file(hf_hub_download(model, "tokenizer.json"))
```

**How it works**

- **The first run downloads about 65MB** into fastembed's cache. Every later run is offline. The default cache lives in the system temp directory, which macOS clears. Add `export FASTEMBED_CACHE_PATH=~/.cache/fastembed` to your shell profile to keep it; my verification run already downloaded the model there.
- **Length-sorted batches.** Each batch is padded to its longest text. Sorting by length first made embedding about 1.6× faster on this corpus: 32 vs 19 chunks/s. fastembed's `parallel=` multiprocessing was *slower* (17–24/s), because ONNX Runtime already uses about 4.5 cores in one process.
- **`embed_cached`.** Embedding 8k chunks takes about 5 minutes; loading Postgres takes under a second. Embeddings are keyed by `sha1(model + text)`, so changing the schema, HNSW parameters or FTS weights re-indexes in about 4 seconds. Only chunks whose text changed get re-embedded. Putting the model name in the key means switching models can't silently reuse old vectors.
- **`query()` adds an instruction prefix.** bge-v1.5 was trained for short-query → long-passage retrieval with that prefix. Passages are embedded *without* it. This is asymmetric retrieval. Whether it helps on *your* data is measured in Step 8.
- **`model_tokenizer`** loads the embedder's real tokenizer, so `index.py` can check Ex1's `chars / 3.5` estimate.

---

## Step 4: DB layer (`src/rag/db.py`)

```python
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
```

**How it works**

- **One table, two search representations.** `embedding` serves dense search. `tsv` serves sparse search: a *generated* column, so Postgres keeps it in sync with `text` and `heading`, and you never write it.
- **Heading weight `'B'`.**
  - `ts_rank` weighs lexemes by label: A = 1.0, B = 0.4, C = 0.2, D = 0.1 (unlabeled body text is D).
  - Measured on the golden set:

    | Heading weight | R@5 | R@10 |
    |---|---|---|
    | none (1×) | 0.43 | 0.60 |
    | `'B'` (4×) | 0.51 | 0.63 |
    | `'A'` (10×) | 0.46 | 0.57 |

  - At 10×, a single heading word outweighs several body matches. The difference between the boosted settings is 2 questions, so treat it as a direction, not a precise optimum.
- **Load, then index.** Building HNSW once over 8k rows took 0.8s. Inserting into an existing index grows the graph one row at a time, which is much slower.
- **Binary `COPY`** streams all rows in one command (0.7s), instead of 8k `INSERT` round trips. `set_types` tells psycopg the column types for binary format, and `pgvector`'s registered dumper turns numpy arrays into `vector` values.
- **`autocommit=True`.** Each statement is its own transaction, except inside `async with conn.transaction()`. That's where `SET LOCAL` is scoped in Step 6.

---

## Step 5: Index CLI (`src/rag/index.py`)

```python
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
```

```bash
uv run python -m rag.index
```

```
tokens (model): max 856, over 512: 33 [(856, 'pydantic:pydantic/color.py#L51-L66'), (667, 'pydantic:pydantic/v1/color.py#L45-L60'), (592, 'sqlmodel:sqlmodel/sql/_expression_select_gen.py#L102-L181')]
embeddings: 0 cached, 8118 to embed
  512/8118
  ...
embedded in 284s  shape (8118, 384)
COPY 8118 rows in 0.7s
  0.8s  CREATE INDEX chunks_embedding_hnsw ON chunks
  0.1s  CREATE INDEX chunks_tsv_gin ON chunks
  0.1s  ANALYZE chunks
sizes: table 24 MB, hnsw 16 MB, gin 2424 kB
```

A second run prints `8118 cached, 0 to embed` and finishes in about 4 seconds.

**Read the token guard.** All 2,743 FastAPI chunks fit; their max is 510, as measured in Ex1. The 33 chunks over 512 are all in distractor repos: Pydantic's color tables and generated SQLModel overloads, where hex values and symbols tokenize far denser than `chars / 3.5` assumes. Only their tails are lost, and they're distractors, so warning is the right response. If any were FastAPI chunks, the fix would be in `chunking.py`: size chunks with this tokenizer instead of the estimate.

---

## Step 6: Retrievers (`src/rag/retrieve.py`)

```python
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
```

**How it works**

- **`dense`**: `ORDER BY embedding <=> %s LIMIT k` is the exact query shape the HNSW index can serve. `SET LOCAL` changes `ef_search` for this transaction only; a test checks it doesn't leak to the next query.
- **`exact`**: the same SQL with index scans disabled, which gives the true top-k. It exists only to measure the index against.
- **`sparse`**: the measured effect of AND vs OR:

  | Variant | Questions with no results | R@5 |
  |---|---|---|
  | AND (`plainto_tsquery`) | 30 of 35 | 0.06 |
  | OR + `ts_rank` | 1 of 35 | 0.51 |
  | OR + `ts_rank_cd` | 1 of 35 | 0.29 |

  `ts_rank_cd` rewards terms appearing close together, which an OR of question words rarely does.
- **The CTE (`WITH q AS ...`) is required.** A cast expression like `replace(...)::tsquery` isn't allowed as a `FROM` item: it's a syntax error.

---

## Step 7: Credit embedded examples (`src/rag/golden.py`, changed)

Add `import re`, `from .chunking import INCLUDE`, and `Span` to the `.models` import. Then add:

```python
def expand_includes(item: GoldItem, corpus: Path) -> GoldItem:
    """A doc span that embeds `{* ../../docs_src/x.py *}` is answered just as well by x.py itself.
    Credit the example file too, instead of hand-labeling it on every question (Ex2 finding)."""
    extra: list[Span] = []
    for sp in item.gold:
        if not sp.path.endswith(".md"):
            continue
        lines = (corpus / sp.path).read_text(encoding="utf-8").split("\n")[sp.lines[0] - 1 : sp.lines[1]]
        for line in lines:
            if m := INCLUDE.match(line.strip()):
                rel = re.sub(r"^(\.\./)+", "", m[1])
                f = corpus / rel
                if f.is_file() and all(s.path != rel for s in item.gold + extra):
                    extra.append(Span(path=rel, lines=(1, len(f.read_text(encoding="utf-8").split("\n")))))
    return item.model_copy(update={"gold": item.gold + extra}) if extra else item
```

**Why this exists: the misses told us.**

- For g15 ("write tests without starting a server"), dense ranked `docs_src/app_testing/tutorial001.py` 4th. That's the exact `TestClient` example `testing.md` embeds with `{* ../../docs_src/app_testing/tutorial001.py *}`, but only the Markdown was labeled.
- Fixing this in the *evaluation* rather than in `golden.jsonl` keeps labels short and applies the rule uniformly.
- `--strict-labels` turns it off, so you can see the difference:

| | R@5 dense | R@5 FTS |
|---|---|---|
| strict labels | 0.57 | 0.51 |
| + embedded examples credited | 0.63 | 0.51 |

**The honest rule for widening labels:** credit a chunk only if you'd accept it as the citation on its own. Never widen a label because "the retriever found it": that tunes the exam to the student.

---

## Step 8: Evaluate (`src/rag/eval_retrieval.py`)

```python
"""Grade retrievers on the golden set.

    uv run python -m rag.eval_retrieval                    # dense vs exact vs FTS, per question kind
    uv run python -m rag.eval_retrieval --strict-labels    # same, crediting only the hand-written spans
    uv run python -m rag.eval_retrieval --sweep            # HNSW ef_search: index recall vs latency
"""

import argparse
import asyncio
import statistics
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from .config import get_settings
from .db import connect
from .embed import Embedder
from .golden import expand_includes, load_golden
from .models import Chunk, GoldItem, overlaps
from .retrieve import dense, exact, sparse

KS = (1, 3, 5, 10)
K = max(KS)
Search = Callable[[GoldItem], Awaitable[list[Chunk]]]


def first_hit(item: GoldItem, results: list[Chunk]) -> int | None:
    """1-based rank of the first chunk that overlaps any gold span; None = miss."""
    for rank, chunk in enumerate(results, 1):
        if any(overlaps(chunk, span) for span in item.gold):
            return rank
    return None


def score(ranks: list[int | None]) -> dict[str, float]:
    out = {f"R@{k}": sum(r is not None and r <= k for r in ranks) / len(ranks) for k in KS}
    out["MRR"] = sum(1 / r for r in ranks if r) / len(ranks)
    return out


async def run(search: Search, items: list[GoldItem]) -> tuple[list[int | None], list[float]]:
    ranks, ms = [], []
    for g in items:
        t = time.perf_counter()
        results = await search(g)
        ms.append((time.perf_counter() - t) * 1000)
        ranks.append(first_hit(g, results))
    return ranks, ms


def p95(xs: list[float]) -> float:
    return statistics.quantiles(xs, n=20)[-1]


async def compare(conn, items: list[GoldItem], qvec: dict, qvec_raw: dict) -> None:
    methods: dict[str, Search] = {
        "dense (hnsw)": lambda g: dense(conn, qvec[g.id], K),
        "dense (exact)": lambda g: exact(conn, qvec[g.id], K),
        "dense, no query prefix": lambda g: dense(conn, qvec_raw[g.id], K),
        "fts (OR + ts_rank)": lambda g: sparse(conn, g.q, K),
    }
    kinds = ["normal", "paraphrase", "identifier"]
    print(f"{len(items)} answerable questions; recall = answer in top k\n")
    print(f"{'method':24} {'R@1':>5} {'R@3':>5} {'R@5':>5} {'R@10':>5} {'MRR':>5}  "
          + " ".join(f"{k[:5] + '@5':>8}" for k in kinds) + f" {'p50ms':>6} {'p95ms':>6}")
    hits: dict[str, set[str]] = {}
    for name, search in methods.items():
        ranks, ms = await run(search, items)
        s = score(ranks)
        by_kind = [score([r for r, g in zip(ranks, items) if g.kind == k])["R@5"] for k in kinds]
        print(f"{name:24} " + " ".join(f"{s[m]:5.2f}" for m in ("R@1", "R@3", "R@5", "R@10", "MRR")) + "  "
              + " ".join(f"{x:8.2f}" for x in by_kind) + f" {statistics.median(ms):6.1f} {p95(ms):6.1f}")
        hits[name] = {g.id for r, g in zip(ranks, items) if r is not None and r <= 5}

    d, f = hits["dense (hnsw)"], hits["fts (OR + ts_rank)"]
    q = {g.id: g for g in items}
    print("\ntop-5 hit by dense only:", *(f"\n  {i} [{q[i].kind}] {q[i].q}" for i in sorted(d - f)))
    print("top-5 hit by fts only:  ", *(f"\n  {i} [{q[i].kind}] {q[i].q}" for i in sorted(f - d)))
    print("missed by both:         ", *(f"\n  {i} [{q[i].kind}] {q[i].q}" for i in sorted(set(q) - d - f)))
    print(f"\nunion of both top-5s would hit {len(d | f)}/{len(items)} -> Ex3's hybrid search is after this")


async def sweep(conn, items: list[GoldItem], qvec: dict) -> None:
    """Two different 'recalls': does HNSW return what an exact scan returns (index recall),
    and does the answer show up (golden recall)? Only the first one is about the index."""
    truth = {g.id: [c.id for c in await exact(conn, qvec[g.id], K)] for g in items}
    print(f"{'ef_search':>9} {'index recall@10':>16} {'golden R@10':>12} {'p50ms':>6} {'p95ms':>6}")
    for ef in (1, 5, 10, 20, 40, 100, 200):
        overlap, ranks, ms = [], [], []
        for g in items:
            t = time.perf_counter()
            res = await dense(conn, qvec[g.id], K, ef_search=ef)
            ms.append((time.perf_counter() - t) * 1000)
            overlap.append(len({c.id for c in res} & set(truth[g.id])) / K)
            ranks.append(first_hit(g, res))
        print(f"{ef:9} {statistics.mean(overlap):16.3f} {score(ranks)['R@10']:12.2f} "
              f"{statistics.median(ms):6.1f} {p95(ms):6.1f}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", type=Path, default=Path("data/golden.jsonl"))
    ap.add_argument("--corpus", type=Path, default=Path("data/corpus/fastapi"))
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--strict-labels", action="store_true", help="don't credit embedded docs_src examples")
    args = ap.parse_args()
    settings = get_settings()

    items = [g for g in load_golden(args.golden) if g.answerable]  # nothing to retrieve for the rest
    if not args.strict_labels:
        items = [expand_includes(g, args.corpus) for g in items]
    embedder = Embedder(settings.embed_model, settings.query_prefix)
    t = time.perf_counter()
    qvec = {g.id: embedder.query(g.q) for g in items}
    print(f"query embedding: {(time.perf_counter() - t) * 1000 / len(items):.0f}ms each (not in latencies below)")

    conn = await connect(settings.database_url)
    try:
        if args.sweep:
            await sweep(conn, items, qvec)
        else:
            qvec_raw = {g.id: embedder.query(g.q, prefix=False) for g in items}
            await compare(conn, items, qvec, qvec_raw)
    finally:
        await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
```

```bash
uv run python -m rag.eval_retrieval
```

My run (FastAPI 0.165.0 + distractors, your 40-question set):

```
query embedding: 5ms each (not in latencies below)
35 answerable questions; recall = answer in top k

method                     R@1   R@3   R@5  R@10   MRR   norma@5  parap@5  ident@5  p50ms  p95ms
dense (hnsw)              0.37  0.54  0.63  0.74  0.48      0.64     0.40     0.80    1.3    3.5
dense (exact)             0.37  0.54  0.63  0.74  0.48      0.64     0.40     0.80   11.5   12.5
dense, no query prefix    0.34  0.54  0.66  0.77  0.48      0.68     0.40     0.80    1.3    1.9
fts (OR + ts_rank)        0.26  0.43  0.51  0.63  0.37      0.48     0.40     0.80   13.5   45.9

top-5 hit by dense only: g06 g15 g16 g19 g22 g35
top-5 hit by fts only:   g13 g34
missed by both:          g01 g02 g04 g09 g10 g17 g18 g21 g26 g29 g32
union of both top-5s would hit 24/35 -> Ex3's hybrid search is after this
```

### How to read it

- **HNSW = exact on every metric, at about 9× lower latency** (1.3 vs 11.5 ms). At `ef_search=40` the index costs you nothing measurable here.
- **Dense beats FTS overall** (0.63 vs 0.51 R@5), and the per-kind columns show where:
  - **identifier: a tie (0.80).** bge has seen enough code to place identifiers sensibly. g35 (`RequestValidationError.body`) is even dense-only.
  - **g34 (`response_model_exclude_unset`) is FTS-only.** An exact long identifier is still keyword territory.
  - **paraphrase: both 0.40.** The model doesn't bridge "server boots" → "lifespan" any better than keyword search here. That's Ex5's query-rewrite job.
- **The query prefix doesn't help on this set** (0.66 vs 0.63 R@5, i.e. 1 question). With 35 questions, each one is worth 3 points; treat a 1-question difference as noise. The model card's advice is a default, and your eval is the judge.
- **FTS is the *slower* method here** (13.5 vs 1.3 ms p50). *Hypothesis:* an OR query matches a large share of rows, and `ts_rank` scores every match before `LIMIT` applies. To test it, run `EXPLAIN ANALYZE` on one query and look at the rows fed into the Sort.

### The misses (spend 15 minutes here; it's the most useful part)

Use the snippet in Troubleshooting ("What did it actually retrieve?") to print the top-5 for a missed question. In my run, the 11 misses fell into three buckets:

| Cause | Examples | Fix belongs in |
|---|---|---|
| **Label too narrow:** a correct chunk sits just outside the span | g17: `path-operation-configuration.md#L11-L29` shows `status_code=status.HTTP_201_CREATED`. g26: `handling-errors.md#L44-L70` shows the default `{"detail": ...}` body. | `golden.jsonl`, by the honest rule above |
| **Noise from `Doc()` windows:** FastAPI's giant parameter docstrings, split into `FastAPI.post (part 3/18)`-style chunks | g04 and g32: the top-5 is mostly `applications.py` / `routing.py` windows | Ex3 reranking; or excluding `Doc()` text in `chunking.py` |
| **Distractors and vocabulary mismatch** | g02: Starlette's `TestClient.__enter__` and `run_in_threadpool` beat `events.md`. g29: "answer right away" never reaches "background tasks". | Ex3 hybrid search + rerank; Ex5 query rewrite |

Ex1 called the `Doc()` windows "fine retrieval material". The eval says they're the single biggest source of noise. This is exactly why you measure.

---

## Step 9: The `ef_search` sweep, and `EXPLAIN`

```bash
uv run python -m rag.eval_retrieval --sweep
```

```
ef_search  index recall@10  golden R@10  p50ms  p95ms
        1            0.077         0.20    1.0    1.3
        5            0.423         0.60    1.0    1.1
       10            0.829         0.69    1.1    1.3
       20            0.903         0.71    1.2    1.7
       40            0.983         0.74    1.2    1.5
      100            1.000         0.74    1.4    1.7
      200            1.000         0.74   11.4   12.2
```

- **The curve:** index recall climbs steeply up to `ef_search=40` (the default), then flattens. Golden recall stops improving at 40, because past that point the misses are the embedder's, not the index's.
- **The cliff at 200:** latency jumps to the exact-scan number. Check why:

```bash
docker compose exec db psql -U rag -d rag -c "SET hnsw.ef_search = 100; EXPLAIN SELECT id FROM chunks ORDER BY embedding <=> (SELECT embedding FROM chunks LIMIT 1) LIMIT 10;"
#   ->  Index Scan using chunks_embedding_hnsw on chunks  (cost=1076.25..13662.36 ...)
docker compose exec db psql -U rag -d rag -c "SET hnsw.ef_search = 200; EXPLAIN SELECT id FROM chunks ORDER BY embedding <=> (SELECT embedding FROM chunks LIMIT 1) LIMIT 10;"
#   ->  Sort  (cost=1620.90..1641.20 ...)   <- full scan: the planner dropped the index
```

  pgvector's cost estimate grows with `ef_search`. At 200, a sort over 8k rows looks cheaper to the planner, so the "index recall 1.000" in that row is really just the exact scan. At millions of rows the planner would keep the index. At small scale, a benchmark can silently measure something other than what you think.

---

## Step 10: Tests

### `tests/test_eval.py`

```python
import pytest

from rag.eval_retrieval import first_hit, score
from rag.golden import expand_includes
from rag.models import Chunk, GoldItem, Span


def chunk(path: str, a: int, b: int) -> Chunk:
    return Chunk(path=path, start_line=a, end_line=b, kind="md", heading="h", text="x")


ITEM = GoldItem(id="g", q="how do I x?", kind="normal", gold=[Span(path="a.md", lines=(10, 20))])


def test_first_hit_is_rank_of_first_overlapping_chunk():
    results = [chunk("b.md", 10, 20), chunk("a.md", 1, 9), chunk("a.md", 15, 30), chunk("a.md", 10, 12)]
    assert first_hit(ITEM, results) == 3
    assert first_hit(ITEM, results[:2]) is None


def test_score_recall_at_k_and_mrr():
    s = score([1, 4, None, 2])
    assert s["R@1"] == 0.25 and s["R@3"] == 0.5 and s["R@5"] == 0.75 and s["R@10"] == 0.75
    assert s["MRR"] == pytest.approx((1 + 1 / 4 + 0 + 1 / 2) / 4)


def test_expand_includes_credits_embedded_examples(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs_src/body").mkdir(parents=True)
    (tmp_path / "docs_src/body/tutorial001.py").write_text("a = 1\nb = 2\nc = 3\n")
    (tmp_path / "docs/body.md").write_text(
        "# Body\n\ntext\n\n{* ../../docs_src/body/tutorial001.py hl[2] *}\n\n{* ../../docs_src/missing.py *}\n"
    )
    item = GoldItem(id="g", q="body?", kind="normal", gold=[Span(path="docs/body.md", lines=(1, 7))])
    out = expand_includes(item, tmp_path)
    assert [(s.path, s.lines) for s in out.gold] == [("docs/body.md", (1, 7)), ("docs_src/body/tutorial001.py", (1, 4))]
    narrow = item.model_copy(update={"gold": [Span(path="docs/body.md", lines=(1, 3))]})
    assert expand_includes(narrow, tmp_path) is narrow  # include outside the span: nothing added
```

### `tests/test_db.py`

```python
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
from rag.retrieve import dense, exact, sparse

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
    assert (await cur.fetchone())[0] == "40"
```

```bash
uv run pytest -q          # 30 passed (DB tests skip if Docker is down)
uv run pytest -m db -q    # only the 4 Postgres tests
```

**The fixture uses a throwaway *database*, not a schema.** My first version used `CREATE SCHEMA rag_test` + `SET search_path TO rag_test, public`, and it deleted the real `chunks` table. `load()` runs `DROP TABLE IF EXISTS chunks`, and while `rag_test` was still empty, that name resolved through `search_path` to `public.chunks`. Unqualified names plus `search_path` don't isolate anything; separate databases do.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Could not download model ... CERTIFICATE_VERIFY_FAILED` | Corporate TLS proxy: `embed.py` must import `truststore` and call `inject_into_ssl()` **before** importing fastembed |
| `DiskFull: could not resize shared memory segment` on `CREATE INDEX` | Missing `shm_size: 1g` in compose. Then `docker compose up -d` (recreates the container) and re-run `rag.index` |
| `relation "chunks" does not exist` | Run `uv run python -m rag.index` (about 4s with a warm cache) |
| `connection refused` on 5432 | `docker compose up -d --wait`; check `lsof -iTCP:5432` for another Postgres |
| Embedding much slower than about 30/s | Other CPU load; keep `batch_size=16` with length sorting. `parallel=` doesn't help here |
| Numbers differ slightly from mine | Expected if you reworded golden questions. Compare *methods* within your run, not with mine |

**What did it actually retrieve?** Save this as `debug_misses.py` in `week2/` and run `uv run python debug_misses.py`:

```python
import asyncio
from pathlib import Path

from rag.config import get_settings
from rag.db import connect
from rag.embed import Embedder
from rag.golden import expand_includes, load_golden
from rag.retrieve import dense


async def main(ids: set[str]) -> None:
    s = get_settings()
    emb, conn = Embedder(s.embed_model, s.query_prefix), await connect(s.database_url)
    for g in load_golden(Path("data/golden.jsonl")):
        if g.id in ids:
            g = expand_includes(g, Path("data/corpus/fastapi"))
            print(f"\n{g.id} {g.q}\n  gold: {[f'{sp.path}#L{sp.lines[0]}-L{sp.lines[1]}' for sp in g.gold]}")
            for c in await dense(conn, emb.query(g.q), 5):
                print(f"    {c.id}  [{c.heading}]")
    await conn.close()


asyncio.run(main({"g02", "g17", "g26"}))
```

---

## Check yourself

1. At `ef_search=10`, the index misses 17% of the true top-10 neighbours, yet golden R@10 only drops from 0.74 to 0.69. Why does losing neighbours hurt golden recall so much less?
2. Why does `plainto_tsquery` return nothing for most natural-language questions, and what does BM25 do differently by default?
3. Why must queries and passages be embedded by the *same* model? What breaks if you swap the model and keep old vectors (and how does `embed_cached` prevent it)?
4. Name one miss caused by labels, one by chunking, and one by the corpus. Which of them would reranking fix?
5. When would you add a `WHERE path NOT LIKE '%:%'` (FastAPI-only) filter, and why does filtering + HNSW need care? (Look up pgvector "iterative index scans".)

---

## Heads-up for Exercise 3

- **Hybrid search via Reciprocal Rank Fusion (RRF)** merges `dense` and `sparse` by rank: one SQL query with two CTEs, or two calls merged in Python. Target: beat the 24/35 union bound's R@5.
- **A cross-encoder reranker** (`TextCrossEncoder`, the same fastembed library) reads the question and chunk *together*. It should push down `Doc()` windows and Starlette look-alikes, the two biggest noise sources found above.

---

## Sources

- pgvector README: HNSW options, `hnsw.ef_search`, `SET LOCAL`, `maintenance_work_mem`, hybrid search — https://github.com/pgvector/pgvector
- pgvector-python: `register_vector_async`, binary `COPY` with `set_types` — https://github.com/pgvector/pgvector-python
- psycopg 3: async `COPY`, `AsyncConnection.transaction()` — https://www.psycopg.org/psycopg3/docs/basic/copy.html
- PostgreSQL full-text search: `plainto_tsquery`, `setweight`, `ts_rank` / `ts_rank_cd` — https://www.postgresql.org/docs/current/textsearch-controls.html
- FastEmbed: `TextEmbedding.embed`, cache dir, supported models — https://github.com/qdrant/fastembed
- BAAI/bge-small-en-v1.5 model card (query instruction, 512 tokens) — https://huggingface.co/BAAI/bge-small-en-v1.5
- Malkov & Yashunin, "Efficient and robust approximate nearest neighbor search using HNSW graphs" (2016) — https://arxiv.org/abs/1603.09320
- truststore (OS trust store for Python SSL) — https://truststore.readthedocs.io
