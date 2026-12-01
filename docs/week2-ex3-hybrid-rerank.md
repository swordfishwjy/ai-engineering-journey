# Week 2 · Exercise 3: Hybrid search (RRF) + cross-encoder rerank

> Fri, ~2–3h. Builds on Ex2's `chunks` table, retrievers and golden set. Still no LLM API.
> All numbers below were measured on the same corpus and golden set you have (FastAPI 0.165.0 + distractors, 8,118 chunks, 40 questions).

## Overview

### Goal

Ex2 showed that dense and FTS each miss questions the other one finds: their top-5 union hits 24/35. This exercise:

1. **Fuses the two lists** with Reciprocal Rank Fusion (RRF), in one SQL query.
2. **Reranks** the fused top 30 with a cross-encoder, which reads question and chunk *together*.
3. **Measures** whether each stage earns its latency.

### Done when

- One table: dense → hybrid → hybrid + rerank, with **R@3 and MRR** (plus R@1/5/10 and per-kind R@3).
- **Rerank latency** recorded (p50/p95 for 30 candidates).
- One sentence each on: what hybrid fixed, what rerank fixed, and what neither fixed.

### Pipeline

```
question ─┬─ embed ─→ HNSW top 50 (dense ranks) ──┐
          │                                       ├─ RRF: Σ 1/(60 + rank) ─→ top 30 ─→ cross-encoder ─→ top 5
          └─ tsquery → GIN top 50 (FTS ranks) ────┘        (one SQL query)        (candidates)     (Ex4 sends these)
```

### Key ideas (what to actually learn)

| Idea | One-liner |
|---|---|
| **RRF fuses by rank, not by score** | Cosine distance (0–2) and `ts_rank` (0–~1, unbounded-ish) aren't comparable. Ranks are. `1/(60 + rank)` makes rank 1 worth only ~2× rank 60, so a chunk found by *both* lists beats a chunk ranked first by one. |
| **Bi-encoder vs cross-encoder** | Bi-encoder (bge): question and chunk embedded *separately* → vectors can be precomputed and indexed → fast, but shallow. Cross-encoder: one forward pass over `[question] [SEP] [chunk]` → sees how words relate → accurate, but O(candidates) model calls per query and nothing to index. |
| **Retrieve wide, rerank narrow** | Cheap stage for recall (top 30 in ~8 ms), expensive stage for precision (30 pairs in ~500 ms). The reranker can only reorder; **its ceiling is the candidates' recall@30**. |
| **Measure every stage** | A reranker is not a free win. On this set, 3 of 5 models made results *worse* than no reranker at all. |

### Files

| File | Change |
|---|---|
| `src/rag/retrieve.py` | `dense()` default `ef_search` 40 → 100; add `HYBRID_SQL` + `hybrid()` |
| `src/rag/rerank.py` | **new**: `load()`, `rerank()` |
| `src/rag/eval_pipeline.py` | **new**: the comparison table |
| `tests/test_db.py` | +2 hybrid tests |
| `tests/test_rerank.py` | **new**: 2 tests with a fake encoder (no model download) |

No new dependencies: `TextCrossEncoder` ships in the `fastembed` (0.9.1) you already have.

### Time budget

| Step | Time |
|---|---|
| 0. Carry-over fix | 5 min |
| 1. Hybrid SQL | 40 min |
| 2. Reranker | 30 min |
| 3. Eval + reading the results | 45 min |
| 4. Experiments (optional) | 30 min |
| 5. Tests | 15 min |

---

## Step 0: Carry-over from Ex2: `ef_search` 40 → 100

Your Ex2 run showed HNSW at `ef_search=40` missing g24 and g37, which exact search finds at rank 1 (index recall 0.926; it's 0.994 at 100). At 8k rows, 100 costs ~0.2 ms. In `src/rag/retrieve.py`:

```python
async def dense(conn: psycopg.AsyncConnection, qvec: np.ndarray, k: int = 10, ef_search: int = 100) -> list[Chunk]:
    """Approximate nearest neighbours through the HNSW index (`<=>` = cosine distance).
    ef_search=100: at 40, this index missed 2 golden answers that exact found at rank 1."""
```

Re-run `uv run python -m rag.eval_retrieval`: `dense (hnsw)` should now equal `dense (exact)` (R@5 0.63, MRR 0.48). That's your new dense baseline.

---

## Step 1: Hybrid search with RRF (`src/rag/retrieve.py`, append)

```python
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
```

**How the query works, CTE by CTE**

| CTE | Does | Why it's written this way |
|---|---|---|
| `dense` | Top `pool` by cosine distance, numbered 1..pool | The inner `ORDER BY d LIMIT` is the shape HNSW can serve. `row_number()` runs *after*, over just those 50 rows. |
| `q` | The OR-rewritten tsquery | Same trick as `sparse()` in Ex2; a CTE because a cast can't be a `FROM` item. |
| `sparse` | Top `pool` by `ts_rank`, numbered | GIN finds the matches, `ts_rank` orders them. |
| `fused` | `FULL OUTER JOIN` on `id`, sum of `1/(60 + r)` | FULL OUTER keeps chunks found by only one side; `coalesce(..., 0)` gives the missing side zero. |
| final | Join back to `chunks` for the columns, best score first | `c.id` breaks ties deterministically (ties are common: rank 1 in one list = rank 1 in the other). |

**Worked example** (k = 60):

| chunk | dense rank | FTS rank | RRF score |
|---|---|---|---|
| A | 1 | — | 1/61 = 0.0164 |
| B | 3 | 2 | 1/63 + 1/62 = 0.0320 ← wins |
| C | — | 1 | 1/61 = 0.0164 |

Being found by *both* retrievers is worth about twice being first in one. That's the point: agreement between two very different methods is strong evidence.

**Check the dense side still uses HNSW.** Window functions and CTEs can hide an index from the planner, so verify:

```bash
docker compose exec -T db psql -U rag -d rag <<'EOF'
BEGIN; SET LOCAL hnsw.ef_search = 100;
EXPLAIN (COSTS OFF)
SELECT id, row_number() OVER (ORDER BY d)
FROM (SELECT id, embedding <=> (SELECT embedding FROM chunks LIMIT 1) AS d FROM chunks ORDER BY d LIMIT 50) s;
COMMIT;
EOF
#   WindowAgg
#     ->  Subquery Scan on s
#           ->  Limit
#                 ->  Index Scan using chunks_embedding_hnsw on chunks     <- good
```

**The `ef_search` cap (a silent bug worth knowing).** HNSW's candidate list *is* its result list, so it can never return more than `ef_search` rows (unless pgvector 0.8's `hnsw.iterative_scan` is on; it's off by default):

```bash
docker compose exec -T db psql -U rag -d rag -c "BEGIN; SET LOCAL hnsw.ef_search = 20; SELECT count(*) FROM (SELECT id FROM chunks ORDER BY embedding <=> (SELECT embedding FROM chunks LIMIT 1) LIMIT 50) s; COMMIT;"
#  count = 20     <- asked for 50
```

That's why `hybrid()` sets `ef_search = max(100, pool)`.

---

## Step 2: The reranker (`src/rag/rerank.py`, new)

```python
"""Cross-encoder reranking: reads (question, chunk) *together*, so it can tell
"Starlette's TestClient source" from "FastAPI's testing tutorial" where two separate embeddings can't.

Sync and CPU-bound, like embed.py: from async code (Ex4), call it via `asyncio.to_thread`.
"""

from collections.abc import Iterable
from typing import Protocol

import truststore

truststore.inject_into_ssl()  # corporate TLS proxy, as in embed.py

from fastembed.rerank.cross_encoder import TextCrossEncoder  # noqa: E402

from .models import Chunk  # noqa: E402

DEFAULT_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # 80MB; won the Ex3 bake-off (see the guide)


class CrossEncoder(Protocol):
    def rerank(self, query: str, documents: Iterable[str], batch_size: int = ...) -> Iterable[float]: ...


def load(model: str = DEFAULT_MODEL) -> TextCrossEncoder:
    return TextCrossEncoder(model_name=model)


def rerank(
    encoder: CrossEncoder, q: str, chunks: list[Chunk], top: int = 5, header: bool = True
) -> list[tuple[Chunk, float]]:
    """Score every candidate against the question, best first. Scores are raw logits:
    comparable within one model, not probabilities (Ex5 calibrates a threshold on them).

    header=True scores `path > heading` + text: the path is how the model tells FastAPI from Starlette."""
    texts = [c.embed_text() if header else c.text for c in chunks]
    # Length-sorted small batches: each batch pads to its longest pair (measured: 770 -> 530 ms for 30).
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    scores = [0.0] * len(texts)
    for i, s in zip(order, encoder.rerank(q, [texts[i] for i in order], batch_size=8), strict=True):
        scores[i] = float(s)
    return sorted(zip(chunks, scores, strict=True), key=lambda cs: cs[1], reverse=True)[:top]
```

**How it works**

- **`TextCrossEncoder.rerank(query, documents, batch_size=64)`** (fastembed 0.9.1) yields one float per document, in input order. Internally: tokenize `[CLS] query [SEP] doc [SEP]`, truncate to 512 tokens, one BERT forward pass, a single relevance logit.
- **Scores are logits** (MiniLM: roughly −11 … +10). Higher = more relevant. They mean nothing across models, and "0" is not "50% relevant".
- **Length-sorted batches of 8.** Same lesson as Ex2's embedder: a batch pads every pair to its longest one. One batch of 30 = 30 × the longest pair. Measured on 20 questions: batch 32 → 769 ms, batch 8 sorted → 532 ms, batch 4 → 498 ms.
- **Truncation doesn't bite.** Query + chunk pairs measured: median 251 tokens, p90 377, max 467 (the model limit is 512). Ex1's 350-token cap pays off here too.
- **The `CrossEncoder` Protocol** lets the tests pass a fake encoder (no 80MB download in CI). Structural typing: anything with a matching `.rerank()` fits.
- **`header=True`** is not a detail. See the ablation in Step 4: without the path, R@1 drops from 0.46 to 0.29.

The model downloads on first `load()` (80MB, same proxy as Ex2; set `FASTEMBED_CACHE_PATH=~/.cache/fastembed` if you haven't).

---

## Step 3: Evaluate the pipelines (`src/rag/eval_pipeline.py`, new)

```python
"""Ex3: candidates (dense / FTS / hybrid) -> cross-encoder rerank, graded on the golden set.

    uv run python -m rag.eval_pipeline                                    # MiniLM-L-6 reranker
    uv run python -m rag.eval_pipeline --model BAAI/bge-reranker-base     # 1GB, ~7x slower
    uv run python -m rag.eval_pipeline --no-header                        # rerank on raw text
"""

import argparse
import asyncio
import statistics
import time
from pathlib import Path

from . import rerank as rr
from .config import get_settings
from .db import connect
from .embed import Embedder
from .eval_retrieval import first_hit, p95, score
from .golden import expand_includes, load_golden
from .models import Chunk
from .retrieve import dense, hybrid, sparse

POOL = 30  # candidates handed to the reranker
TOP = 10  # every pipeline is scored on its top 10, so the columns are comparable
KINDS = ("normal", "paraphrase", "identifier")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", type=Path, default=Path("data/golden.jsonl"))
    ap.add_argument("--corpus", type=Path, default=Path("data/corpus/fastapi"))
    ap.add_argument("--model", default=rr.DEFAULT_MODEL)
    ap.add_argument("--no-header", action="store_true", help="rerank on chunk text only, without 'path > heading'")
    args = ap.parse_args()
    settings = get_settings()

    golden = [expand_includes(g, args.corpus) for g in load_golden(args.golden)]  # unanswerables too: Ex5 preview
    items = [g for g in golden if g.answerable]
    embedder = Embedder(settings.embed_model, settings.query_prefix)
    qvec = {g.id: embedder.query(g.q) for g in golden}
    encoder = rr.load(args.model)

    # 1. Candidates: three retrievers, top POOL each
    cands: dict[str, dict[str, list[Chunk]]] = {"dense": {}, "fts": {}, "hybrid": {}}
    ms: dict[str, list[float]] = {"dense": [], "fts": [], "hybrid": [], f"rerank {POOL}": []}
    conn = await connect(settings.database_url)
    try:
        for g in golden:
            for name, search in (
                ("dense", lambda: dense(conn, qvec[g.id], POOL)),
                ("fts", lambda: sparse(conn, g.q, POOL)),
                ("hybrid", lambda: hybrid(conn, qvec[g.id], g.q, POOL)),
            ):
                t = time.perf_counter()
                cands[name][g.id] = await search()
                ms[name].append((time.perf_counter() - t) * 1000)
    finally:
        await conn.close()

    # 2. Rerank the dense and hybrid pools
    reranked: dict[str, dict[str, list[tuple[Chunk, float]]]] = {"dense": {}, "hybrid": {}}
    for name, out in reranked.items():
        for g in golden:
            t = time.perf_counter()
            out[g.id] = rr.rerank(encoder, g.q, cands[name][g.id], top=TOP, header=not args.no_header)
            ms[f"rerank {POOL}"].append((time.perf_counter() - t) * 1000)

    # 3. One table
    pipelines = {
        "dense": lambda g: cands["dense"][g.id][:TOP],
        "fts": lambda g: cands["fts"][g.id][:TOP],
        "hybrid (RRF)": lambda g: cands["hybrid"][g.id][:TOP],
        "dense + rerank": lambda g: [c for c, _ in reranked["dense"][g.id]],
        "hybrid + rerank": lambda g: [c for c, _ in reranked["hybrid"][g.id]],
    }
    print(f"{len(items)} answerable questions; reranker {args.model}{' (no header)' if args.no_header else ''}\n")
    print(f"{'pipeline':16} {'R@1':>5} {'R@3':>5} {'R@5':>5} {'R@10':>5} {'MRR':>5}   " + " ".join(f"{k[:4]}@3" for k in KINDS))
    ranks: dict[str, list[int | None]] = {}
    for name, top in pipelines.items():
        ranks[name] = [first_hit(g, top(g)) for g in items]
        s = score(ranks[name])
        by_kind = [score([r for r, g in zip(ranks[name], items) if g.kind == k])["R@3"] for k in KINDS]
        print(f"{name:16} " + " ".join(f"{s[m]:5.2f}" for m in ("R@1", "R@3", "R@5", "R@10", "MRR"))
              + "   " + " ".join(f"{x:6.2f}" for x in by_kind))

    ceiling = {n: sum(first_hit(g, cands[n][g.id]) is not None for g in items) / len(items) for n in cands}
    print(f"\nrecall@{POOL} of the candidates (the reranker's ceiling): " + "  ".join(f"{n} {v:.2f}" for n, v in ceiling.items()))
    print("latency p50/p95 ms: " + "  ".join(f"{n} {statistics.median(v):.1f}/{p95(v):.1f}" for n, v in ms.items()))

    # 4. What the reranker changed (hybrid -> hybrid + rerank)
    before, after = ranks["hybrid (RRF)"], ranks["hybrid + rerank"]
    moved = [(g.id, a, b) for g, a, b in zip(items, before, after) if a != b]
    print("\nrerank moved up:  ", " ".join(f"{i}({a}->{b})" for i, a, b in moved if (b or 99) < (a or 99)))
    print("rerank moved down:", " ".join(f"{i}({a}->{b})" for i, a, b in moved if (b or 99) > (a or 99)))
    print("not in top 10:    ", " ".join(g.id for g, b in zip(items, after) if b is None))

    # 5. Ex5 preview: can the top rerank score tell "answerable" from "not in the corpus"?
    top_score = {g.id: reranked["hybrid"][g.id][0][1] for g in golden}
    ans = sorted(top_score[g.id] for g in items)
    print(f"\ntop rerank score, answerable: min {ans[0]:.1f}  p10 {ans[len(ans) // 10]:.1f}  median {statistics.median(ans):.1f}")
    print("top rerank score, unanswerable: " + "  ".join(f"{g.id} {top_score[g.id]:.1f}" for g in golden if not g.answerable))


if __name__ == "__main__":
    asyncio.run(main())
```

**Design notes**

- **Retrieval first, reranking second.** All SQL runs on one connection, then the connection closes, then the CPU-heavy reranking runs. No connection sits idle for a minute.
- **Every pipeline is scored on its top 10**, so MRR means the same thing in every row (MRR@10).
- **`lambda: dense(conn, qvec[g.id], POOL)` inside the loop** is safe here: each lambda is called immediately in the same iteration, before `g` changes. (Late binding only bites when you store lambdas and call them later.)
- **The unanswerable questions are retrieved and reranked too.** They're excluded from recall (nothing to find) but their top score is the Ex5 preview.

```bash
uv run python -m rag.eval_pipeline     # ~1 min: 80 rerank calls x ~0.5 s
```

My run:

```
35 answerable questions; reranker Xenova/ms-marco-MiniLM-L-6-v2

pipeline           R@1   R@3   R@5  R@10   MRR   norm@3 para@3 iden@3
dense             0.37  0.54  0.63  0.74  0.48     0.52   0.40   0.80
fts               0.26  0.43  0.51  0.63  0.37     0.36   0.40   0.80
hybrid (RRF)      0.43  0.63  0.71  0.80  0.55     0.60   0.40   1.00
dense + rerank    0.46  0.66  0.77  0.77  0.57     0.68   0.20   1.00
hybrid + rerank   0.46  0.66  0.77  0.80  0.57     0.68   0.20   1.00

recall@30 of the candidates (the reranker's ceiling): dense 0.91  fts 0.80  hybrid 0.91
latency p50/p95 ms: dense 1.9/2.8  fts 13.2/42.2  hybrid 8.0/10.7  rerank 30 519.9/630.4

rerank moved up:   g04(5->2) g06(2->1) g11(8->3) g16(None->4) g17(6->5) g19(3->1) g21(4->1) g24(2->1) g26(9->5)
rerank moved down: g09(2->10) g10(1->2) g13(4->None) g15(2->3) g28(1->2) g31(1->5)
not in top 10:     g01 g02 g13 g18 g22 g29 g32

top rerank score, answerable: min -6.8  p10 -1.5  median 4.1
top rerank score, unanswerable: g05 -7.4  g30 -0.7  g38 -8.0  g39 4.4  g40 3.5
```

### How to read it

**Noise floor first:** 35 questions → each one is worth 0.029. A 0.03 difference is *one question*. Treat anything under ~0.06 as "probably the same".

1. **Hybrid is the big, cheap win.** R@3 0.54 → 0.63 (+3 questions), MRR 0.48 → 0.55, for ~6 ms more than dense. **Identifier R@3 hits 1.00**: FTS contributes exact-token matches (g34 `response_model_exclude_unset`) that dense misses, and RRF keeps dense's conceptual wins (g16 async vs def).
2. **Rerank adds less than you'd expect.** R@3 0.63 → 0.66 is one question; R@5 0.71 → 0.77 is two. It moved 9 answers up and 6 down. It's a real improvement in R@1/R@5 and MRR, but it costs ~520 ms per query, **65× the retrieval itself**.
3. **After reranking, dense and hybrid candidates tie.** Both pools have recall@30 = 0.91, and the reranker reorders them into nearly the same top 10. Hybrid's value here is (a) the no-rerank path and (b) R@10, where it still leads (0.80 vs 0.77). On a corpus with more exact identifiers, expect hybrid candidates to matter more *(speculation)*.
4. **Paraphrase got worse with rerank** (0.40 → 0.20, one question of five). MS MARCO rerankers are trained on web search queries and passages; "server boots" → "lifespan" style vocabulary gaps aren't what they learned. That's Ex5's query-rewrite job.
5. **The ceiling:** hybrid's top 30 has recall 0.91, so 3 questions never reach the reranker. No reranker can fix those. Fixes live upstream: chunking, labels, or query rewrite.

**The misses that remain** (`not in top 10`): same buckets as Ex2. Use `uv run python debug_misses.py g01 g02 g18 g32` to look. In Ex2, g02 lost to Starlette distractors and g32 to `Doc()` windows; g22/g29 are vocabulary gaps (only the 1GB reranker pulls them into the top 10, see below). Classify g01, g13 and g18 yourself.

---

## Step 4: Experiments (optional, but this is where the intuition comes from)

### Which reranker? (hybrid top 30 → rerank, same golden set)

```bash
uv run python -m rag.eval_pipeline --model Xenova/ms-marco-MiniLM-L-12-v2
uv run python -m rag.eval_pipeline --model jinaai/jina-reranker-v1-tiny-en
```

| reranker | size | R@1 | R@3 | R@5 | R@10 | MRR | rerank p50 |
|---|---|---|---|---|---|---|---|
| *none (hybrid RRF)* | — | 0.43 | 0.63 | 0.71 | 0.80 | 0.55 | — |
| **MiniLM-L-6** (default) | 80MB | **0.46** | 0.66 | **0.77** | 0.80 | **0.57** | **520 ms** |
| MiniLM-L-12 | 120MB | 0.40 | 0.63 | 0.71 | 0.83 | 0.52 | 1,056 ms |
| jina-reranker-v1-tiny-en | 130MB | 0.26 | 0.57 | 0.66 | 0.80 | 0.43 | 436 ms |
| jina-reranker-v1-turbo-en | 150MB | 0.37 | 0.51 | 0.63 | 0.77 | 0.48 | 636 ms |
| bge-reranker-base | 1.04GB | 0.31 | **0.69** | **0.77** | **0.86** | 0.52 | 3,490 ms |
| MiniLM-L-6, `--no-header` | 80MB | 0.29 | 0.57 | 0.66 | 0.77 | 0.45 | — |

What this says:

- **Bigger isn't better at the top.** L-12 is 2× slower than L-6 and worse at R@1. The jina models make things *worse* than no reranker. Model cards and leaderboards (MS MARCO, BEIR) don't predict performance on *your* corpus; your 35 questions do.
- **bge-reranker-base wins recall, loses precision.** Best R@3 and R@10, and it's the only model that rescues g22 and g29 (vocabulary gaps), but R@1 drops to 0.31, at 7× L-6's latency. For an interactive endpoint, 3.5 s of CPU per question is a non-starter; for an offline/batch pipeline it might be the right pick.
- **The `path > heading` header matters more than the model choice.** Without it, L-6 drops from R@1 0.46 to 0.29. The path is how the model tells `fastapi/...` from `starlette:...` and `docs/en/docs/tutorial/...` from `pydantic:...`. Same lesson as Ex1's `embed_text()`: metadata in the text is a cheap, strong signal.

### Hybrid knobs: pool size and RRF k (no reranker, R@k on the fused top 30)

| pool per side | rrf_k | R@1 | R@3 | R@5 | R@10 | MRR | R@30 |
|---|---|---|---|---|---|---|---|
| 10 | 60 | 0.40 | 0.51 | 0.57 | 0.74 | 0.49 | 0.80 |
| 30 | 60 | 0.43 | 0.60 | 0.66 | 0.74 | 0.54 | 0.86 |
| **50** | **60** | **0.43** | **0.63** | **0.71** | **0.80** | **0.56** | **0.91** |
| 100 | 60 | 0.43 | 0.60 | 0.69 | 0.80 | 0.55 | 0.89 |
| 50 | 1 | 0.37 | 0.54 | 0.60 | 0.80 | 0.49 | 0.91 |
| 50 | 10 | 0.40 | 0.57 | 0.63 | 0.77 | 0.52 | 0.94 |
| 50 | 200 | 0.43 | 0.63 | 0.69 | 0.80 | 0.56 | 0.91 |

- **Pool 50** is the sweet spot here; 100 adds FTS long-tail noise (and is within noise of 50).
- **k = 60 is robust.** Small k (1, 10) lets one list's rank 1 dominate, which throws away the "found by both" signal. Large k (200) flattens everything and still works. This is why nobody tunes k: the original RRF paper picked 60 and it holds up across datasets.

To reproduce the sweep, loop over `hybrid(conn, qvec, q, 30, pool=..., rrf_k=...)` with `first_hit` + `score`, the same way `eval_retrieval.sweep()` does.

### Ex5 preview: can the rerank score detect "not in the corpus"?

From the run above:

| | top rerank score |
|---|---|
| answerable | min −6.8, p10 −1.5, median 4.1 |
| g38 Celery Beat · g05 Kafka | −8.0 · −7.4 → clearly "nothing relevant" |
| g30 rate limiting | −0.7 → gray zone |
| g40 AWS Lambda/Mangum · g39 Alembic | 3.5 · 4.4 → **look answerable** |

g39 and g40 score like real answers. *Hypothesis:* the corpus has topically close chunks (SQLModel's docs talk about tables and migrations; FastAPI's deployment docs talk about cloud providers), and a relevance model scores "on-topic" — not "contains the answer". So a single threshold can catch 2 of 5 unanswerables without refusing real questions. That's why Ex5 has a gray zone with an LLM grader, not just a cutoff.

---

## Step 5: Tests

### `tests/test_db.py` (changed)

Import `hybrid` alongside the others:

```python
from rag.retrieve import dense, exact, hybrid, sparse
```

Append:

```python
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
```

The comment on the first test is a real failure I hit: with the query "cross origin requests", `requests` stems to `request`, which also matches the heading "Request Body". Then body is in *both* lists with exactly cors's score, and the `c.id` tie-break puts body first. Test data for ranking needs to be checked against the tokenizer, not just your eyes.

### `tests/test_rerank.py` (new)

```python
from rag.models import Chunk
from rag.rerank import rerank


class FakeEncoder:
    """Scores by how often 'cors' appears: no model download, deterministic."""

    def rerank(self, query, documents, batch_size=8):
        return [d.lower().count("cors") for d in documents]


def chunk(path: str, text: str) -> Chunk:
    return Chunk(path=path, start_line=1, end_line=2, kind="md", heading="h", text=text)


def test_rerank_orders_by_score_and_keeps_scores_on_the_right_chunk():
    # lengths and scores disagree, so a bug in un-sorting the length-sorted batches would show
    chunks = [chunk("a.md", "cors " * 3), chunk("b.md", "a long chunk about something else entirely"), chunk("c.md", "cors")]
    out = rerank(FakeEncoder(), "cors?", chunks, top=2, header=False)
    assert [(c.path, s) for c, s in out] == [("a.md", 3.0), ("c.md", 1.0)]


def test_header_lets_the_model_see_the_path():
    chunks = [chunk("starlette:cors.py", "x"), chunk("docs/other.md", "x")]
    [(top, score)] = rerank(FakeEncoder(), "cors?", chunks, top=1)
    assert top.path == "starlette:cors.py" and score == 1.0
```

```bash
uv run pytest -q          # 34 passed
```

The first rerank test targets the riskiest line in `rerank()`: mapping scores from length-sorted order back to the original chunks. If that's off by a permutation, every downstream number is silently wrong and nothing crashes.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `hybrid()` returns fewer than `k` rows | Both lists together had fewer than `k` distinct chunks (very rare with pool 50), or you removed the `ef_search` line and HNSW capped the dense side |
| `EXPLAIN` shows `Seq Scan` + `Sort` in the dense CTE | The `ORDER BY ... LIMIT` moved outside the subquery, or `ef_search` ≥ ~200 (Ex2's planner cliff) |
| Rerank takes seconds per query | Wrong model (bge-reranker-base is 3.5 s), `batch_size` left at 64, or another CPU-heavy process running |
| Reranked results look random | Scores misaligned with chunks: run `test_rerank.py`. Or `header=False` |
| `CERTIFICATE_VERIFY_FAILED` downloading the reranker | `rerank.py` must call `truststore.inject_into_ssl()` before importing fastembed (same as `embed.py`) |
| Numbers differ from mine by 0.03 | One question. Compare pipelines within *your* run |

---

## Check yourself

1. Why can't you just add the cosine similarity and the `ts_rank` score together instead of using RRF?
2. A chunk is rank 1 in dense and absent from FTS. Another is rank 20 in both. Which wins with k = 60? With k = 1?
3. Why can't a cross-encoder be used as the *first* stage over all 8,118 chunks? Estimate its latency from the numbers above.
4. After reranking, dense and hybrid candidates give the same R@3. Does that make hybrid useless? When would it matter?
5. Your reranker moved g09 from rank 2 to rank 10. How would you find out why? (Hint: `debug_misses.py`, then read the two chunks the reranker preferred.)
6. g39 (Alembic) scores 4.4, above the answerable median. What does that tell you about using "relevance" as a proxy for "answerability"?

<details><summary>Answers</summary>

1. Different scales and distributions: cosine distance clusters in a narrow band, `ts_rank` depends on term counts and document length. Any weighted sum needs normalization that drifts per query. Ranks are always 1..n.
2. k = 60: rank 1 alone = 1/61 = 0.0164; rank 20 in both = 2/80 = 0.025 → the "both" chunk wins. k = 1: 1/2 = 0.5 vs 2/21 = 0.095 → rank 1 alone wins. Small k = "trust the top of each list"; large k = "trust agreement".
3. ~520 ms per 30 pairs ≈ 17 ms per pair → 8,118 pairs ≈ 140 s per question. And nothing can be precomputed, because every score depends on the question.
4. No: hybrid alone beats dense by +0.09 R@3 at ~6 ms, it's what you'd ship if rerank latency is too high, and it has better R@10. With rerank it matters when one retriever's top 30 misses the answer entirely (more exact-identifier questions, error strings, version numbers).
5. Print the reranked top 10 with scores for g09; read the chunks above the gold one. Usually it's a chunk that's on-topic but not the answer, or a distractor whose path the model didn't penalize.
6. A relevance model scores "is this passage about the question's topic", not "does it contain the answer". Answerability needs either a calibrated threshold that accepts some misses, or a second judge (Ex5's grader).

</details>

---

## Heads-up for Exercise 4 (Saturday)

- **`hybrid()` → `rerank(top=5)` is the retrieval for `POST /v1/rag/ask`.** Both are already async-friendly: `hybrid` is async, `rerank` is sync and goes through `asyncio.to_thread`.
- **Load the reranker once** (app lifespan), not per request: model load is seconds.
- **The 5 reranked chunks become Claude `search_result` blocks** with `source = chunk.id` (`path#Lx-Ly`): the ids you've been scoring all week are the citations.
- **Budget:** ~10 ms retrieval + ~500 ms rerank + LLM time. The SSE `retrieval` event can go out before the LLM starts.

---

## Sources

- Cormack, Clarke & Büttcher, "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods" (SIGIR 2009): the k = 60 constant
- pgvector README: hybrid search with full-text search + RRF, HNSW `ef_search`, iterative index scans (0.8.0) — https://github.com/pgvector/pgvector
- fastembed (0.9.1) README and supported-models notebook: `TextCrossEncoder`, `rerank()` — https://github.com/qdrant/fastembed
- Nogueira & Cho, "Passage Re-ranking with BERT" (2019): the cross-encoder reranking setup
- MS MARCO MiniLM cross-encoders (sentence-transformers): https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2
- PostgreSQL docs: window functions, `FULL OUTER JOIN`, text search ranking (`ts_rank`)
