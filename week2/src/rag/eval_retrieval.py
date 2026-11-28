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
