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
