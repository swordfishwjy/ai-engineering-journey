"""Golden-set tools.

    uv run python -m rag.golden draft --n 8 --seed 1   # random chunks to write questions from
    uv run python -m rag.golden check [-v]             # validate data/golden.jsonl against corpus + chunks
"""

import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from pydantic import ValidationError

from .chunking import INCLUDE
from .ingest import load_chunks, show
from .models import Chunk, GoldItem, Span, overlaps

TARGET = {"normal": 25, "paraphrase": 5, "identifier": 5, "unanswerable": 5}


def load_golden(path: Path) -> list[GoldItem]:
    items, seen = [], set()
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = GoldItem.model_validate_json(line)
        except ValidationError as err:
            raise SystemExit(f"{path}:{n}: {err}") from err
        if item.id in seen:
            raise SystemExit(f"{path}:{n}: duplicate id {item.id!r}")
        seen.add(item.id)
        items.append(item)
    return items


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


def check(golden: list[GoldItem], chunks: list[Chunk], corpus: Path, verbose: bool = False) -> int:
    by_path: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        by_path[c.path].append(c)
    problems = 0
    for g in golden:
        for sp in g.gold:
            f = corpus / sp.path
            n_lines = len(f.read_text(encoding="utf-8").split("\n")) if f.is_file() else 0
            hits = [c for c in by_path[sp.path] if overlaps(c, sp)]
            if not f.is_file():
                msg = "file not in corpus"
            elif sp.lines[1] > n_lines:
                msg = f"line range past end of file ({n_lines} lines)"
            elif not hits:
                msg = "no chunk covers it (file excluded from ingest?)"
            else:
                msg = ""
            if msg:
                problems += 1
                print(f"✗ {g.id}: {sp.path}#L{sp.lines[0]}-L{sp.lines[1]}: {msg}")
                continue
            if len(hits) > 2:
                print(f"! {g.id}: answer spread over {len(hits)} chunks: narrow the span, or chunking split it")
            if verbose:
                lines = f.read_text(encoding="utf-8").split("\n")[sp.lines[0] - 1 : sp.lines[1]]
                print(f"\n{g.id} [{g.kind}] {g.q}\n  gold {sp.path}#L{sp.lines[0]}-L{sp.lines[1]}  "
                      f"chunks {[c.id for c in hits]}\n    " + "\n    ".join(lines[:8]))
    counts = Counter(g.kind for g in golden)
    print(f"\n{len(golden)} questions, {problems} problems")
    print("  " + "  ".join(f"{k} {counts[k]}/{v}" for k, v in TARGET.items()))
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["draft", "check"])
    ap.add_argument("--golden", type=Path, default=Path("data/golden.jsonl"))
    ap.add_argument("--chunks", type=Path, default=Path("data/chunks.jsonl"))
    ap.add_argument("--corpus", type=Path, default=Path("data/corpus/fastapi"))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    chunks = load_chunks(args.chunks)
    if args.cmd == "draft":
        for c in random.Random(args.seed).sample(chunks, args.n):
            show(c, max_lines=15)
    else:
        raise SystemExit(1 if check(load_golden(args.golden), chunks, args.corpus, args.verbose) else 0)


if __name__ == "__main__":
    main()
