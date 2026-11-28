"""Walk the corpus, chunk every file, write data/chunks.jsonl, print stats.

    uv run python -m rag.ingest                              # build + stats
    uv run python -m rag.ingest --show fastapi/routing.py    # eyeball one file's chunks
"""

import argparse
import random
import statistics
from collections import Counter
from collections.abc import Iterator
from fnmatch import fnmatch
from pathlib import Path

from .chunking import MAX_TOKENS, approx_tokens, chunk_markdown, chunk_python
from .models import Chunk

INCLUDE = ["docs/en/docs/**/*.md", "fastapi/**/*.py", "docs_src/**/*.py"]
EXCLUDE = [
    "docs/en/docs/release-notes.md",  # 740KB changelog: a third of all chunks, rarely the answer
    "docs/en/docs/reference/*",  # mkdocstrings stubs ("::: fastapi.APIRouter"); the real code is indexed
    "docs/en/docs/fastapi-people.md",
    "docs/en/docs/external-links.md",
    "docs/en/docs/newsletter.md",
    "docs/en/docs/management*.md",
    "docs/en/docs/*banner.md",
    "docs/en/docs/_llm-test.md",
    "docs/en/docs/translations.md",
]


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

def write_chunks(chunks: list[Chunk], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8")


def load_chunks(path: Path) -> list[Chunk]:
    return [Chunk.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def report(chunks: list[Chunk]) -> None:
    sizes = [approx_tokens(c.text) for c in chunks]
    deciles = statistics.quantiles(sizes, n=10)
    print(f"chunks: {len(chunks)} from {len({c.path for c in chunks})} files  {dict(Counter(c.kind for c in chunks))}")
    print(f"by source: {dict(Counter(c.path.split(':')[0] if ':' in c.path else 'fastapi' for c in chunks))}")
    print(f"~tokens: p10 {deciles[0]:.0f}  p50 {statistics.median(sizes):.0f}  p90 {deciles[-1]:.0f}  max {max(sizes)}")
    print(f"over MAX_TOKENS ({MAX_TOKENS}): {sum(s > MAX_TOKENS for s in sizes)}   "
          f"fixed-window parts: {sum('(part ' in c.heading for c in chunks)}")
    print(f"largest: {[c.id for c in sorted(chunks, key=lambda c: -len(c.text))[:3]]}")


def show(chunk: Chunk, max_lines: int = 12) -> None:
    body = chunk.text.split("\n")
    print(f"\n── {chunk.id}  [{chunk.heading}]  ~{approx_tokens(chunk.text)} tok")
    print("\n".join(body[:max_lines]) + (f"\n   … +{len(body) - max_lines} lines" if len(body) > max_lines else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=Path("data/corpus/fastapi"))
    ap.add_argument("--out", type=Path, default=Path("data/chunks.jsonl"))
    ap.add_argument("--show", metavar="PATH", help="print every chunk of one file instead of building")
    ap.add_argument("--sample", type=int, default=5, help="random chunks to print after building")
    ap.add_argument("--no-distractors", action="store_true", help="index FastAPI only")
    args = ap.parse_args()

    if args.show:
        name, _, rel = args.show.rpartition(":")
        root = args.corpus.parent / name if name else args.corpus
        for c in chunk_file(args.show, (root / rel).read_text(encoding="utf-8")):
            show(c, max_lines=6)
        return
    chunks = build_all(args.corpus, distractors=not args.no_distractors)

    write_chunks(chunks, args.out)
    print(f"wrote {args.out}")
    report(chunks)
    for c in random.Random(0).sample(chunks, args.sample):
        show(c)


if __name__ == "__main__":
    main()
