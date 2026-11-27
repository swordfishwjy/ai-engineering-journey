# Week 2 · Exercise 1: Ingest, Chunk, Golden Set (Mon–Tue, ~4h)

> Plan mapping: Week 2 / Mon–Tue / Exercise 1 (`docs/current-week.md`, `docs/week2-plan.md`).
>
> This step needs no LLM API and no embeddings: only the standard library plus Pydantic. Every code block below was run against FastAPI **0.165.0**:
> - **23 tests pass**;
> - the corpus becomes **2,743 chunks from 574 files**;
> - every chunk fits bge-small's 512-token limit (measured with its real tokenizer: max 510).

---

## Overview

### Goal

Turn a repo into **citable chunks**, and write the **exam** that every later stage (Ex2–Ex5) gets graded on.

- **Chunks:** each one carries `path`, `start_line`, `end_line`, a `heading` breadcrumb, and cleaned `text`. Its id `path#Lx-Ly` *is* the citation.
- **Golden set:** 40 questions, each labeled with the line range(s) that answer it.

### Done when

- [ ] `uv run python -m rag.ingest` writes `data/chunks.jsonl` and prints sane stats
- [ ] `--show <file>` output looks like a human would have split it
- [ ] `data/golden.jsonl` has 40 questions (25 normal / 5 paraphrase / 5 identifier / 5 unanswerable)
- [ ] `uv run python -m rag.golden check` → `0 problems`
- [ ] `uv run pytest -q` → all green

### Pipeline

```mermaid
flowchart LR
    R[FastAPI repo<br/>pinned 0.165.0] --> W[iter_files<br/>include / exclude globs]
    W -->|.md| CM[clean_markdown<br/>same line count] --> SM[split on # ## ###<br/>skip code fences]
    W -->|.py| SP[small file? keep whole<br/>else ast: def / class]
    SM --> M[merge tiny sections]
    SP --> M
    M --> BIG{> 350 tokens?}
    BIG -->|class| SP2[split into methods]
    BIG -->|other| WIN[line windows<br/>+ 3-line overlap]
    BIG -->|no| OUT
    SP2 --> OUT
    WIN --> OUT[(chunks.jsonl)]
    OUT --> CHK[golden check]
    G[golden.jsonl<br/>40 Qs, line-range labels] --> CHK
```

### Key ideas (what to actually learn)

1. **Line numbers are the contract.** Cleaning may change a line's content but never the number of lines. Then a chunk's `start_line`/`end_line` are real file lines, and Saturday's citations can be verified.
2. **Split on structure first, size second.**
   - A heading or a `def` is where a human would cut.
   - Fixed-size windows are the fallback for whatever is still too big.
   - Overlap exists only to protect against the arbitrary cuts that windows make.
3. **Chunk size is measured in the *embedder's* tokens.** bge-small silently truncates past 512, and a truncated tail is invisible to search. Hence `MAX_TOKENS = 350` (estimated), which was checked against the real tokenizer.
4. **Embed with context, show without it.** `embed_text()` prepends `path > heading`, so a chunk that just says "set it to `True`" still knows what it's about.
5. **The golden set is the most valuable file this week.**
   - Labels are line ranges, not chunk ids, so you can re-chunk freely and re-grade.
   - Unanswerable questions are what Sunday's refusal logic will be calibrated on.

### Files

```
week2/
  pyproject.toml
  .gitignore                 # + data/corpus/, data/chunks.jsonl
  data/
    corpus/fastapi/          # git clone, pinned (not committed)
    chunks.jsonl             # generated (not committed)
    golden.jsonl             # hand-written (committed)
  src/rag/
    __init__.py              # empty
    models.py                # Chunk, Span, GoldItem, overlaps()
    chunking.py              # clean + split Markdown / Python
    ingest.py                # CLI: build chunks.jsonl, stats, --show
    golden.py                # CLI: draft, check
  tests/
    test_chunking.py
    test_golden.py
```

### Time budget

| Step | What | Time |
|---|---|---|
| 0 | Project + pinned corpus | 15m |
| 1–2 | Models + chunker | 75m |
| 3 | Ingest + eyeballing output | 30m |
| 4–5 | Golden tools + **writing 40 questions** | 90m |
| 6 | Tests | 30m |

---

## Step 0: Project and pinned corpus

**1. Create the project and rename the package**

```bash
cd ~/ai-engineering-journey
uv init --package week2 && cd week2
mv src/week2 src/rag
```

**2. Edit `pyproject.toml` before adding any dependency.** `uv add` builds the project, and the build still looks for `src/week2/`.

- Delete the `[project.scripts]` block.
- Empty `src/rag/__init__.py`.
- Add the following (the same pattern as Week 1's `module-name = "app"`):

```toml
[tool.uv.build-backend]
module-name = "rag"

[tool.pytest.ini_options]
testpaths = ["tests"]
```

**3. Add dependencies and clone the corpus**

```bash
uv add pydantic
uv add --dev pytest
git clone --depth 1 --branch 0.165.0 https://github.com/fastapi/fastapi data/corpus/fastapi
```

**4. Create `week2/.gitignore`.** Inside an existing repo, `uv init` skips git setup and doesn't write one.

```
.venv/
__pycache__/
data/corpus/
data/chunks.jsonl
```

**Why pin the tag:** golden labels are line numbers. If you `git pull` a newer FastAPI, lines shift and the labels silently point at the wrong text. Pinning makes the exam reproducible.

> If you ran `uv add` before step 2, it fails with `Expected a Python module at: src/week2/__init__.py`. Make the step 2 edit and re-run it; nothing else needs undoing.
> If your shell still has Week 1's venv active, `uv` warns that `VIRTUAL_ENV ... does not match`. Run `deactivate`, or ignore the warning: `uv run` uses `week2/.venv` either way.

---

## Step 1: Data shapes (`src/rag/models.py`)

```python
"""Data shapes shared by every Week 2 stage: chunks (what we index) and golden questions (how we grade)."""

from typing import Literal, Self

from pydantic import BaseModel, Field, computed_field, model_validator


class Chunk(BaseModel):
    path: str  # posix path relative to the corpus root, e.g. "fastapi/routing.py"
    start_line: int = Field(ge=1)  # 1-based, inclusive: what a citation points at
    end_line: int = Field(ge=1)
    kind: Literal["md", "py"]
    heading: str  # "Request Body > Create your data model" | "APIRouter.add_api_route"
    text: str  # cleaned text: what the LLM reads and the user sees

    @computed_field
    @property
    def id(self) -> str:
        return f"{self.path}#L{self.start_line}-L{self.end_line}"

    def embed_text(self) -> str:
        """What gets embedded (Ex2): a context header makes 'set it to True' findable."""
        return f"{self.path} > {self.heading}\n\n{self.text}"


class Span(BaseModel):
    path: str
    lines: tuple[int, int]  # 1-based, inclusive

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not 1 <= self.lines[0] <= self.lines[1]:
            raise ValueError(f"bad line range {self.lines}")
        return self


QuestionKind = Literal["normal", "paraphrase", "identifier", "unanswerable"]


class GoldItem(BaseModel):
    id: str
    q: str = Field(min_length=5)
    kind: QuestionKind
    gold: list[Span] = []  # any one span retrieved = hit

    @model_validator(mode="after")
    def _gold_matches_kind(self) -> Self:
        if (self.kind == "unanswerable") != (not self.gold):
            raise ValueError("unanswerable questions have no gold spans; all others need at least one")
        return self

    @property
    def answerable(self) -> bool:
        return self.kind != "unanswerable"


def overlaps(chunk: Chunk, span: Span) -> bool:
    """Hit test. Labels are line ranges, not chunk ids, so re-chunking never invalidates the golden set."""
    return chunk.path == span.path and chunk.start_line <= span.lines[1] and span.lines[0] <= chunk.end_line
```

**How it works**

- **`Chunk.id`** is a `computed_field`, so it's written into the JSONL (Ex2 uses it as the primary key). On load, Pydantic ignores the extra `id` key and recomputes it.
- **`Span`** stores **inclusive, 1-based** line ranges, the same convention as your editor and GitHub's `#L10-L42`.
- **`GoldItem` validator:** "unanswerable ⇔ no gold". A typo like forgetting the gold span fails at load time, not as a mysterious 0% recall in Ex2.
- **`overlaps()`** is the whole grading rule: a retrieved chunk is a hit if it touches any gold span. Ex2's `eval_retrieval.py` imports it.

---

## Step 2: The chunker (`src/rag/chunking.py`)

```python
"""Structure-aware chunking: Markdown by heading, Python by top-level def/class.

Invariant: cleaning may change what a line says, never how many lines there are.
So every chunk keeps the file's real line numbers, and a citation `path#L10-L42` opens the right place.
"""

import ast
import html
import re
from dataclasses import dataclass

from .models import Chunk

MAX_TOKENS = 350  # estimated; bge-small-en-v1.5 truncates at 512 of *its* tokens (measured max here: ~510)
MIN_TOKENS = 50  # smaller sections merge into a neighbour ("## Recap" + 2 lines is not worth a vector)
OVERLAP_LINES = 3  # fixed-window fallback only: a sentence cut at a boundary survives whole in one window
SPLIT_LEVEL = 3  # Markdown: split on #, ##, ###; deeper headings stay inside their parent
CHARS_PER_TOKEN = 3.5  # rough; code tokenizes denser than prose


def approx_tokens(s: str) -> int:
    return round(len(s) / CHARS_PER_TOKEN)


def read_lines(text: str) -> list[str]:
    # Not str.splitlines(): it also splits on \x0c, \x1c,  ... which editors and GitHub don't,
    # and every line number after such a character would be off.
    return text.replace("\r\n", "\n").split("\n")


@dataclass
class Section:
    start: int  # 1-based, inclusive
    end: int
    heading: str
    node: ast.AST | None = None  # Python only: lets an oversized class be re-split into its methods


def size(lines: list[str], s: Section) -> int:
    return approx_tokens("\n".join(lines[s.start - 1 : s.end]))


def merge_small(secs: list[Section], lines: list[str]) -> list[Section]:
    """Fold a section under MIN_TOKENS into its neighbour, if the result still fits."""
    out: list[Section] = []
    for s in secs:
        if out:
            prev = out[-1]
            a, b = size(lines, prev), size(lines, s)
            if (a < MIN_TOKENS or b < MIN_TOKENS) and a + b <= MAX_TOKENS:
                # A tiny *first* part is usually a bare parent heading: the child's heading is more specific.
                out[-1] = Section(prev.start, s.end, s.heading if a < MIN_TOKENS else prev.heading)
                continue
        out.append(s)
    return out


def windows(sec: Section, lines: list[str]) -> list[Section]:
    """Fallback for a section that is still too big: pack whole lines up to MAX_TOKENS,
    prefer cutting at a blank line in the back half, overlap OVERLAP_LINES with the previous window."""
    budget = MAX_TOKENS * CHARS_PER_TOKEN
    out: list[Section] = []
    start = sec.start
    while True:
        end, used = start, 0
        while end <= sec.end and (end == start or used + len(lines[end - 1]) + 1 <= budget):
            used += len(lines[end - 1]) + 1
            end += 1
        end -= 1  # last line that fit (a single over-long line still gets its own window)
        if end < sec.end:
            mid = start + (end - start) // 2
            end = next((i for i in range(end, mid, -1) if not lines[i - 1].strip()), end)
        out.append(Section(start, end, sec.heading))
        if end >= sec.end:
            break
        start = max(end + 1 - OVERLAP_LINES, start + 1)
    if len(out) > 1:
        for i, w in enumerate(out, 1):
            w.heading = f"{sec.heading} (part {i}/{len(out)})"
    return out


def to_chunks(path: str, kind: str, lines: list[str], secs: list[Section]) -> list[Chunk]:
    """Trim blank edges (so citations point at content) and drop empty sections."""
    out = []
    for s in secs:
        start, end = s.start, s.end
        while start <= end and not lines[start - 1].strip():
            start += 1
        while end >= start and not lines[end - 1].strip():
            end -= 1
        if start <= end:
            text = "\n".join(lines[start - 1 : end])
            out.append(Chunk(path=path, start_line=start, end_line=end, kind=kind, heading=s.heading, text=text))
    return out


# ---------------- Markdown ----------------

FENCE = re.compile(r"^\s*(```|~~~)")
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
ANCHOR = re.compile(r"\s*\{\s*#[\w-]+\s*\}\s*$")  # "# First Steps { #first-steps }"
INCLUDE = re.compile(r"^\{\*\s*(\S+).*\*\}$")  # "{* ../../docs_src/body/tutorial001.py hl[2] *}"
TAG = re.compile(r"<!--.*?-->|</?[A-Za-z][^>]*>")  # <!-- x -->, <font ...>, <span ...>, <abbr ...>


def clean_markdown(text: str) -> list[str]:
    lines = read_lines(text)
    out = []
    in_front = bool(lines) and lines[0].strip() == "---"
    for i, line in enumerate(lines):
        if in_front:  # YAML front matter: blank it, but keep the line
            out.append("")
            in_front = not (i > 0 and line.strip() == "---")
            continue
        if m := INCLUDE.match(line.strip()):
            # The example code lives in docs_src/ (indexed separately); keep a pointer to it.
            line = f"[code example: {re.sub(r'^(\.\./)+', '', m[1])}]"
        line = html.unescape(TAG.sub("", ANCHOR.sub("", line)))
        out.append(line.rstrip())
    return out


def md_sections(lines: list[str], title: str) -> list[Section]:
    secs: list[Section] = []
    stack: list[tuple[int, str]] = []  # (level, text) of the open headings
    start, crumb, in_fence = 1, title, False
    for i, line in enumerate(lines, 1):
        if FENCE.match(line):
            in_fence = not in_fence  # "# comment" inside ```bash is not a heading
            continue
        m = None if in_fence else HEADING.match(line)
        if m and len(m[1]) <= SPLIT_LEVEL:
            if i > start:
                secs.append(Section(start, i - 1, crumb))
            level = len(m[1])
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, m[2]))
            start, crumb = i, " > ".join(t for _, t in stack)
    secs.append(Section(start, len(lines), crumb))
    return secs


def chunk_markdown(path: str, text: str) -> list[Chunk]:
    lines = clean_markdown(text)
    title = path.rsplit("/", 1)[-1].removesuffix(".md")
    secs = merge_small(md_sections(lines, title), lines)
    secs = [w for s in secs for w in (windows(s, lines) if size(lines, s) > MAX_TOKENS else [s])]
    return to_chunks(path, "md", lines, secs)


# ---------------- Python ----------------

DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def partition(body: list[ast.stmt], start: int, end: int, prefix: str) -> list[Section]:
    """Cut lines [start, end] into contiguous sections at def/class boundaries.
    Comments and decorators above a def belong to it; runs of other statements become one section."""
    other = prefix.rstrip(".") or "<module>"
    secs: list[Section] = []
    cursor = start
    for node in body:
        if isinstance(node, DEFS):
            secs.append(Section(cursor, node.end_lineno, prefix + node.name, node))
        elif secs and secs[-1].node is None:
            secs[-1].end = node.end_lineno  # extend the current run of imports/assignments
        else:
            secs.append(Section(cursor, node.end_lineno, other))
        cursor = node.end_lineno + 1
    if not secs:
        return [Section(start, end, other)]
    secs[-1].end = end  # trailing comments/blank lines
    return secs


def split_py(sec: Section, lines: list[str]) -> list[Section]:
    if size(lines, sec) <= MAX_TOKENS:
        return [sec]
    if isinstance(sec.node, ast.ClassDef):  # big class -> its methods (recursively)
        inner = merge_small(partition(sec.node.body, sec.start, sec.end, f"{sec.heading}."), lines)
        return [p for s in inner for p in split_py(s, lines)]
    return windows(sec, lines)  # big function or big module-level block


def chunk_python(path: str, text: str) -> list[Chunk]:
    lines = read_lines(text)
    whole = Section(1, len(lines), "<module>")
    if size(lines, whole) <= MAX_TOKENS:
        secs = [whole]  # small file (most of docs_src/): keep it whole, imports and all
    else:
        try:
            tree = ast.parse(text)
        except SyntaxError:
            secs = windows(whole, lines)
        else:
            top = merge_small(partition(tree.body, 1, len(lines), ""), lines)
            secs = [p for s in top for p in split_py(s, lines)]
    return to_chunks(path, "py", lines, secs)
```

**How it works**

*Shared helpers*

- `read_lines` splits on `\n` only. `str.splitlines()` also breaks on form feeds and ` `, which editors don't, so every later line number would drift.
- `merge_small` folds a section under 50 tokens into its neighbour. A bare `# Parent` heading merges into its first child and takes the child's more specific heading.
- `windows` is the fallback:
  - it packs whole lines up to the budget;
  - it backs up to a blank line if one exists in the back half, so it cuts between paragraphs or functions rather than mid-thought;
  - it then starts the next window 3 lines earlier (overlap).
- `to_chunks` trims blank edges, so `start_line` points at content, not whitespace.

*Markdown*

- **`clean_markdown`** handles FastAPI-specific noise, line by line:

  | Raw line | Becomes |
  |---|---|
  | `# First Steps { #first-steps }` | `# First Steps` |
  | `{* ../../docs_src/body/tutorial001.py hl[2] *}` | `[code example: docs_src/body/tutorial001.py]` (the code itself is indexed from `docs_src/`) |
  | `<font color="#4E9A06">uv run fastapi</font>` (terminal demos) | `uv run fastapi` |
  | YAML front matter | blank lines (kept, so the count is unchanged) |

- **`md_sections`** splits on `#`/`##`/`###` and tracks a heading stack for the breadcrumb (`Request Body > Create your data model`). It toggles on code fences, because `# install deps` inside a ```` ```bash ```` block is not a heading.

*Python*

- **Small file (most of `docs_src/`)** → one chunk. A 17-line tutorial is the perfect unit; splitting off its imports would hurt.
- **Big file** → `ast.parse`, then `partition` cuts the file into **contiguous** sections at top-level `def`/`class`:
  - comments and decorators *above* a def belong to it;
  - runs of imports and assignments become one `<module>` section.
  
  Because the sections are contiguous, no line is ever dropped (the tests assert this).
- **Big class** → recurse into its methods (`APIRouter.add_api_route`).
- **Big function** (FastAPI's `Doc()`-annotated signatures run to hundreds of lines) → windows.
- **Syntax error** → windows; never crash ingest.

---

## Step 3: Ingest CLI (`src/rag/ingest.py`)

```python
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


def iter_files(root: Path) -> Iterator[tuple[str, Path]]:
    for pattern in INCLUDE:
        for p in sorted(root.glob(pattern)):
            rel = p.relative_to(root).as_posix()
            if p.is_file() and not any(fnmatch(rel, x) for x in EXCLUDE):
                yield rel, p


def chunk_file(rel: str, text: str) -> list[Chunk]:
    return chunk_markdown(rel, text) if rel.endswith(".md") else chunk_python(rel, text)


def build(root: Path) -> list[Chunk]:
    return [c for rel, p in iter_files(root) for c in chunk_file(rel, p.read_text(encoding="utf-8"))]


def write_chunks(chunks: list[Chunk], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8")


def load_chunks(path: Path) -> list[Chunk]:
    return [Chunk.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def report(chunks: list[Chunk]) -> None:
    sizes = [approx_tokens(c.text) for c in chunks]
    deciles = statistics.quantiles(sizes, n=10)
    print(f"chunks: {len(chunks)} from {len({c.path for c in chunks})} files  {dict(Counter(c.kind for c in chunks))}")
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
    args = ap.parse_args()

    if args.show:
        for c in chunk_file(args.show, (args.corpus / args.show).read_text(encoding="utf-8")):
            show(c, max_lines=6)
        return
    chunks = build(args.corpus)
    write_chunks(chunks, args.out)
    print(f"wrote {args.out}")
    report(chunks)
    for c in random.Random(0).sample(chunks, args.sample):
        show(c)


if __name__ == "__main__":
    main()
```

Run it:

```bash
uv run python -m rag.ingest
```

Output at 0.165.0:

```
wrote data/chunks.jsonl
chunks: 2743 from 574 files  {'md': 1116, 'py': 1627}
~tokens: p10 65  p50 185  p90 339  max 1220
over MAX_TOKENS (350): 1   fixed-window parts: 1062
largest: ['docs_src/stream_data/tutorial002.py#L8-L8', 'fastapi/param_functions.py#L135-L178', ...]
```

**Read the stats like a reviewer**

- **`over MAX_TOKENS: 1`** is a single 1,220-token line, a big string literal. Windows never split inside a line, so it stays whole. It's acceptable: the real tokenizer counts it under 512.
- **`fixed-window parts: 1062`** sounds high. Almost all of it is `fastapi/*.py`, whose public functions carry huge `Annotated[..., Doc("""...""")]` signatures. Look at one (`--show fastapi/param_functions.py`). Those windows are mostly parameter docs, which is fine retrieval material.
- **Excluded on purpose:**
  - `release-notes.md` (740KB) would be about a third of all chunks, and it's rarely the answer;
  - `reference/*.md` are mkdocstrings stubs (`::: fastapi.APIRouter`); the real code is indexed instead.

**Eyeball before trusting**

```bash
uv run python -m rag.ingest --show docs/en/docs/tutorial/body.md
uv run python -m rag.ingest --show fastapi/routing.py | head -60
```

You want headings like `Request Body > Create your data model` and `APIRouter.add_api_route`, and no chunk that starts mid-sentence unless it's a `(part n/m)`.

---

## Step 4: Golden-set tools (`src/rag/golden.py`)

```python
"""Golden-set tools.

    uv run python -m rag.golden draft --n 8 --seed 1   # random chunks to write questions from
    uv run python -m rag.golden check [-v]             # validate data/golden.jsonl against corpus + chunks
"""

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

from pydantic import ValidationError

from .ingest import load_chunks, show
from .models import Chunk, GoldItem, overlaps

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
```

**How it works**

- **`check` catches the three ways a label goes stale:**
  - the file isn't in the corpus;
  - the line range runs past EOF (wrong version or a typo);
  - no chunk covers the span (you labeled a file that ingest excludes).
- **The `!` warning ("answer spread over N chunks") is a chunking signal, not an error.** If the answer needs 3 chunks, top-3 retrieval can't get all of it. Either narrow the label to the core lines or reconsider the chunk size.
- **`-v`** prints the gold text next to the chunks that cover it. Use it to sanity-check every new row.

---

## Step 5: Write the 40 questions (`data/golden.jsonl`)

Start from these 5 seed rows, which are verified at 0.165.0:

```json
{"id": "g01", "q": "How do I accept a JSON request body in a POST endpoint?", "kind": "normal", "gold": [{"path": "docs/en/docs/tutorial/body.md", "lines": [27, 64]}, {"path": "docs_src/body/tutorial001.py", "lines": [1, 17]}]}
{"id": "g02", "q": "I need to open a connection pool once when the server boots and close it when it stops. Where does that code go?", "kind": "paraphrase", "gold": [{"path": "docs/en/docs/advanced/events.md", "lines": [25, 55]}]}
{"id": "g03", "q": "What does jsonable_encoder return?", "kind": "identifier", "gold": [{"path": "docs/en/docs/tutorial/encoder.md", "lines": [9, 35]}]}
{"id": "g04", "q": "Which status code and response body does FastAPI send when request validation fails?", "kind": "normal", "gold": [{"path": "fastapi/exception_handlers.py", "lines": [20, 26]}, {"path": "docs/en/docs/tutorial/handling-errors.md", "lines": [120, 155]}]}
{"id": "g05", "q": "How do I publish a message to a Kafka topic from an endpoint?", "kind": "unanswerable"}
```

**Workflow per question (~2 min each)**

1. `uv run python -m rag.golden draft --n 8 --seed 2`: read random chunks for inspiration (change the seed for new ones). Or just browse the docs and pick topics you'd actually ask about.
2. **Write the question the way a user would**, before looking at the doc's wording.
3. Find the answer in your editor, then copy the path and the **tightest line range that answers it**. Add a second span if both the doc and the code answer it (g01, g04).
4. Run `uv run python -m rag.golden check -v` after every ~5 rows.

**The mix, and what each kind tests**

| Kind | Count | Rule | Tests |
|---|---|---|---|
| `normal` | 25 | Natural question; some word overlap with the doc is fine | Baseline |
| `paraphrase` | 5 | **No** key terms from the doc ("server boots" instead of "lifespan/startup") | Dense retrieval (Ex2) |
| `identifier` | 5 | Exact names: `jsonable_encoder`, `HTTPException`, `Depends`, `APIRouter.include_router` | Sparse/FTS retrieval (Ex2) |
| `unanswerable` | 5 | Plausible but absent: Kafka, Celery Beat schedules, Django ORM | Refusal threshold (Ex5) |

- **Spread the 25 normal ones:** about 15 from docs, 5 from `docs_src/` examples, and 5 whose answer is in `fastapi/*.py` source.
- **Unanswerable trap:** include 1–2 *near misses*. For example, Celery is mentioned in `background-tasks.md`, but configuring Celery Beat is not. Near misses are what make refusal hard; trivially absent topics (Kafka) are easy.
- **Don't let an LLM write the questions verbatim.** It copies the chunk's phrasing, so keyword search looks great on your exam and worse on real users. Using one for ideas is fine; reword everything.

---

## Step 6: Tests

### `tests/test_chunking.py`

````python
import pytest

from rag import chunking
from rag.chunking import approx_tokens, chunk_markdown, chunk_python, clean_markdown, read_lines
from rag.models import Chunk


def assert_lossless(chunks: list[Chunk], lines: list[str]) -> None:
    """Every non-blank line lands in some chunk, and each chunk's text is exactly its line range."""
    covered = {n for c in chunks for n in range(c.start_line, c.end_line + 1)}
    missing = [n for n, line in enumerate(lines, 1) if line.strip() and n not in covered]
    assert not missing, f"lines dropped: {missing[:10]}"
    for c in chunks:
        assert c.text == "\n".join(lines[c.start_line - 1 : c.end_line])


MD = """---
title: x
---

# Guide { #guide }

Intro paragraph.

## Install { #install }

```bash
# not a heading
pip install thing
```

## Use

{* ../../docs_src/use/tutorial001.py hl[2] *}

<font color="red">Hello</font> &amp; bye <!-- sponsors -->
"""


def test_clean_keeps_line_count_and_strips_noise():
    lines = clean_markdown(MD)
    assert len(lines) == len(read_lines(MD))  # the invariant citations depend on
    assert lines[:3] == ["", "", ""]  # front matter blanked, not removed
    assert lines[4] == "# Guide"
    assert "[code example: docs_src/use/tutorial001.py]" in lines
    assert "Hello & bye" in lines


def test_markdown_splits_on_headings_but_not_inside_code_fences(monkeypatch):
    monkeypatch.setattr(chunking, "MIN_TOKENS", 0)  # no merging: see the raw split
    chunks = chunk_markdown("docs/guide.md", MD)
    assert [c.heading for c in chunks] == ["Guide", "Guide > Install", "Guide > Use"]
    assert "# not a heading" in chunks[1].text
    assert chunks[0].start_line == 5  # trimmed to content: front matter + blank line skipped
    assert_lossless(chunks, clean_markdown(MD))


def test_tiny_parent_section_merges_into_child_and_takes_its_heading():
    text = "# Parent\n\n## Child\n\n" + "Real content here. " * 30
    [chunk] = chunk_markdown("docs/x.md", text)
    assert chunk.heading == "Parent > Child"
    assert chunk.start_line == 1


def test_oversized_section_becomes_overlapping_windows():
    text = "# Big\n\n" + "\n".join(f"Sentence number {i} about something." for i in range(400))
    chunks = chunk_markdown("docs/big.md", text)
    assert len(chunks) > 1
    assert all("(part " in c.heading for c in chunks)
    assert all(approx_tokens(c.text) <= chunking.MAX_TOKENS for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        assert b.start_line <= a.end_line  # overlap
    assert_lossless(chunks, clean_markdown(text))


def test_small_python_file_is_one_chunk():
    src = "from fastapi import FastAPI\n\napp = FastAPI()\n\n\n@app.get('/')\nasync def root():\n    return {}\n"
    [chunk] = chunk_python("docs_src/first/tutorial001.py", src)
    assert (chunk.start_line, chunk.end_line, chunk.heading) == (1, 8, "<module>")


def test_big_python_file_splits_on_defs_and_big_class_on_methods():
    methods = "\n".join(f"    def method_{i}(self, value: int) -> int:\n        return value * {i}\n" for i in range(120))
    src = (
        "import os\n\n\n# helper comment\n@decorator\ndef helper():\n    return os.getcwd()\n\n\n"
        f'class Big:\n    """Docstring."""\n\n{methods}'
    )
    chunks = chunk_python("pkg/mod.py", src)
    lines = read_lines(src)
    assert_lossless(chunks, lines)
    first = chunks[0]
    assert "# helper comment\n@decorator\ndef helper" in first.text  # comment + decorator stay with the def
    big = [c for c in chunks if c.heading.startswith("Big")]
    assert len(big) > 1 and all(c.heading.startswith("Big.") for c in big)  # split by method, not window
    assert not any("(part " in c.heading for c in chunks)
    assert all(approx_tokens(c.text) <= chunking.MAX_TOKENS for c in chunks)


def test_big_function_falls_back_to_windows():
    body = "\n".join(f"    x_{i} = compute({i})  # step {i}" for i in range(300))
    src = f"def huge():\n{body}\n    return x_0\n"
    chunks = chunk_python("pkg/huge.py", src)
    assert len(chunks) > 1 and all(c.heading.startswith("<module>") or "huge (part" in c.heading for c in chunks)
    assert_lossless(chunks, read_lines(src))


def test_syntax_error_falls_back_to_windows():
    src = "def broken(:\n" + "\n".join(f"    line_{i} = {i}" for i in range(400))
    chunks = chunk_python("pkg/broken.py", src)
    assert len(chunks) > 1
    assert_lossless(chunks, read_lines(src))


def test_read_lines_splits_only_on_newline():
    # str.splitlines() would make this 3 lines and shift every later line number
    assert read_lines("a\x0cb\r\nc") == ["a\x0cb", "c"]


def test_chunk_id_and_jsonl_round_trip():
    c = Chunk(path="fastapi/routing.py", start_line=10, end_line=42, kind="py", heading="f", text="x")
    assert c.id == "fastapi/routing.py#L10-L42"
    assert '"id":"fastapi/routing.py#L10-L42"' in c.model_dump_json()
    assert Chunk.model_validate_json(c.model_dump_json()) == c  # computed "id" is ignored on load


@pytest.mark.parametrize("bad", [{"start_line": 0}, {"kind": "pdf"}])
def test_chunk_rejects_bad_fields(bad):
    with pytest.raises(ValueError):
        Chunk(**{"path": "a.py", "start_line": 1, "end_line": 1, "kind": "py", "heading": "h", "text": "x"} | bad)
````

### `tests/test_golden.py`

```python
import pytest
from pydantic import ValidationError

from rag.golden import check, load_golden
from rag.models import Chunk, GoldItem, Span, overlaps


def chunk(path: str, a: int, b: int) -> Chunk:
    return Chunk(path=path, start_line=a, end_line=b, kind="md", heading="h", text="x")


@pytest.mark.parametrize(
    ("a", "b", "hit"),
    [(1, 9, False), (1, 10, True), (12, 14, True), (20, 30, True), (21, 30, False)],
)
def test_overlap_is_inclusive_on_both_ends(a, b, hit):
    assert overlaps(chunk("x.md", a, b), Span(path="x.md", lines=(10, 20))) is hit


def test_overlap_requires_same_path():
    assert not overlaps(chunk("y.md", 1, 100), Span(path="x.md", lines=(10, 20)))


@pytest.mark.parametrize(
    "item",
    [
        {"id": "a", "q": "Where is Kafka?", "kind": "unanswerable", "gold": [{"path": "x.md", "lines": [1, 2]}]},
        {"id": "b", "q": "How do I X?", "kind": "normal", "gold": []},
        {"id": "c", "q": "How do I X?", "kind": "normal", "gold": [{"path": "x.md", "lines": [5, 2]}]},
    ],
)
def test_gold_item_rejects_inconsistent_labels(item):
    with pytest.raises(ValidationError):
        GoldItem.model_validate(item)


def test_load_golden_reports_line_number_and_duplicates(tmp_path):
    good = '{"id": "g1", "q": "What is Kafka?", "kind": "unanswerable"}'
    f = tmp_path / "golden.jsonl"
    f.write_text(good + "\n\n" + good + "\n")
    with pytest.raises(SystemExit, match="duplicate id"):
        load_golden(f)
    f.write_text(good + '\n{"id": "g2", "q": "x"}\n')
    with pytest.raises(SystemExit, match=r"golden.jsonl:2"):
        load_golden(f)


def test_check_flags_missing_file_bad_range_and_uncovered_span(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/a.md").write_text("\n".join(f"line {i}" for i in range(1, 31)))
    golden = [
        GoldItem(id="ok", q="good one", kind="normal", gold=[Span(path="docs/a.md", lines=(3, 5))]),
        GoldItem(id="nofile", q="missing", kind="normal", gold=[Span(path="docs/b.md", lines=(1, 2))]),
        GoldItem(id="eof", q="too far", kind="normal", gold=[Span(path="docs/a.md", lines=(25, 40))]),
        GoldItem(id="gap", q="not chunked", kind="normal", gold=[Span(path="docs/a.md", lines=(20, 22))]),
        GoldItem(id="none", q="not here", kind="unanswerable"),
    ]
    chunks = [chunk("docs/a.md", 1, 10)]
    assert check(golden, chunks, tmp_path) == 3
```

```bash
uv run pytest -q   # 23 passed
```

**The one test that matters most:** `assert_lossless`. It proves that:

- every non-blank source line is in some chunk;
- each chunk's text is *exactly* its line range.

If that holds, citations can't lie about where text came from.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Expected a Python module at: src/week2/__init__.py` | Add `[tool.uv.build-backend] module-name = "rag"` |
| `git clone` TLS error | Same corporate proxy as Week 1's tiktoken. Use `git -c http.sslCAInfo=<corp-ca.pem> clone ...`, or download the tag's zip in a browser. |
| `check` reports "line range past end of file" on rows that used to pass | The corpus isn't at 0.165.0: `git -C data/corpus/fastapi describe --tags` |
| `week2/.git` appeared | `uv init` creates a repo only when it isn't inside one already. Delete `week2/.git` so `week2/` stays part of the main repo. |
| Chunk count differs slightly from 2,743 | Different tag, or edited `EXCLUDE`/constants. Fine, as long as `check` passes. |

---

## Check yourself

1. Why do golden labels use line ranges instead of chunk ids? What would break in Ex2 otherwise?
2. A heading-only `# Advanced` section is 3 tokens. Where does it end up, and with which heading?
3. Why does a 17-line `docs_src` file stay whole while `fastapi/routing.py` gets cut at each `def`?
4. What does the 3-line overlap protect against, and why isn't it applied to heading-based splits?
5. If you raised `MAX_TOKENS` to 600, what would happen silently in Ex2, and how would you detect it?

---

## Heads-up for Exercise 2

- **10k target.** FastAPI alone gives about 2.7k chunks.
  - For the pgvector part, add distractor corpora: Starlette, Pydantic and SQLModel docs and source, with the same chunker plus new include globs.
  - Distractors also make retrieval harder and more realistic. The golden set stays FastAPI-only.
- **The embedder's tokenizer.** Ex2 loads it and asserts that no `embed_text()` exceeds 512 tokens, turning Step 2's measurement into a guard.

---

## Sources

- Python `ast`: node `lineno` / `end_lineno` — https://docs.python.org/3/library/ast.html
- Pydantic v2: `computed_field`, `model_validator(mode="after")` — https://docs.pydantic.dev/latest/concepts/fields/#the-computed_field-decorator
- uv: project layout and the build backend `module-name` — https://docs.astral.sh/uv/concepts/build-backend/
- BAAI/bge-small-en-v1.5 model card (512-token max sequence) — https://huggingface.co/BAAI/bge-small-en-v1.5
- Anthropic, "Introducing Contextual Retrieval" (why context headers help) — https://www.anthropic.com/news/contextual-retrieval
- Qu et al., "Is Semantic Chunking Worth the Computational Cost?" (2024) — https://arxiv.org/abs/2410.13070
