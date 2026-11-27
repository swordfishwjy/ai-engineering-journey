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
