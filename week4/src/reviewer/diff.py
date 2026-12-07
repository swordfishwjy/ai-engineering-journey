"""Diff → changed lines → enclosing functions. Copied from Week 3's code_review.py (stdlib only).

Why a copy instead of `from agents.code_review import ...`: that module imports LangGraph, and an MCP
server should start fast (hosts like Claude Code time out slow servers). Saturday's reviewer grows here.
"""

import ast
import re
from typing import TypedDict


class Fn(TypedDict):
    file: str
    name: str  # qualified: "Searcher.__call__"
    start: int  # lineno
    end: int  # end_lineno
    changed: list[int]  # the changed lines inside it
    source: str


HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def changed_lines(diff: str) -> dict[str, list[int]]:
    """Parse `git diff -U0`: '+++ b/path' then '@@ -a,b +c,d @@' → lines c .. c+d-1 changed."""
    out: dict[str, list[int]] = {}
    path = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else None  # '+++ /dev/null' = deleted file
        elif path and (m := HUNK.match(line)):
            start, count = int(m[1]), int(m[2] if m[2] is not None else 1)
            out.setdefault(path, []).extend(range(start, start + count))  # count 0 = pure deletion
    return {p: ls for p, ls in out.items() if ls}


def functions_in(path: str, source: str, changed: list[int]) -> list[Fn]:
    """Map each changed line to its INNERMOST enclosing function (a method, not its whole class)."""
    tree = ast.parse(source, filename=path)
    spans: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                spans.append((prefix + child.name, child))
                walk(child, f"{prefix}{child.name}.")
            elif isinstance(child, ast.ClassDef):
                walk(child, f"{prefix}{child.name}.")
            else:
                walk(child, prefix)

    walk(tree, "")
    lines = source.splitlines()
    by_fn: dict[str, Fn] = {}
    for ln in changed:
        inside = [(n, f) for n, f in spans if f.lineno <= ln <= f.end_lineno]
        if not inside:
            continue  # module-level change (imports, constants)
        name, f = min(inside, key=lambda nf: nf[1].end_lineno - nf[1].lineno)  # innermost = shortest span
        fn = by_fn.setdefault(
            name,
            Fn(file=path, name=name, start=f.lineno, end=f.end_lineno, changed=[],
               source="\n".join(lines[f.lineno - 1 : f.end_lineno])),
        )
        fn["changed"].append(ln)
    return list(by_fn.values())


def hunks_for(diff: str, path: str, start: int, end: int) -> str:
    """The `git diff -U0` hunks of `path` whose new-side lines overlap [start, end]: what a human reviewer
    sees next to the function ("-" = before the PR, "+" = after). A pure deletion sits at its position."""
    out: list[str] = []
    cur, keep = None, False
    for line in diff.splitlines():
        if line.startswith("diff --git"):
            cur, keep = None, False
        elif line.startswith("+++ "):
            cur = line[6:] if line.startswith("+++ b/") else None
        elif cur == path and (m := HUNK.match(line)):
            s, c = int(m[1]), int(m[2] if m[2] is not None else 1)
            keep = s <= end and s + max(c, 1) - 1 >= start
            if keep:
                out.append(line)
        elif cur == path and keep and line[:1] in "+-" and not line.startswith(("+++", "---")):
            out.append(line)
    return "\n".join(out)
