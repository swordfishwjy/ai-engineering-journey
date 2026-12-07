"""str_replace edits: how the LLM expresses a fix. {path, old, new}, where `old` must match EXACTLY ONCE.

Why not a unified diff: models get line numbers and hunk headers wrong. Why not whole-file rewrites:
they silently drop code and cost output tokens. Exact-once matching is checkable, so a bad edit is
rejected with a message the model can act on (Claude's own text-editor tool works the same way).
"""

import difflib
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, Field


class Edit(BaseModel):
    path: str = Field(description="file path relative to the repository root")
    old: str = Field(
        description="exact text to replace, copied from the file including indentation; must appear exactly "
        "once, so include enough surrounding lines to make it unique"
    )
    new: str = Field(description="the replacement text")


def is_test(path: str) -> bool:
    p = PurePosixPath(path)
    return p.name.startswith("test_") or p.name.endswith("_test.py") or p.name == "conftest.py" or "tests" in p.parts


def plan_edits(
    root: Path, edits: list[Edit], protected: Callable[[str], bool] = is_test
) -> tuple[dict[Path, tuple[str, str]], list[str]]:
    """Dry run: {file: (before, after)} and the errors. Nothing is written. Later edits see earlier
    edits to the same file."""
    root = root.resolve()
    files: dict[Path, tuple[str, str]] = {}
    errors: list[str] = []
    for i, e in enumerate(edits, 1):
        p = (root / e.path).resolve()
        if not p.is_relative_to(root):
            errors.append(f"edit {i}: {e.path} is outside the repository")
        elif protected(e.path):  # the critic must be out of the model's reach, or "fixing" = editing the test
            errors.append(f"edit {i}: {e.path} is a test file and is read-only; fix the code under test instead")
        elif p not in files and not p.is_file():
            errors.append(f"edit {i}: {e.path} does not exist")
        else:
            before, text = files.get(p) or (p.read_text(),) * 2
            n = text.count(e.old) if e.old else 0
            if n == 1:
                files[p] = (before, text.replace(e.old, e.new, 1))
            else:
                hint = "copy it exactly, including indentation" if n == 0 else "include more surrounding lines"
                errors.append(f"edit {i}: `old` appears {n} times in {e.path}, must be exactly once ({hint})")
    return files, errors


def apply_edits(root: Path, edits: list[Edit], protected: Callable[[str], bool] = is_test) -> list[str]:
    """All-or-nothing: write files only if every edit succeeds. Returns the errors (empty = applied)."""
    files, errors = plan_edits(root, edits, protected)
    if not errors:
        for p, (_, after) in files.items():
            p.write_text(after)
    return errors


def unified_patch(root: Path, files: dict[Path, tuple[str, str]]) -> str:
    """What the human approves: a normal unified diff of the planned edits."""
    root = root.resolve()
    out = []
    for p, (before, after) in files.items():
        rel = str(p.relative_to(root))
        out += difflib.unified_diff(
            before.splitlines(keepends=True), after.splitlines(keepends=True), f"a/{rel}", f"b/{rel}", n=2
        )
    return "".join(out)
