"""str_replace edits: how the LLM expresses a fix. {path, old, new}, where `old` must match EXACTLY ONCE.

Why not a unified diff: models get line numbers and hunk headers wrong. Why not whole-file rewrites:
they silently drop code and cost output tokens. Exact-once matching is checkable, so a bad edit is
rejected with a message the model can act on (Claude's own text-editor tool works the same way).
"""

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


def apply_edits(root: Path, edits: list[Edit], protected: Callable[[str], bool] = is_test) -> list[str]:
    """All-or-nothing: run every edit on in-memory copies; write files only if all succeed.
    Returns the errors (empty list = applied). Later edits see earlier edits to the same file."""
    root = root.resolve()
    files: dict[Path, str] = {}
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
            text = files.setdefault(p, p.read_text())
            n = text.count(e.old) if e.old else 0
            if n == 1:
                files[p] = text.replace(e.old, e.new, 1)
            else:
                hint = "copy it exactly, including indentation" if n == 0 else "include more surrounding lines"
                errors.append(f"edit {i}: `old` appears {n} times in {e.path}, must be exactly once ({hint})")
    if not errors:
        for p, text in files.items():
            p.write_text(text)
    return errors
