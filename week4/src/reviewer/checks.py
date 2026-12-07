"""Deterministic checks, run on the HOST: ruff and bandit PARSE code, they never import or execute it.

Both run before the LLM, and only findings on CHANGED lines are kept: a review blames the PR, not
the code it didn't touch. Exit code 1 means "found something", not "failed": parse the JSON instead.
"""

import asyncio
import json
import sys
from pathlib import Path
from typing import Literal, TypedDict


class Finding(TypedDict):
    file: str
    line: int
    severity: Literal["blocking", "warning", "info"]
    tool: str  # ruff | bandit | llm | parse
    message: str


async def _run(cwd: Path, *args: str) -> str:
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", *args, cwd=cwd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    out, err = await proc.communicate()
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"{args[0]} exit {proc.returncode}: {err.decode()[-500:]}")
    return out.decode()


def _rel(root: Path, filename: str) -> str:
    p = Path(filename)
    return str((p if p.is_absolute() else root / p).resolve().relative_to(root.resolve()))


def _on_changed(findings: list[Finding], changed: dict[str, list[int]]) -> list[Finding]:
    return [f for f in findings if f["line"] in set(changed.get(f["file"], ()))]


async def ruff_findings(root: Path, changed: dict[str, list[int]]) -> list[Finding]:
    """Uses the repo's own ruff config if it has one (its rules, not ours)."""
    if not changed:
        return []
    data = json.loads(await _run(root, "ruff", "check", "--output-format", "json", "--no-cache", "--exit-zero", *changed) or "[]")
    found = [
        Finding(
            file=_rel(root, d["filename"]),
            line=d["location"]["row"],
            # F8xx = undefined/unused names, E9 = syntax error: the code is broken, not just ugly
            severity="blocking" if d["code"] and d["code"].startswith(("F8", "E9")) else "warning",
            tool="ruff",
            message=f"{d['code']}: {d['message']}",
        )
        for d in data
    ]
    return _on_changed(found, changed)


SEVERITY = {"HIGH": "blocking", "MEDIUM": "warning", "LOW": "info"}


async def bandit_findings(root: Path, changed: dict[str, list[int]]) -> list[Finding]:
    if not changed:
        return []
    data = json.loads(await _run(root, "bandit", "-f", "json", "-q", *changed))
    found = [
        Finding(
            file=_rel(root, d["filename"]),
            line=d["line_number"],
            # HIGH severity but LOW confidence is a guess: don't let a guess block a PR
            severity="warning" if d["issue_confidence"] == "LOW" else SEVERITY[d["issue_severity"]],
            tool="bandit",
            message=f"{d['test_id']}: {d['issue_text']}",
        )
        for d in data["results"]
    ]
    return _on_changed(found, changed)
