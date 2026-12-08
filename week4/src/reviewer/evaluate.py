"""Ex4b: measure the agent on REAL historical bugs ("reverse the fix", the SWE-bench idea).

    uv run python -m reviewer.evaluate prepare 1311        # $0: clone (cached) + bug checkout; prints the UI command
    uv run python -m reviewer.evaluate oracle 1311         # $0 LLM, Docker: is the case valid? (runs the repo's tests)
    uv run python -m reviewer.evaluate run 1311 --fake     # $0 plumbing check (fake LLM: expect "hidden test ✘")
    uv run python -m reviewer.evaluate run 1311 1309 1270 1345 --auto-approve            # Haiku, ~3 calls per case
    uv run python -m reviewer.evaluate run 1311 1309 1270 1345 --model claude-sonnet-5-5  # the final numbers
    uv run python -m reviewer.evaluate clean               # remove the bug checkouts

    a merged fix PR X  =  (fix in src/)  +  (regression test T)
    bug checkout       =  X's first parent: the bug is there, T doesn't exist yet
    PR under review    =  git diff X → bug checkout: it REINTRODUCES the bug (and the agent is told nothing)
    the agent          =  review → propose_fix → you approve → its own tests in the sandbox (no T: can't see it)
    the grader         =  bug checkout + agent's edits + X's test files (with T) → sandbox → T green?
"""

import argparse
import asyncio
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .edits import Edit, is_test, plan_edits
from .fix_loop import git
from .graph import build, snapshot
from .sandbox import Run, ensure_image, pytest_in_sandbox

REPO = "more-itertools/more-itertools"
CACHE = Path(__file__).parents[2] / ".cache"
NEAR = 3  # a finding within 3 lines of a reintroduced line counts as "flagged the bug"


@dataclass
class Case:
    name: str
    clone: Path
    fix: str  # X: the merged fix
    bug: str  # X^1: before the fix
    root: Path  # checkout of `bug`: what the agent reviews
    src_files: list[str]
    test_files: list[str]
    hidden: list[str] = field(default_factory=list)  # test functions X added: the agent must never see them


# ---------------- building a case ----------------
async def ensure_clone(slug: str = REPO, cache: Path = CACHE) -> Path:
    dst = cache / "repos" / slug.split("/")[1]
    if not (dst / ".git").exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        # blob:none = history now, file contents on demand. No --recurse-submodules: nothing runs on clone.
        await git(dst.parent, "clone", "-q", "--filter=blob:none", f"https://github.com/{slug}.git", dst.name)
    return dst


async def pr_commit(pr: int, slug: str = REPO) -> str:
    proc = await asyncio.create_subprocess_exec(
        "gh", "pr", "view", str(pr), "--repo", slug, "--json", "mergeCommit,state", "-q", ".state + \" \" + .mergeCommit.oid",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )  # fmt: skip
    out, err = await proc.communicate()
    state, _, sha = out.decode().strip().partition(" ")
    if proc.returncode or state != "MERGED":
        raise SystemExit(f"PR {pr}: not a merged PR ({state or err.decode().strip()})")
    return sha


async def make_case(clone: Path, fix: str, name: str, cases: Path = CACHE / "cases") -> Case:
    bug = (await git(clone, "rev-parse", f"{fix}^1")).strip()
    fix = (await git(clone, "rev-parse", fix)).strip()
    changed = [p for p in (await git(clone, "diff", "--name-only", bug, fix)).split() if p.endswith(".py")]
    tests = [p for p in changed if is_test(p)]
    added = await git(clone, "diff", "-U0", bug, fix, "--", *tests) if tests else ""
    hidden = sorted(set(re.findall(r"^\+\s*(?:async )?def (test_\w+)", added, re.MULTILINE)))
    root = cases / name
    if not root.exists():
        cases.mkdir(parents=True, exist_ok=True)
        await git(clone, "worktree", "add", "--detach", "-q", str(root), bug)
    return Case(name, clone, fix, bug, root, [p for p in changed if not is_test(p)], tests, hidden)


# ---------------- running tests in the sandbox ----------------
async def run_suite(case: Case, edits: list[dict], overlay: list[str], timeout: float = 300.0) -> Run:
    """bug checkout + edits + files taken from the FIX commit (`overlay`) → pytest in the sandbox."""
    with tempfile.TemporaryDirectory(prefix=f"grade-{case.name}-") as d:
        work = Path(d)
        await snapshot(case.root, work)
        files, errors = plan_edits(work, [Edit(**e) for e in edits])
        if errors:
            return Run(-1, "edits did not apply: " + "; ".join(errors))
        for p, (_, after) in files.items():
            p.write_text(after)
        for path in overlay:
            (work / path).write_text(await git(case.clone, "show", f"{case.fix}:{path}"))
        return await pytest_in_sandbox(work, timeout=timeout)


def failed(run: Run) -> set[str]:
    """Test names from pytest's summary: 'FAILED tests/x.py::Class::test_y - ...'."""
    names = re.findall(r"^(?:FAILED|ERROR) (\S+)", run.output, re.MULTILINE)
    return {n.split("::")[-1].split("[")[0] for n in names}


def hidden_green(case: Case, run: Run) -> bool:
    return run.exit_code in (0, 1) and not (set(case.hidden) & failed(run))


async def oracle(case: Case) -> dict:
    """Is the case valid? With T added, the bug must fail it and the real fix must pass everything."""
    bug = await run_suite(case, [], case.test_files)
    fixed = await run_suite(case, [], case.test_files + case.src_files)
    return {
        "bug reproduces (T red)": bool(set(case.hidden) & failed(bug)),
        "real fix passes (all green)": fixed.ok,
        "bug run": bug.output.strip().splitlines()[-1] if bug.output.strip() else "",
        "fix run": fixed.output.strip().splitlines()[-1] if fixed.output.strip() else "",
    }


# ---------------- one case, end to end ----------------
async def run_case(case: Case, llm, model: str, auto_approve: bool = False) -> dict:
    graph = build(case.root, llm, model=model, checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": case.name}, "recursion_limit": 60}
    inputs: dict | Command = {"base": case.fix, "context": ""}  # no PR title: "Fix X" would leak the answer
    while True:
        async for upd in graph.astream(inputs, cfg, stream_mode="updates"):
            for node in upd:
                if node not in ("__interrupt__", "logic_review"):
                    print(f"    [{node}]")
        st = await graph.aget_state(cfg)
        if not st.interrupts:
            break
        v = st.interrupts[0].value
        print(f"\n  ── approval needed (proposal {v['attempt']}): {v['diagnosis']}\n{v['patch']}")
        ans = "" if auto_approve else (await asyncio.to_thread(input, "  approve [Enter] · feedback to revise > ")).strip()
        inputs = Command(resume={"approve": True} if not ans else {"approve": False, "feedback": ans})
    row, _ = await score(case, st.values)
    return row


async def score(case: Case, final: dict) -> tuple[dict, Run | None]:
    """The grader: did the review flag the bug, and do the agent's edits turn the hidden test T green?"""
    reintroduced = final.get("changed", {})
    flagged = any(
        f["tool"] == "llm" and f["severity"] != "info"
        and any(abs(f["line"] - ln) <= NEAR for ln in reintroduced.get(f["file"], []))
        for f in final.get("ranked", [])
    )  # fmt: skip
    edits = final.get("edits", []) if final.get("test_result") in ("pass", "no tests") else []
    graded = await run_suite(case, edits, case.test_files) if edits else None
    row = {
        "case": case.name,
        "flagged": flagged,
        "blocking": sum(f["severity"] == "blocking" for f in final.get("ranked", [])),
        "dropped": final.get("dropped", 0),
        "proposals": final.get("attempts", 0),
        "agent tests": final.get("test_result", "-"),
        "hidden T": "✔" if graded and hidden_green(case, graded) else "✘",
        "full suite": "✔" if graded and graded.ok else "✘",
        "outcome": final.get("outcome", ""),
    }
    return row, graded


def table(rows: list[dict]) -> str:
    cols = list(rows[0])
    w = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    line = lambda r: "  ".join(str(r[c]).ljust(w[c]) for c in cols)
    return "\n".join([line({c: c for c in cols}), line({c: "-" * w[c] for c in cols}), *map(line, rows)])


# ---------------- CLI ----------------
async def main() -> None:
    p = argparse.ArgumentParser(description="reverse-the-fix eval on merged PRs of " + REPO)
    p.add_argument("command", choices=["prepare", "oracle", "run", "clean"])
    p.add_argument("prs", nargs="*", type=int)  # int: a PR number can't smuggle an option into gh/git
    p.add_argument("--fake", action="store_true", help="$0 fake LLM (plumbing only)")
    p.add_argument("--model", help="default: agent_model from settings (Haiku)")
    p.add_argument("--auto-approve", action="store_true")
    a = p.parse_args()

    if a.command == "clean":
        shutil.rmtree(CACHE / "cases", ignore_errors=True)
        await git(await ensure_clone(), "worktree", "prune")
        return print("removed .cache/cases")

    clone = await ensure_clone()
    cases = [await make_case(clone, await pr_commit(pr), f"pr{pr}") for pr in a.prs]
    if a.command == "prepare":
        for c in cases:
            print(f"{c.name}: bug checkout {c.root}\n  fix {c.fix[:10]} · src {c.src_files} · hidden tests {c.hidden}")
            print(f"  UI: uv run python -m reviewer.web --repo {c.root} --base {c.fix[:10]} [--real]")
        return

    await ensure_image()
    if a.command == "oracle":
        for c in cases:
            print(f"{c.name}: {await oracle(c)}")
        return

    if a.fake:
        from .llm_nodes import FakeLLM

        llm, model = FakeLLM(), "fake"
    else:
        from agents.config import get_settings  # Week 3's cached + metered client
        from agents.llm import Claude, label

        s = get_settings()
        llm, model = Claude(s), a.model or s.agent_model
    rows = []
    for c in cases:
        print(f"\n═══ {c.name} ({model}) ═══")
        if a.fake:
            rows.append(await run_case(c, llm, model, a.auto_approve))
        else:
            with label(c.name):
                rows.append(await run_case(c, llm, model, a.auto_approve))
    print("\n" + table(rows))
    if not a.fake:
        print("\ntokens:\n" + llm.meter.report())
        await llm.close()


if __name__ == "__main__":
    asyncio.run(main())
