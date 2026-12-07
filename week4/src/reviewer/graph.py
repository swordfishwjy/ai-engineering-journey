"""The Code Review Agent, for real (Week 4 Sat). Week 3's skeleton with every stub replaced.

  host (parse only)               API (data in, data out)        sandbox (runs repo code)
  ─────────────────               ───────────────────────        ────────────────────────
  [ingest]  git diff base
     ↓
  [parse_ast]  changed lines → enclosing functions
     ↓ ──────────────┐
  [static_check]  [security_scan]          ruff / bandit JSON, changed lines only
     └──────┬────────┘
         [triage]  (join: both finished)
     ↓ Send × changed functions
                                  [logic_review] × N  (+ tool findings, diff hunks)
     ↓ findings (reducer)
  [aggregate]  dedupe · rank · DROP llm findings outside their function
     ↓ any blocking?  no → [report]
                                  [propose_fix]  str_replace edits, dry-run checked
     ↓
  [human_approval]  interrupt(): you see the unified diff ── reject + feedback → propose_fix
     ↓ approve
                                                                 [apply_and_test]  fresh copy + edits → pytest
     ↓ pass / no tests → [report]      fail, tries < 2 → propose_fix (with the test output)
"""

import asyncio
import operator
import shutil
import tempfile
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from .checks import Finding, bandit_findings, ruff_findings
from .diff import Fn, changed_lines, functions_in, hunks_for
from .edits import Edit, plan_edits, unified_patch
from .fix_loop import git, status, tail
from .llm_nodes import propose, review_function
from .sandbox import pytest_in_sandbox

MAX_TRIES = 2  # failing test runs before giving up
MAX_PROPOSALS = 3  # human rejections before giving up
SEVERITY = {"blocking": 0, "warning": 1, "info": 2}


class ReviewState(TypedDict, total=False):
    base: str
    context: str  # PR title/body (untrusted); "" in the eval, where the real title would leak the answer
    diff: str
    changed: dict[str, list[int]]
    functions: list[Fn]
    findings: Annotated[list[Finding], operator.add]  # parallel nodes APPEND
    ranked: list[Finding]
    dropped: int  # llm findings outside their function: hallucinated locations
    edits: list[dict]  # the current proposal (Edit dicts)
    diagnosis: str
    patch: str
    feedback: str
    attempts: int  # proposals made
    tries: int  # test runs
    test_result: str  # pass | fail | no tests
    test_output: str
    outcome: str
    report: str


class FilesInput(TypedDict):
    changed: dict[str, list[int]]


class FnInput(TypedDict):
    fn: Fn
    hunks: str
    static: list[Finding]
    context: str


async def snapshot(root: Path, dst: Path) -> None:
    """Tracked files only (current content, uncommitted edits included): never .env, .venv or caches."""
    names = (await git(root, "ls-files", "-z")).split("\0")

    def copy() -> None:
        for name in filter(None, names):
            src = root / name
            if src.is_file() and not src.is_symlink():  # a symlink could point outside the repo
                (dst / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst / name)

    await asyncio.to_thread(copy)


def build(root: Path, llm, *, model: str, checkpointer=None, test_timeout: float = 300.0):
    root = root.resolve()

    def fns_for(st: ReviewState, findings: list[Finding]) -> list[Fn]:
        hit = {(f["file"], f["line"]) for f in findings}
        return [fn for fn in st["functions"] if any(p == fn["file"] and fn["start"] <= ln <= fn["end"] for p, ln in hit)]

    # ---- host, deterministic ----
    async def ingest(st: ReviewState) -> ReviewState:
        if st["base"].startswith("-"):  # it reaches git's argv: an option, not a commit
            raise ValueError("base must be a commit, not an option")
        diff = await git(root, "diff", "-U0", "--diff-filter=AM", st["base"], "--", "*.py")
        return {"diff": diff, "changed": changed_lines(diff), "context": st.get("context", "")}

    def parse_ast(st: ReviewState) -> ReviewState:
        fns: list[Fn] = []
        errors: list[Finding] = []
        for path, lines in st["changed"].items():
            try:
                fns += functions_in(path, (root / path).read_text(), lines)
            except SyntaxError as e:
                errors.append(Finding(file=path, line=e.lineno or 1, severity="blocking", tool="parse", message=str(e.msg)))
        return {"functions": fns, "findings": errors}

    def checks(st: ReviewState) -> list[Send] | Literal["report"]:
        if not st["changed"]:
            return "report"
        return [Send("static_check", {"changed": st["changed"]}), Send("security_scan", {"changed": st["changed"]})]

    async def static_check(inp: FilesInput) -> ReviewState:
        get_stream_writer()({"node": "static_check", "msg": f"ruff on {len(inp['changed'])} file(s)"})
        return {"findings": await ruff_findings(root, inp["changed"])}

    async def security_scan(inp: FilesInput) -> ReviewState:
        get_stream_writer()({"node": "security_scan", "msg": f"bandit on {len(inp['changed'])} file(s)"})
        return {"findings": await bandit_findings(root, inp["changed"])}

    def triage(st: ReviewState) -> ReviewState:
        return {}  # a join: runs once, after BOTH checks, so every logic_review gets their findings

    def fan_out(st: ReviewState) -> list[Send] | Literal["aggregate"]:
        if not st["functions"]:
            return "aggregate"  # module-level changes only: tool findings, no LLM
        return [
            Send("logic_review", {
                "fn": fn,
                "hunks": hunks_for(st["diff"], fn["file"], fn["start"], fn["end"]),
                "static": [f for f in st["findings"] if f["file"] == fn["file"] and fn["start"] <= f["line"] <= fn["end"]],
                "context": st.get("context", ""),
            })
            for fn in st["functions"]
        ]

    # ---- API ----
    async def logic_review(inp: FnInput) -> ReviewState:
        fn = inp["fn"]
        get_stream_writer()({"node": "logic_review", "msg": f"LLM reviewing {fn['name']} ({fn['file']}:{fn['start']})"})
        return {"findings": await review_function(llm, model, fn, inp["hunks"], inp["static"], inp["context"])}

    def aggregate(st: ReviewState) -> ReviewState:
        inside = lambda f: any(f["file"] == fn["file"] and fn["start"] <= f["line"] <= fn["end"] for fn in st["functions"])
        kept = [f for f in st["findings"] if f["tool"] != "llm" or inside(f)]  # like Week 2's citation check
        unique = {(f["file"], f["line"], f["tool"], f["message"]): f for f in kept}.values()
        ranked = sorted(unique, key=lambda f: (SEVERITY[f["severity"]], f["file"], f["line"]))
        return {"ranked": ranked, "dropped": len(st["findings"]) - len(kept)}

    def needs_fix(st: ReviewState) -> Literal["propose_fix", "report"]:
        return "propose_fix" if any(f["severity"] == "blocking" for f in st["ranked"]) else "report"

    async def propose_fix(st: ReviewState) -> ReviewState:
        blocking = [f for f in st["ranked"] if f["severity"] == "blocking"]
        fns = fns_for(st, blocking)
        fix = await propose(llm, model, blocking, fns, st.get("feedback", ""), st.get("test_output", ""))
        files, errors = plan_edits(root, fix.edits)  # dry run against the ORIGINAL files
        if errors:  # one self-correction: show the model exactly why its edits didn't apply
            fix = await propose(llm, model, blocking, fns, st.get("feedback", ""), st.get("test_output", ""), "\n".join(errors))
            files, errors = plan_edits(root, fix.edits)
        edits = [] if errors else [e.model_dump() for e in fix.edits]
        patch = unified_patch(root, files) if not errors else "(edits did not apply:\n" + "\n".join(errors) + ")"
        return {"edits": edits, "patch": patch or "(no changes proposed)", "diagnosis": fix.diagnosis,
                "attempts": st.get("attempts", 0) + 1}  # fmt: skip

    def human_approval(st: ReviewState) -> Command[Literal["apply_and_test", "propose_fix", "report"]]:
        # Re-runs from its first line on resume: nothing with side effects before interrupt().
        d = interrupt({"patch": st["patch"], "diagnosis": st["diagnosis"], "attempt": st["attempts"],
                       "blocking": [f for f in st["ranked"] if f["severity"] == "blocking"]})  # fmt: skip
        if d["approve"]:
            return Command(goto="apply_and_test", update={"feedback": "", "test_output": ""})
        if st["attempts"] >= MAX_PROPOSALS:
            return Command(goto="report", update={"outcome": f"patch rejected {MAX_PROPOSALS}×: left to a human"})
        return Command(goto="propose_fix", update={"feedback": d.get("feedback") or "rejected", "test_output": ""})

    # ---- sandbox ----
    async def apply_and_test(st: ReviewState) -> ReviewState:
        emit = get_stream_writer()
        tries = st.get("tries", 0) + 1
        with tempfile.TemporaryDirectory(prefix="review-") as d:  # a fresh copy per try: no leftovers
            work = Path(d)
            await snapshot(root, work)
            files, errors = plan_edits(work, [Edit(**e) for e in st["edits"]])
            if errors:  # validated at proposal time; the repo changed since: don't test a half patch
                return {"tries": tries, "test_result": "fail", "test_output": "edits no longer apply: " + "; ".join(errors)}
            for p, (_, after) in files.items():
                p.write_text(after)
            emit({"node": "apply_and_test", "msg": f"try {tries}: pytest in sandbox (no network, read-only)…"})
            run = await pytest_in_sandbox(work, timeout=test_timeout)
        result = "no tests" if run.exit_code == 5 else "pass" if run.ok else "fail"  # pytest exit 5 = none collected
        emit({"node": "apply_and_test", "msg": f"pytest: {status(run)}"})
        return {"tries": tries, "test_result": result, "test_output": "" if run.ok else tail(run, 60)}

    def after_test(st: ReviewState) -> Literal["report", "propose_fix"]:
        return "propose_fix" if st["test_result"] == "fail" and st["tries"] < MAX_TRIES else "report"

    def report(st: ReviewState) -> ReviewState:
        outcome = st.get("outcome") or (
            "no changed Python" if not st.get("changed")
            else "no blocking findings" if not st.get("patch")
            else f"patch v{st['attempts']}: " + {"pass": "tests pass", "no tests": "no tests to run",
                                                     "fail": "tests fail → gave up"}[st["test_result"]]
        )  # fmt: skip
        rows = [f"- **{f['severity']}** `{f['file']}:{f['line']}` [{f['tool']}] {f['message']}" for f in st.get("ranked", [])]
        if st.get("dropped"):
            rows.append(f"- _{st['dropped']} LLM finding(s) dropped: line outside the reviewed function_")
        body = "\n".join(rows) or "- no findings"
        if st.get("patch") and st.get("test_result"):
            body += f"\n\n### Applied patch\n```diff\n{st['patch']}\n```"
        return {"outcome": outcome, "report": f"## Review ({outcome})\n{body}"}

    b = StateGraph(ReviewState)
    for node in (ingest, parse_ast, static_check, security_scan, triage, logic_review, aggregate,
                 propose_fix, human_approval, apply_and_test, report):  # fmt: skip
        b.add_node(node.__name__, node)
    b.add_edge(START, "ingest")
    b.add_edge("ingest", "parse_ast")
    b.add_conditional_edges("parse_ast", checks, ["static_check", "security_scan", "report"])
    b.add_edge(["static_check", "security_scan"], "triage")  # waits for BOTH
    b.add_conditional_edges("triage", fan_out, ["logic_review", "aggregate"])
    b.add_edge("logic_review", "aggregate")
    b.add_conditional_edges("aggregate", needs_fix, ["propose_fix", "report"])
    b.add_edge("propose_fix", "human_approval")
    b.add_conditional_edges("apply_and_test", after_test, ["report", "propose_fix"])
    b.add_edge("report", END)
    return b.compile(checkpointer=checkpointer)
