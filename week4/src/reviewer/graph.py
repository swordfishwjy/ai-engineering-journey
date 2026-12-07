"""The Code Review Agent graph. Copied from Week 3's code_review.py; Saturday makes the stubs real.

Friday changes, for the live UI (web.py):
- stub nodes sleep `delay` seconds, so you can watch them run (real nodes will be slow on their own)
- workers emit progress with get_stream_writer() → stream_mode="custom"

    [ingest] → [parse_ast] ─ Send × N ─┬→ [static_check]
                                       ├→ [security_scan]
                                       └→ [logic_review] × changed functions
                                                  ↓ findings (reducer)
                                           [aggregate] ── no blocking ──→ [report] → END
                                                  │ blocking
                                     ┌──→ [propose_fix] → [human_approval] ── reject + feedback ──┐
                                     │          ▲                │ approve                         │
                                     │          └────────────────┼─────────────────────────────────┘
                                     │                    [apply_and_test] ── pass, or tries spent → [report]
                                     └─────── fail (< 2 tries) ──┘
"""

import asyncio
import operator
import subprocess
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from .diff import Fn, changed_lines, functions_in

MAX_TRIES = 2  # apply_and_test failures before giving up
MAX_PROPOSALS = 3  # human rejections before giving up
SEVERITY = {"blocking": 0, "warning": 1, "info": 2}


class Finding(TypedDict):
    file: str
    line: int
    severity: Literal["blocking", "warning", "info"]
    tool: str  # ruff | bandit | llm | parse
    message: str


class ReviewState(TypedDict, total=False):
    base: str
    diff: str
    changed: dict[str, list[int]]
    functions: list[Fn]
    findings: Annotated[list[Finding], operator.add]  # parallel workers APPEND
    ranked: list[Finding]
    patch: str
    feedback: str
    attempts: int
    test_result: str
    outcome: str
    report: str


class FilesInput(TypedDict):
    changed: dict[str, list[int]]


class FnInput(TypedDict):
    fn: Fn


def build(root: Path, *, fake_blocking: bool = False, fail_tests: bool = False, delay: float = 0.0, checkpointer=None):
    async def work(seconds: float = delay) -> None:  # stand-in for real work (ruff, an LLM call, pytest)
        if seconds:
            await asyncio.sleep(seconds)

    # ---- real, deterministic, SYNC nodes: LangGraph runs sync nodes in a thread under astream ----
    def ingest(st: ReviewState) -> ReviewState:
        diff = subprocess.run(
            ["git", "diff", "-U0", "--diff-filter=AM", st["base"], "--", "*.py"],
            cwd=root, capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
        return {"diff": diff, "changed": changed_lines(diff)}

    def parse_ast(st: ReviewState) -> ReviewState:
        fns: list[Fn] = []
        errors: list[Finding] = []
        for path, lines in st["changed"].items():
            try:
                fns += functions_in(path, (root / path).read_text(), lines)
            except SyntaxError as e:
                errors.append(Finding(file=path, line=e.lineno or 1, severity="blocking", tool="parse", message=str(e.msg)))
        return {"functions": fns, "findings": errors}

    def fan_out(st: ReviewState) -> list[Send] | Literal["report"]:
        if not st["changed"]:
            return "report"
        files = {"changed": st["changed"]}
        return [Send("static_check", files), Send("security_scan", files)] + [
            Send("logic_review", {"fn": f}) for f in st["functions"]
        ]

    # ---- stubs (Saturday: ruff/bandit JSON, an LLM call, the Wed–Thu fix loop) ----
    async def static_check(inp: FilesInput) -> ReviewState:
        emit = get_stream_writer()  # → stream_mode="custom"; a no-op outside streaming
        for i, path in enumerate(inp["changed"], 1):
            emit({"node": "static_check", "msg": f"ruff {i}/{len(inp['changed'])}: {path}"})
            await work(delay / max(len(inp["changed"]), 1))
        return {"findings": []}

    async def security_scan(inp: FilesInput) -> ReviewState:
        await work()
        if not fake_blocking:
            return {"findings": []}
        path, lines = next(iter(inp["changed"].items()))
        return {"findings": [Finding(file=path, line=lines[0], severity="blocking", tool="bandit",
                                     message="stub: B608 SQL built with an f-string")]}  # fmt: skip

    async def logic_review(inp: FnInput) -> ReviewState:
        f = inp["fn"]
        get_stream_writer()({"node": "logic_review", "msg": f"reviewing {f['name']} ({f['file']}:{f['start']})"})
        await work()
        return {"findings": [Finding(file=f["file"], line=f["changed"][0], severity="info", tool="llm",
                                     message=f"stub: would review {f['name']} (L{f['start']}-L{f['end']})")]}  # fmt: skip

    def aggregate(st: ReviewState) -> ReviewState:
        unique = {(f["file"], f["line"], f["message"]): f for f in st["findings"]}.values()
        return {"ranked": sorted(unique, key=lambda f: (SEVERITY[f["severity"]], f["file"], f["line"]))}

    def needs_fix(st: ReviewState) -> Literal["propose_fix", "report"]:
        return "propose_fix" if any(f["severity"] == "blocking" for f in st["ranked"]) else "report"

    async def propose_fix(st: ReviewState) -> ReviewState:
        await work()
        n = st.get("attempts", 0) + 1
        blocking = next(f for f in st["ranked"] if f["severity"] == "blocking")
        note = f"  # v{n}, addressing: {st['feedback']}" if st.get("feedback") else f"  # v{n}"
        patch = (
            f"--- a/{blocking['file']}\n+++ b/{blocking['file']}\n@@ -{blocking['line']} +{blocking['line']} @@\n"
            f'-cur.execute(f"SELECT * FROM users WHERE id = {{uid}}")\n'
            f'+cur.execute("SELECT * FROM users WHERE id = %s", (uid,)){note}\n'
        )  # a stub patch, shaped like the real one so the UI can render it
        return {"patch": patch, "attempts": n}

    def human_approval(st: ReviewState) -> Command[Literal["apply_and_test", "propose_fix", "report"]]:
        # Re-runs from the top on resume: no side effects before interrupt().
        d = interrupt({"patch": st["patch"], "attempt": st["attempts"],
                       "blocking": [f for f in st["ranked"] if f["severity"] == "blocking"]})  # fmt: skip
        if d["approve"]:
            return Command(goto="apply_and_test")
        if st["attempts"] >= MAX_PROPOSALS:
            return Command(goto="report", update={"outcome": f"patch rejected {MAX_PROPOSALS}×: left to a human"})
        return Command(goto="propose_fix", update={"feedback": d.get("feedback") or "rejected"})

    async def apply_and_test(st: ReviewState) -> ReviewState:
        emit = get_stream_writer()
        emit({"node": "apply_and_test", "msg": "pytest in sandbox…"})
        await work(delay * 2)
        result = "fail" if fail_tests else "pass"
        emit({"node": "apply_and_test", "msg": f"pytest: {result}"})
        return {"test_result": result}

    def after_test(st: ReviewState) -> Literal["report", "propose_fix"]:
        return "report" if st["test_result"] == "pass" or st["attempts"] >= MAX_TRIES else "propose_fix"

    def report(st: ReviewState) -> ReviewState:
        outcome = st.get("outcome") or (
            "no blocking findings" if not st.get("patch")
            else f"patch v{st['attempts']}: tests {st['test_result']}" + (" → gave up" if st["test_result"] == "fail" else "")
        )  # fmt: skip
        rows = [f"- **{f['severity']}** `{f['file']}:{f['line']}` [{f['tool']}] {f['message']}" for f in st.get("ranked", [])]
        return {"outcome": outcome, "report": f"## Review ({outcome})\n" + ("\n".join(rows) or "- no changed Python")}

    b = StateGraph(ReviewState)
    for node in (ingest, parse_ast, static_check, security_scan, logic_review, aggregate,
                 propose_fix, human_approval, apply_and_test, report):  # fmt: skip
        b.add_node(node.__name__, node)
    b.add_edge(START, "ingest")
    b.add_edge("ingest", "parse_ast")
    b.add_conditional_edges("parse_ast", fan_out, ["static_check", "security_scan", "logic_review", "report"])
    for worker in ("static_check", "security_scan", "logic_review"):
        b.add_edge(worker, "aggregate")
    b.add_conditional_edges("aggregate", needs_fix, ["propose_fix", "report"])
    b.add_edge("propose_fix", "human_approval")
    b.add_conditional_edges("apply_and_test", after_test, ["report", "propose_fix"])
    b.add_edge("report", END)
    return b.compile(checkpointer=checkpointer)
