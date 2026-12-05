"""Ex5 (Project 2 design): the Code Review Agent's skeleton. Every node is a stub EXCEPT ingest
(real `git diff`) and parse_ast (real stdlib `ast`). No LLM calls: $0.

    uv run python -m agents.code_review --mermaid                     # the topology, from code
    uv run python -m agents.code_review --base HEAD~1                 # review the last commit's .py changes
    uv run python -m agents.code_review --base HEAD~1 --fake-blocking # exercise fix → approve → test
    uv run python -m agents.code_review --base HEAD~1 --fake-blocking --fail-tests --auto-approve  # ≤2 tries

    [ingest] → [parse_ast] ─ Send × N ─┬→ [static_check]   (1 per run, deterministic: ruff)
                                       ├→ [security_scan]  (1 per run, deterministic: bandit/semgrep)
                                       └→ [logic_review]   (1 PER CHANGED FUNCTION, LLM)
                                                  ↓ all append to `findings` (reducer)
                                           [aggregate] ── no blocking ──→ [report] → END
                                                  │ blocking
                                     ┌──→ [propose_fix] → [human_approval] ── reject + feedback ──┐
                                     │          ▲                │ approve                         │
                                     │          └────────────────┼─────────────────────────────────┘
                                     │                    [apply_and_test] ── pass, or tries spent → [report]
                                     └─────── fail (< 2 tries) ──┘
"""

import argparse
import ast
import operator
import re
import subprocess
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

MAX_TRIES = 2  # apply_and_test failures before giving up
MAX_PROPOSALS = 3  # human rejections before giving up
SEVERITY = {"blocking": 0, "warning": 1, "info": 2}


# ---------------- the state schema: the contract between nodes ----------------
class Finding(TypedDict):
    file: str
    line: int  # exact line: findings cite lines, like Week 2's citations
    severity: Literal["blocking", "warning", "info"]
    tool: str  # ruff | bandit | llm | parse
    message: str


class Fn(TypedDict):
    file: str
    name: str  # qualified: "Searcher.__call__"
    start: int  # lineno
    end: int  # end_lineno
    changed: list[int]  # the changed lines inside it
    source: str  # what logic_review's LLM will read


class ReviewState(TypedDict, total=False):
    base: str
    diff: str
    changed: dict[str, list[int]]  # file -> changed line numbers (new side of the diff)
    functions: list[Fn]
    findings: Annotated[list[Finding], operator.add]  # parallel nodes APPEND: no reducer = lost updates
    ranked: list[Finding]
    patch: str
    feedback: str
    attempts: int
    test_result: str
    outcome: str
    report: str


class FilesInput(TypedDict):  # what a Send gives static_check / security_scan (not the whole state)
    changed: dict[str, list[int]]


class FnInput(TypedDict):  # what a Send gives one logic_review worker
    fn: Fn


# ---------------- real, deterministic nodes ----------------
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
            continue  # a change at module level (imports, constants): static checks still see it
        name, f = min(inside, key=lambda nf: nf[1].end_lineno - nf[1].lineno)  # innermost = shortest span
        fn = by_fn.setdefault(
            name,
            Fn(file=path, name=name, start=f.lineno, end=f.end_lineno, changed=[],
               source="\n".join(lines[f.lineno - 1 : f.end_lineno])),
        )
        fn["changed"].append(ln)
    return list(by_fn.values())


def build(root: Path, fake_blocking: bool = False, fail_tests: bool = False, checkpointer=None):
    def ingest(st: ReviewState) -> ReviewState:
        diff = subprocess.run(
            ["git", "diff", "-U0", "--diff-filter=AM", st["base"], "--", "*.py"],
            cwd=root, capture_output=True, text=True, check=True,
        ).stdout
        return {"diff": diff, "changed": changed_lines(diff)}

    def parse_ast(st: ReviewState) -> ReviewState:
        fns: list[Fn] = []
        errors: list[Finding] = []
        for path, lines in st["changed"].items():
            try:
                fns += functions_in(path, (root / path).read_text(), lines)
            except SyntaxError as e:  # broken code is itself a finding; don't crash the review
                errors.append(Finding(file=path, line=e.lineno or 1, severity="blocking", tool="parse", message=str(e.msg)))
        return {"functions": fns, "findings": errors}

    def fan_out(st: ReviewState) -> list[Send] | Literal["report"]:
        """Send = 'run this node with THIS input'. N changed functions → N logic_review runs in parallel."""
        if not st["changed"]:
            return "report"
        files = {"changed": st["changed"]}
        return [Send("static_check", files), Send("security_scan", files)] + [
            Send("logic_review", {"fn": f}) for f in st["functions"]
        ]

    # ---------------- stubs: right inputs/outputs, fake bodies (Week 4 makes them real) ----------------
    def static_check(inp: FilesInput) -> ReviewState:
        return {"findings": []}  # TODO: `ruff check --output-format json <files>` → Finding per diagnostic

    def security_scan(inp: FilesInput) -> ReviewState:
        if not fake_blocking:
            return {"findings": []}  # TODO: bandit -f json / semgrep --json
        path, lines = next(iter(inp["changed"].items()))
        return {"findings": [Finding(file=path, line=lines[0], severity="blocking", tool="bandit", message="stub: B608 SQL built with an f-string")]}

    def logic_review(inp: FnInput) -> ReviewState:
        f = inp["fn"]  # TODO: one LLM call over f["source"] + the deterministic findings for these lines
        return {"findings": [Finding(file=f["file"], line=f["changed"][0], severity="info", tool="llm",
                                     message=f"stub: would review {f['name']} (L{f['start']}-L{f['end']}, {len(f['changed'])} changed lines)")]}

    def aggregate(st: ReviewState) -> ReviewState:
        unique = {(f["file"], f["line"], f["message"]): f for f in st["findings"]}.values()  # dedupe
        return {"ranked": sorted(unique, key=lambda f: (SEVERITY[f["severity"]], f["file"], f["line"]))}

    def needs_fix(st: ReviewState) -> Literal["propose_fix", "report"]:
        return "propose_fix" if any(f["severity"] == "blocking" for f in st["ranked"]) else "report"

    def propose_fix(st: ReviewState) -> ReviewState:
        n = st.get("attempts", 0) + 1  # TODO: LLM writes a unified diff for the blocking findings
        note = f" (addressing: {st['feedback']})" if st.get("feedback") else ""
        return {"patch": f"--- stub patch v{n}{note}\n+ use a parameterized query", "attempts": n}

    def human_approval(st: ReviewState) -> Command[Literal["apply_and_test", "propose_fix", "report"]]:
        d = interrupt({"patch": st["patch"], "blocking": [f for f in st["ranked"] if f["severity"] == "blocking"]})
        if d["approve"]:
            return Command(goto="apply_and_test")
        if st["attempts"] >= MAX_PROPOSALS:
            return Command(goto="report", update={"outcome": f"patch rejected {MAX_PROPOSALS}×: left to a human"})
        return Command(goto="propose_fix", update={"feedback": d["feedback"]})

    def apply_and_test(st: ReviewState) -> ReviewState:
        return {"test_result": "fail" if fail_tests else "pass"}  # TODO (Week 4): apply in a sandbox, run pytest

    def after_test(st: ReviewState) -> Literal["report", "propose_fix"]:
        if st["test_result"] == "pass" or st["attempts"] >= MAX_TRIES:
            return "report"
        return "propose_fix"

    def report(st: ReviewState) -> ReviewState:
        outcome = st.get("outcome") or (
            "no blocking findings" if not st.get("patch")
            else f"patch v{st['attempts']}: tests {st['test_result']}" + (" → gave up" if st["test_result"] == "fail" else "")
        )
        rows = [f"- **{f['severity']}** `{f['file']}:{f['line']}` [{f['tool']}] {f['message']}" for f in st.get("ranked", [])]
        return {"outcome": outcome, "report": f"## Review ({outcome})\n" + ("\n".join(rows) or "- no changed Python")}

    b = StateGraph(ReviewState)
    for node in (ingest, parse_ast, static_check, security_scan, logic_review, aggregate,
                 propose_fix, human_approval, apply_and_test, report):
        b.add_node(node.__name__, node)
    b.add_edge(START, "ingest")
    b.add_edge("ingest", "parse_ast")
    b.add_conditional_edges("parse_ast", fan_out, ["static_check", "security_scan", "logic_review", "report"])
    for worker in ("static_check", "security_scan", "logic_review"):
        b.add_edge(worker, "aggregate")  # aggregate waits for the whole parallel super-step, runs once
    b.add_conditional_edges("aggregate", needs_fix, ["propose_fix", "report"])
    b.add_edge("propose_fix", "human_approval")
    b.add_conditional_edges("apply_and_test", after_test, ["report", "propose_fix"])
    b.add_edge("report", END)
    return b.compile(checkpointer=checkpointer)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="HEAD", help="diff against this commit (HEAD = uncommitted changes)")
    p.add_argument("--mermaid", action="store_true")
    p.add_argument("--fake-blocking", action="store_true", help="security_scan reports one blocking finding")
    p.add_argument("--fail-tests", action="store_true", help="apply_and_test always fails")
    p.add_argument("--auto-approve", action="store_true")
    a = p.parse_args()
    root = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip())
    graph = build(root, a.fake_blocking, a.fail_tests, InMemorySaver())
    if a.mermaid:
        print(graph.get_graph().draw_mermaid())
        return

    cfg = {"configurable": {"thread_id": f"review-{a.base}"}}
    inputs: dict | Command = {"base": a.base}
    while True:
        for upd in graph.stream(inputs, cfg, stream_mode="updates"):
            for node, delta in upd.items():
                if node == "__interrupt__":
                    continue
                keys = {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in (delta or {}).items() if k not in ("diff", "report")}
                print(f"  [{node}] {keys}")  # lists/dicts shown as their length
        st = graph.get_state(cfg)
        if not st.interrupts:
            break
        pay = st.interrupts[0].value
        print(f"\n── PAUSED for approval ──\n{pay['patch']}\nblocking: {pay['blocking']}")
        ans = "" if a.auto_approve else input("approve [Enter] · feedback to revise > ").strip()
        inputs = Command(resume={"approve": True} if ans == "" else {"approve": False, "feedback": ans})

    final = graph.get_state(cfg).values
    print("\nchanged functions:")
    for f in final.get("functions", []):
        print(f"  {f['file']}:{f['start']}-{f['end']}  {f['name']}  changed={f['changed'][:6]}{'…' if len(f['changed']) > 6 else ''}")
    print("\n" + final["report"])


if __name__ == "__main__":
    main()
