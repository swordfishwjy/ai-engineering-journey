"""Record the eval runs as replayable traces for the static demo site (../code-review-demo). $0, no API key.

    uv run python -m reviewer.record_demo                 # the 4 eval cases → code-review-demo/data/traces/
    uv run python -m reviewer.record_demo 1311            # just one

Every model answer comes from .cache/llm: the REAL Haiku responses saved when `evaluate run` called the API.
ReplayLLM refuses a cache miss, so this script can never make a live call. Same graph, same inputs, same
event shape as the live UI (web.to_sse); the sandbox and the grader run for real (Docker).
"""

import argparse
import asyncio
import json
import re
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from agents.llm import Meter, _Messages  # Week 3's disk cache: same key → same file
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .evaluate import CACHE, REPO, ensure_clone, failed, make_case, pr_commit, score
from .fix_loop import git
from .graph import build
from .sandbox import ensure_image
from .web import MODES, clip, to_sse

MODEL = "claude-haiku-5-5"  # what `evaluate run` used (Week 3's agent_model): part of the cache key
CASES = [1311, 1309, 1345, 1270]
OUT = Path(__file__).parents[3] / "code-review-demo" / "data" / "traces"  # imported at build time, not served raw


class ReplayLLM:
    """`.messages.parse` served only from the cache; a miss raises instead of calling the API."""

    def __init__(self, cache: Path = CACHE / "llm") -> None:
        # api_key=None: even if the existence check below were wrong, _need_key() would stop a live call
        self._m = _Messages(SimpleNamespace(api_key=None), Meter(), cache)
        self.calls: list[dict] = []
        self.messages = self

    async def parse(self, **kw):
        path = self._m._path("parse", kw)
        if not path.exists():
            raise LookupError(f"no recorded response for this request ({path.name}): refusing a live API call")
        resp = await self._m.parse(**kw)
        prompt = kw["messages"][0]["content"]
        fn = re.search(r'<function file="[^"]*" name="([^"]+)"', prompt)
        self.calls.append({
            "kind": "review" if kw["output_format"].__name__ == "Review" else "fix",
            "function": fn[1] if fn else None,
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "generated_on": date.fromtimestamp(path.stat().st_mtime).isoformat(),  # when the API answered
        })  # fmt: skip
        return resp


def scrub(text: str, paths: list[tuple[str, str]], forbidden: list[str]) -> str:
    """Local paths → <repo>/<home>; then refuse to write anything that still leaks them."""
    for p, to in paths:
        text = text.replace(p, to)
    leaks = [f for f in forbidden if f and f in text]
    if leaks:
        raise ValueError(f"trace still contains private strings: {leaks}")
    return text


async def record(pr: int, llm: ReplayLLM) -> dict:
    case = await make_case(await ensure_clone(), await pr_commit(pr), f"pr{pr}")
    graph = build(case.root, llm, model=MODEL, checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": case.name}, "recursion_limit": 60}
    inputs: dict | Command = {"base": case.fix, "context": ""}  # exactly what run_case sends: cache keys match
    events: list[dict] = []
    t0 = time.monotonic()
    llm.calls.clear()

    def add(event: str, data) -> None:
        if isinstance(data, dict):
            data.pop("t", None)  # wall clock → t (seconds since start) below
        events.append({"event": event, "t": round(time.monotonic() - t0, 3), "data": data})

    while True:
        async for part in graph.astream(inputs, cfg, stream_mode=MODES, version="v2"):
            if (sse := to_sse(part)) is not None:
                add(sse.event, sse.data)
        st = await graph.aget_state(cfg)
        if not st.interrupts:
            break
        add("approve", {"approve": True})  # the eval ran with --auto-approve: the only recorded decision
        inputs = Command(resume={"approve": True})

    add("end", clip({"status": "done", "outcome": st.values.get("outcome"), "report": st.values.get("report")}))
    row, graded = await score(case, st.values)
    if graded is not None:
        add("grade", clip({
            "hidden_tests": case.hidden,
            "hidden_failed": sorted(set(case.hidden) & failed(graded)),
            "hidden_green": row["hidden T"] == "✔",
            "full_suite_green": row["full suite"] == "✔",
            "output": "\n".join(graded.output.strip().splitlines()[-25:]),
        }))  # fmt: skip

    pr_diff = await git(case.clone, "diff", case.fix, case.bug, "--", *case.src_files)
    usage = {k: sum(c[k] for c in llm.calls) for k in ("input_tokens", "output_tokens")}
    return {
        "case": case.name,
        "pr": pr,
        "pr_url": f"https://github.com/{REPO}/pull/{pr}",
        "repo": REPO,
        "fix_sha": case.fix,
        "bug_sha": case.bug,
        "src_files": case.src_files,
        "hidden_tests": case.hidden,
        "pr_diff": clip(pr_diff),
        "model": MODEL,
        "recorded_on": date.today().isoformat(),  # when this trace was replayed; see llm_calls[].generated_on
        "llm_calls": list(llm.calls),
        "usage": usage,
        "row": row,
        "events": events,
    }


async def main() -> None:
    p = argparse.ArgumentParser(description="record eval runs as demo traces ($0: cached responses only)")
    p.add_argument("prs", nargs="*", type=int, default=CASES)
    a = p.parse_args()

    await ensure_image()
    email = (await git(Path.cwd(), "config", "user.email")).strip()  # checked against, never written
    home = str(Path.home())
    llm = ReplayLLM()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for pr in a.prs:
        print(f"═══ pr{pr}")
        trace = await record(pr, llm)
        paths = [(str((CACHE / "cases" / trace["case"]).resolve()), "<repo>"), (str(CACHE.resolve()), "<cache>"), (home, "~")]
        text = scrub(json.dumps(trace, ensure_ascii=False, indent=1), paths, ["/Users/", email])
        (OUT / f"{trace['case']}.json").write_text(text + "\n")
        rows.append({**trace["row"], "pr": pr, "usage": trace["usage"], "calls": len(trace["llm_calls"])})
        print(f"  {trace['row']['outcome']} · hidden T {trace['row']['hidden T']} · {len(trace['events'])} events")

    if set(a.prs) == set(CASES):
        summary = {"model": MODEL, "recorded_on": date.today().isoformat(), "rows": rows}
        (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
