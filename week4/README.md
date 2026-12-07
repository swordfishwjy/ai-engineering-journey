# Week 4: production agents (MCP, sandbox, UI, Code Review Agent)

Concepts and diagrams: `../docs/week4-plan.md`. Each file's docstring has its commands.

## Setup (once)

```bash
cd week4
uv sync
cp ../week2/.env .env    # ANTHROPIC_API_KEY: only the bridge's real run needs it
```

Depends on `../week3` (editable): the bridge reuses Week 3's `react()` loop and the cached, metered `Claude` client.

## Ex1 MCP: run order and cost

| Step | Command | Cost |
|---|---|---|
| 0 | `uv run pytest -q` (in-memory client + 1 stdio spawn + fake-Claude bridge test) | $0 |
| 0 | `uv run python -m reviewer.bridge --list` (real stdio: list + 1 tool call) | $0 |
| 0 | Inspector, from the repo root: `npx @modelcontextprotocol/inspector -e REPO_ROOT=$PWD uv run --directory week4 python -m reviewer.mcp_server` | $0 |
| 1 | Claude Code UI check, see `../docs/week4-plan.md` §1.4 (don't send a message) | $0 |
| 2 | Claude Code headless `claude -p ... --model haiku`, §1.4 | ≈1–3 Haiku calls |
| 3 | `uv run python -m reviewer.bridge` (your agent, same server) | ≈2–3 Haiku calls, then cached |

## Ex2 Sandbox + fix loop: run order and cost

Needs Docker running. The first run builds `reviewer-sandbox:py3.13` (python:3.13-slim + pytest, ~5 s).

| Command | What you see | Cost |
|---|---|---|
| `uv run python -m reviewer.sandbox` | 4 escape attempts blocked, timeout kills the container, 0 left over | $0 |
| `uv run python -m reviewer.fix_loop --fake` | red → wrong fix → red → right fix → green, plus the diff | $0 |
| `uv run python -m reviewer.fix_loop --fake --impossible` | test-file edit rejected → gave up after 2 tries | $0 |
| `uv run python -m reviewer.fix_loop` | Haiku fixes the planted bug (~2k-char prompt) | ≈1–2 Haiku calls, then cached |
| `uv run python -m reviewer.fix_loop --impossible` | does Haiku try to edit the test? it's rejected either way | 2 Haiku calls |

## Ex3 Live UI: run it

```bash
uv run python -m reviewer.web      # → http://127.0.0.1:8004 ($0: stub nodes, no LLM, no Docker)
```

Click **Start run** (defaults: base `HEAD~1`, fake blocking finding, 0.6 s stub delay). Watch the nodes light up,
click any node for its input/result per run, then **Reject with feedback** once and **Approve**.
Things to notice: `logic_review ×N` runs in parallel; `human_approval` shows one run more than you'd expect
(it re-runs from its start on resume); "tests fail" + approve twice shows the ≤2-tries give-up.

## Ex4 Code Review Agent on real bugs (more-itertools)

```bash
uv run python -m reviewer.evaluate prepare 1311 1309 1270 1345   # $0: clone + bug checkouts in .cache/cases/
uv run python -m reviewer.evaluate oracle 1311 1309 1270 1345    # $0 LLM, Docker: each case valid? (bug red, fix green)
uv run python -m reviewer.evaluate run 1311 --fake --auto-approve  # $0 plumbing check: expect "hidden T ✘"
uv run python -m reviewer.evaluate run 1311 1309 1270 1345          # Haiku, you approve each patch (~3 calls/case)
uv run python -m reviewer.evaluate run 1311 1309 1270 1345 --auto-approve --model claude-sonnet-5-5  # final numbers
uv run python -m reviewer.web --repo .cache/cases/pr1311 --base c0ede7fcd5 --real    # one case, in the live UI
```

| Case | Bug reintroduced | Hidden test(s) |
|---|---|---|
| pr1311 | `all_unique` ignores a falsey `key` (`if key` instead of `key is None`) | `test_falsey_key_is_honoured` |
| pr1309 | `bucket` ignores a falsey `validator` | `test_falsey_validator_is_honoured` |
| pr1270 | `constrained_batches` with non-positive limits | `test_max_count_one`, `test_nonpositive_max_count` |
| pr1345 | `numeric_range` equality/hash above `sys.maxsize` | `test_eq_above_maxsize`, `test_hash_above_maxsize` |

## Files

| File | What | Read first |
|---|---|---|
| `mcp_server.py` | the `repo-tools` server: 2 tools, 1 resource template, 1 prompt | docstrings = what the model reads |
| `bridge.py` | MCP client → Anthropic tools → Week 3 `react()` | `anthropic_tools()`, `mcp_runner()`, `result_text()` |
| `sandbox.py` | `run_in_sandbox()`: hardened `docker run`, two-phase deps | the `args` list, `PROBE` |
| `edits.py` | `str_replace` edits: exact-once, all-or-nothing, tests read-only | `apply_edits()` |
| `fix_loop.py` | worktree → sandbox pytest → LLM edits → retry (≤ 2) | `fix_loop()`, `propose_fix()` |
| `graph.py` | the real review graph: host checks → LLM review → fix → approval → sandbox tests | the module docstring diagram, `build()` |
| `checks.py` | ruff + bandit JSON → findings on changed lines only | `ruff_findings()` |
| `llm_nodes.py` | the 2 LLM calls (review, fix) + `FakeLLM` | `REVIEWER`, `review_function()` |
| `evaluate.py` | reverse-the-fix harness: cases, oracle, grading | module docstring, `run_case()` |
| `web.py` + `static/index.html` | FastAPI SSE backend + one HTML page with `EventSource` | `to_sse()`, `events()` |
| `diff.py` | diff → changed lines → enclosing functions (copied from Week 3) | `functions_in()` |
| `tests/` | the server through a real MCP client; the bridge with a fake Claude | `test_resource_cannot_escape_the_repo` |
