# Week 4: production agents (MCP, sandbox, UI, Code Review Agent)

Concepts and diagrams: `../docs/week4-plan.md`. Each file's docstring has its commands.
Public demo (replays the eval runs, no live API calls): `../code-review-demo/`, recorded by `reviewer.record_demo`.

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
docker compose up -d --wait        # Postgres for checkpoints (127.0.0.1:5433); see "Ship it" below
uv run python -m reviewer.web      # → http://127.0.0.1:8004  (fake LLM, $0; add --real for Haiku, --memory for no DB)
```

Click **Start run**. Watch the nodes light up, click any node for its input/result, then **Reject with feedback**
once and **Approve**. Things to notice: `logic_review ×N` runs in parallel; `human_approval` shows one run more
than you'd expect (it re-runs from its start on resume). Restart the server while it waits for approval and reload
the page: the URL's `#t-<id>` reattaches and the same proposal comes back from Postgres.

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

### Results (Haiku 5.5, `--auto-approve`, n = 4)

| Case | Flagged | Proposals | Agent's tests | Hidden T | Full suite | Outcome |
|---|---|---|---|---|---|---|
| pr1311 | ✔ | 1 | pass | ✔ | ✔ | patch v1: tests pass |
| pr1309 | ✔ | 1 | pass | ✔ | ✔ | patch v1: tests pass |
| pr1270 | ✘ | 0 | - | ✘ | ✘ | no blocking findings |
| pr1345 | ✔ (2 blocking) | 1 | pass | ✔ | ✔ | patch v1: tests pass |

**3/4 fixed with the hidden regression tests green**, 8 calls, 10.1k in + 4.1k out tokens for all four cases
(one case partly cached). 0 findings dropped as hallucinated locations.

**The miss, pr1270, was severity, not detection.** The review found the bug on the right line, with a concrete
reproduction (`constrained_batches([b'1', b'1'], 10, max_count=0)` yields one batch instead of raising), but rated it
`warning`. Only `blocking` findings go to `propose_fix`, so the run ended at the gate. Ways out, not yet tried:
a reviewer rule like "a change that removes a documented error path is blocking", or sending warnings with a
concrete failing input to the fixer too. With n = 4, tuning the prompt on these cases would overfit: add cases first.

## Ex5 Ship it: run, architecture, decisions, limits

### Run (two commands)

```bash
docker compose up -d --wait                  # Postgres 17 only, 127.0.0.1:5433, volume `checkpoints`
uv run python -m reviewer.web --real         # host app → http://127.0.0.1:8004
```

Needs Docker running (Postgres + the per-test sandbox containers), `uv`, and `ANTHROPIC_API_KEY` in `.env` for `--real`.
Optional: `REVIEW_DB_URL` in `.env` (default `postgresql://reviewer:reviewer@127.0.0.1:5433/reviewer`).
`docker compose down` keeps the checkpoints; `down -v` deletes them.

### Architecture

```mermaid
flowchart LR
  you([you, browser]) -- "POST /runs, /resume<br/>GET SSE events" --> app
  subgraph host["host (uv run)"]
    app["FastAPI + LangGraph graph<br/>git · ast · ruff · bandit"]
  end
  app -- "messages.parse()<br/>diff + findings only" --> claude[(Claude API)]
  subgraph docker["Docker"]
    pg[("Postgres 17<br/>checkpoints")]
    sb["reviewer-sandbox:py3.13<br/>pytest on a patched copy<br/>--network none · read-only · non-root"]
  end
  app -- "AsyncPostgresSaver<br/>127.0.0.1:5433" --> pg
  app -- "docker run --rm<br/>one per test run" --> sb
```

The agent graph, generated by `graph.get_graph().draw_mermaid()` (dotted = conditional edge or `Send`):

```mermaid
graph TD;
  __start__([start]) --> ingest --> parse_ast
  parse_ast -.-> static_check & security_scan
  parse_ast -.-> report
  static_check --> triage
  security_scan --> triage
  triage -.-> logic_review --> aggregate
  triage -.-> aggregate
  aggregate -.-> propose_fix & report
  propose_fix --> human_approval
  human_approval -.-> apply_and_test & propose_fix & report
  apply_and_test -.-> propose_fix & report
  report --> __end__([end])
```

### Design decisions

- **Deterministic before LLM.** git, `ast`, ruff and bandit run first; Claude sees only changed functions, their
  hunks and tool findings on changed lines. Findings it places outside the function are dropped (`dropped`).
- **Claude only reads and writes text.** No tools, no file access: it returns `str_replace` edits (exact-once,
  all-or-nothing, test files read-only), dry-run first, one self-correction on edits that don't apply.
- **A human gate before side effects.** `interrupt()` at `human_approval`; the node re-runs from its start on resume,
  so it has none. Up to 3 proposals, then give up.
- **Untrusted code runs only in the sandbox,** on a temp copy: `--network none`, read-only root + tmpfs,
  `--cap-drop ALL`, `no-new-privileges`, your uid, memory/CPU/PID limits, timeout kills the container by name.
- **≤ 2 test runs** per approved patch; the fixer sees a one-line history and the output tail, not the whole log.
- **Postgres checkpoints:** a run paused for approval survives a restart (`tests/test_postgres.py`).
- **Eval on real bugs with hidden tests** (reverse the fix), not on demos the agent can read the answer from.

### Limitations and threat model

- **Why the app is not containerized (plan §5.2, option 4).** Running it in compose would mean mounting
  `/var/run/docker.sock` (root-equivalent on the host) *and* the sandbox's `-v tmpdir:/work` would then resolve
  on the host, not in the app container, so tests would see an empty folder. Host app + Postgres-only compose keeps
  the tested sandbox path and gives the app no Docker powers beyond your own. Cost: two commands, not one.
- **Containers share the kernel.** Fine for your own machine and known repos; hostile multi-tenant code needs
  gVisor or microVMs (Firecracker).
- **Repo code never runs on the host**, but ruff and bandit parse it there; a parser bug in either is in scope.
- **No auth on the UI.** It binds to 127.0.0.1 only. Postgres credentials are dev-only, also bound to 127.0.0.1.
- **The diff, function source and PR text go to the Claude API.** Don't point it at code you can't send out.
- **n = 4 cases from one repo**, 3/4 fixed. Not a hit rate to quote; it's a harness to grow.
- **The LLM cache** (`.cache/llm`) makes reruns free but hides nondeterminism: delete it to measure variance.
- **The page's run list is in memory.** After a restart a run is found again only via its `#t-<id>` URL.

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
| `evaluate.py` | reverse-the-fix harness: cases, oracle, grading | module docstring, `run_case()`, `score()` |
| `record_demo.py` | eval runs → JSON traces for `../code-review-demo` ($0: cache-only `ReplayLLM`) | `ReplayLLM`, `scrub()` |
| `web.py` + `static/index.html` | FastAPI SSE backend + one HTML page with `EventSource` | `to_sse()`, `events()`, `get_run()` |
| `config.py` + `compose.yaml` | `REVIEW_DB_URL`; Postgres-only compose (option 4) | the compose comments |
| `diff.py` | diff → changed lines → enclosing functions (copied from Week 3) | `functions_in()` |
| `tests/` | the server through a real MCP client; the bridge with a fake Claude | `test_resource_cannot_escape_the_repo` |
