# Week 4 takeaways: production agents (MCP, sandbox, live UI, Code Review Agent)

> **What this is:** an interview-review sheet.
> **Setup:** `claude-haiku-5-5` for every model call. `mcp` 2.3.0, `langgraph` 1.2.25 + `langgraph-checkpoint-postgres` 3.2.1, `fastapi` 0.165.2, `anthropic` 2.17.0, `ruff` 0.17.6, `bandit` 1.9.4, Docker 29.10, Claude Code 2.1.334.
> **Where the numbers come from:** token counts are from my real runs (the metered client and the response cache). Graph, UI and sandbox mechanics were checked with a fake LLM ($0) against real git, real Docker and real Postgres.
> **Code:** `week4/src/reviewer/`. **Concepts and diagrams:** `docs/week4-plan.md`. **Flow diagram:** the "Code Review Agent Flow" artifact.

---

## 1. The week in one picture

```
 Mon–Tue  MCP: one tool server, two hosts
          repo-tools server ──stdio JSON-RPC──┬── Claude Code (someone else's agent)
          git_diff · changed_functions        └── bridge.py → Week 3 react() (my agent)
          repo://file/{+path} · review_diff

 Wed–Thu  untrusted code runs only in a box
          LLM edits (str_replace) ─→ temp copy ─→ docker run --network none --read-only … pytest ─→ tail ─→ LLM (≤ 2 tries)

 Fri      see what the agent is doing NOW
          graph.astream(stream_mode=["tasks","updates","custom"]) ─→ SSE ─→ one HTML page (EventSource)

 Sat      the Code Review Agent, graded on real bugs
          git/ast/ruff/bandit (host) ─→ Claude per function ─→ fix ─→ YOU approve ─→ sandbox tests ─→ report
          eval: reintroduce a merged fix's bug, hide its new test T, ask "is T green after the agent's patch?"

 Sun      ship: checkpoints in Postgres, so "approve tomorrow" survives a restart
          docker compose (Postgres only) + uv run reviewer.web on the host
```

**One sentence:** production agent work is mostly *boundaries*. Decide what the model may see (MCP results, prompts), what it may do (text edits, never files), where its output may run (a no-network container), when a human must say yes (before side effects), and what must survive a crash (checkpoints).

---

## 2. Concepts, one by one

### MCP: the protocol (Mon–Tue, `mcp_server.py`)

- **Why it exists:** M agents × N tools becomes M + N. A tool server is written once, and any host (Claude Code, Claude Desktop, my own bridge) can use it.
- **Shape:** host → client → server, JSON-RPC 2.0 over **stdio** (a local child process, newline-delimited messages) or **Streamable HTTP** (remote).
- **The three primitives differ by who triggers them:**

| Primitive | Who triggers it | Mine |
|---|---|---|
| **Tool** | the *model* decides to call it | `git_diff(base)`, `changed_functions(base)` |
| **Resource** | the *app* (or user) attaches it as context | `repo://file/{+path}` |
| **Prompt** | the *user* invokes it (a slash command in Claude Code) | `review_diff` |

- **SDK v2 gotchas (2.3.0):**
  - `FastMCP` is now `MCPServer`. v1 tutorials raise `ModuleNotFoundError`.
  - A `{path}` template doesn't match `/`. Use `{+path}`.
  - A `list[Model]` return becomes **one text block per item** (71 for a big diff). Return one wrapper model.
  - A non-model return lands in `structured_content` as `{"result": ...}`.
  - **A failing tool is a result, not an exception:** `ToolError` and bad arguments both come back as `is_error=True`, so the model can read the error and retry.
- **Stdio facts that bite:**
  - **`print()` in a stdio server corrupts the stream.** stdout *is* the protocol channel.
  - **The child gets a minimal env** (HOME, LOGNAME, PATH, SHELL, TERM, USER) plus whatever you pass in `env=`, so `REPO_ROOT` must be passed explicitly.
  - **Shutdown:** close stdin → wait about 2 s → SIGTERM the process tree → SIGKILL.
- **Security:**
  - **An MCP server runs with your privileges,** and its tool descriptions become prompt context. Trust it, pin it, give it least privilege.
  - **Validate arguments:** `base` starting with `-` is a git *option* (`--output=/etc/x`), not a commit. Argument injection, rejected.
  - **Contain paths:** `resolve()` + `is_relative_to(root)` + `is_file()`, because symlinks ignore `..` checks.
  - **Tool results are untrusted data** that ends up in the model's context.
- **Design output for tokens:** changed lines as `"84-94"`, not 11 integers. Tool results were about 70% of the bridge's input tokens (§3).

### The bridge: MCP → my own agent (Mon–Tue, `bridge.py`)

```
bridge.py ── spawns ──→ python -m reviewer.mcp_server   (stdio; env={"REPO_ROOT": ...})
   │ list_tools()  → Anthropic tool defs (name, description, inputSchema)
   │ react(..., tools=those, run_tool=mcp_runner)       ← Week 3's loop, unchanged
   └ tool_use → session.call_tool() → compact JSON of structured_content (+ is_error) → tool_result
```

- **A bridge is a translator.** It is an MCP *client* on one side and an Anthropic *tool provider* on the other. The server never knows which model is calling it.
- **Same server, two hosts** is the point of MCP. Claude Code was my second check: does a *different* agent pick my tools from their descriptions alone?
- **Cheapest-first testing:**
  1. pytest with the in-memory `Client(server)`, $0;
  2. Inspector, $0;
  3. Claude Code `/mcp` listing without sending a message, $0;
  4. one headless `claude -p --model haiku` call;
  5. then my bridge.

  Fix protocol bugs where they're free.

### Sandboxing LLM-written code (Wed–Thu, `sandbox.py`)

```bash
docker run --rm --name <run-id> --network none --read-only --tmpfs /tmp:size=64m \
  --cap-drop ALL --security-opt no-new-privileges --user $(id -u):$(id -g) \
  --memory 512m --cpus 1 --pids-limit 256 -v <copy>:/work:ro reviewer-sandbox:py3.13 python -m pytest ...
```

| Flag | Stops |
|---|---|
| `--network none` | exfiltration and downloads: **the** flag that keeps a sandbox from becoming a data leak |
| `--read-only` + tmpfs, `/work:ro` | rewriting the tests to pass, or persisting anything |
| `--cap-drop ALL`, `no-new-privileges`, non-root `--user` | privilege escalation inside the container |
| memory / CPU / PID limits | fork bombs, memory blow-ups |
| timeout → `docker kill <name>` | **killing the `docker` CLI does not stop the container** |

- **Two-phase dependencies:** install with the network on, from trusted inputs (the image has pytest baked in), *then* run untrusted code with the network off. Never both at once.
- **Containers share the host kernel.** That's fine for your own machine. Hostile multi-tenant code needs gVisor or microVMs (Firecracker, as E2B uses).
- **Merge stderr inside the container** (`sh -c 'exec "$@" 2>&1'` + `PYTHONUNBUFFERED=1`). Docker forwards two streams, so merging on the host reordered a traceback and made a test flaky.

### Edits and the fix loop (Wed–Thu, `edits.py`, `fix_loop.py`)

- **`str_replace` edits, not whole files:** `{path, old, new}`, where `old` must match **exactly once**.
  - **All-or-nothing:** if any edit fails, nothing is written.
  - **Test files are protected:** the fixer can't make the tests pass by editing them. The `TAMPER` scripted fix proved the rejection.
  - **Dry run first** (`plan_edits`), then `unified_patch` for a human to read.
- **The loop is Reflection with a checkable critic:** pytest decides, not the LLM.
- **≤ 2 tries:** a third try rarely helps and always costs.
- **Feedback = the tail of the test output** (last ~60 lines + exit status) plus a **one-line history** per earlier attempt. My first version re-sent the previous traceback inside the history, so the prompt carried the same traceback twice.
- **Exit code 5 = "no tests collected."** It's not a failure, and it's not a pass either. Report it as "no tests to run".

### A live UI for a graph (Fri, `web.py`, `static/index.html`)

| Stream mode | Tells you | Used for |
|---|---|---|
| `tasks` | a node **started** (with input) / **finished** (with result or error) | lighting nodes up; the only mode that reports a start |
| `updates` | the state update per node, plus `__interrupt__` | only `__interrupt__`: a finished task's result *is* the update, so sending both doubles the traffic |
| `custom` | anything a node writes via `get_stream_writer()` | progress messages ("reviewing Greeter.hello") |

- **`EventSource` is GET-only and auto-reconnects.** So the POST routes queue an input, the GET route only streams, and the page closes the stream on `end`. Otherwise every reconnect would start the run again.
- **One stream per run:** set the `streaming` flag *with no `await` between check and set*. asyncio can only switch tasks at an `await`, so an `await` in between is a race. Found on the live server, not in theory (§5).
- **A cut stream resumes from the checkpoint:** GET with nothing queued but `state.next` set → `astream(None, ...)`.
- **Everything is rendered with `textContent`.** Diffs and findings come from the code under review, so they are untrusted and `innerHTML` would be an XSS.
- **Clip what you stream:** strings at 4,000 chars. Each task-start event still carries the node's full input (~80 KB), so a run streams ~426 KB. Clipping the lists is the next cut.

### The Code Review Agent (Sat, `graph.py`, `checks.py`, `llm_nodes.py`)

```
ingest → parse_ast ─Send→ static_check (ruff) ─┐
                    ─Send→ security_scan (bandit)┴→ triage (join) ─Send ×N→ logic_review → aggregate
   → [blocking?] → propose_fix → human_approval ─approve→ apply_and_test ─pass→ report
                        ▲              └─reject + feedback─┘      │ fail, tries < 2
                        └─────────── test output ─────────────────┘
```

- **Deterministic before LLM:**
  - git + `ast` turn the diff into changed functions;
  - ruff and bandit (JSON output) produce findings, **filtered to changed lines**;
  - Claude then sees one function at a time: numbered source (`>` marks changed lines) + its `-U0` hunks + the tool findings for its lines.
- **A join is `add_edge([a, b], "triage")`:** it runs once, after *both* parallel checks, so every `logic_review` gets their findings.
- **Validate the model's output against facts:** a finding outside its function is dropped and counted (`dropped`). It's the code-review version of Week 2's citation check.
- **The human sees only patches that apply:** dry-run, plus one self-correction when an `old` string doesn't match.
- **Each test run starts fresh:** a new copy of *tracked* files only, so `.env` and other untracked files never reach the container, and nothing carries over between tries.
- **Budgets everywhere:** 3 proposals, 2 test runs, an explicit `recursion_limit`.

### Evaluating on real bugs: reverse the fix (Sat, `evaluate.py`)

```
merged fix X (more-itertools)          bug checkout = X's first parent (the bug, before T existed)
   ├── src change   → reversed = the diff the agent reviews     (no PR title: it IS the answer)
   └── new tests T  → hidden; the grader overlays them after the agent's patch
grade:  agent's own tests  (T absent: a wrong fix can pass)
        hidden T           ← the real score
        full suite         (no regressions)
```

- **An oracle first:** the bug must fail T and the real fix must pass it. Otherwise the case is broken, not the agent.
- **"Agent tests pass" proves little.** A test in `test_review.py` shows a wrong fix passing the agent's own tests and failing T. That gap is why the maintainers' regression test must stay hidden.
- **Report a hit rate with n,** not an anecdote.

### Shipping: durable checkpoints, honest topology (Sun)

- **`InMemorySaver` → `AsyncPostgresSaver`:** a run paused at `human_approval` is just a checkpoint, so with Postgres "approve tomorrow" survives a restart.
  - `from_conn_string(url)` as an async context manager;
  - `setup()` creates or migrates its tables and is safe to run every start;
  - **the saver binds to the event loop it's created in,** so uvicorn must serve inside that same loop (`uvicorn.Server(config).serve()`, not `uvicorn.run`).
- **The process forgets; the database remembers.** After a restart, an unknown thread id → `aget_tuple()` → rebuild the graph object and read its state from Postgres. The pending question is re-sent; nothing re-runs.
- **Option 4: a Postgres-only compose, with the app on the host.**
  - **Why not the containerized app:** that needs the `docker.sock` mount, which is root on the host.
  - **And it breaks the sandbox:** the sandbox's `-v tmpdir:/work` would resolve on the *host*, not inside the app container, so pytest would see an empty folder.
  - Two commands instead of one, and the README says why.

---

## 3. My results

**MCP, one question ("which functions changed since HEAD~1?") through two hosts, Haiku:**

| Host | Calls | Input tokens | Output tokens | Notes |
|---|---|---|---|---|
| Claude Code headless (`-p`, only my server, `--tools ""`) | 1 session | 20.4k | | ≈ $0.0032 shown; on a subscription login that's an estimate, not a bill |
| My bridge (Week 3 `react()` + MCP) | 2 | **5,156** | 737 | the tool result was ~70% of the input |

- Both picked `changed_functions` from its description alone. The description *is* the tool's UI.
- **My agent used ~4× fewer input tokens.** *Speculation:* the gap is Claude Code's own system prompt and harness, which a general-purpose agent carries on every call.

**Code Review Agent on 4 reintroduced more-itertools bugs (Haiku 5.5, `--auto-approve`):**

| Case | Bug | Flagged | Proposals | Hidden T | Full suite |
|---|---|---|---|---|---|
| pr1311 | `all_unique`: `if key` instead of `key is None` | ✔ | 1 | ✔ | ✔ |
| pr1309 | `bucket`: `validator or (lambda …)` | ✔ | 1 | ✔ | ✔ |
| pr1270 | `constrained_batches`: `max_count <= 0` check removed | ✘ (rated *warning*) | 0 | ✘ | ✘ |
| pr1345 | `numeric_range` `__eq__`/`__hash__` via `len()` above `sys.maxsize` | ✔ (2 blocking) | 1 | ✔ | ✔ |

- **3/4 fixed on the first proposal, with T green.** 8 calls, 10.1k in + 4.1k out tokens for all four cases. 0 findings dropped.
- **The miss was severity, not detection.** Haiku named line 4964 and gave a reproducing call (`constrained_batches([b'1', b'1'], 10, max_count=0)` yields a batch instead of raising), then labeled it `warning`. Only `blocking` findings trigger a fix. The gate's input is the model's *calibration*, and that's a separate thing to measure.
- **Caveat: n = 4 from one repo,** all small one-function bugs. Not a hit rate to quote.

**Mechanics (fake LLM, $0):**

| Experiment | Result |
|---|---|
| UI run on this repo's last commit | dozens of parallel `logic_review` tasks start within ~0.3 s; ~426 KB of SSE per run |
| Two GETs on one run, before the guard | both streams executed the whole graph: **85 tasks per stream** on one thread |
| Reject once, then approve | `human_approval` started 4× for 2 decisions (it re-runs from its start on every resume) |
| Restart with Postgres (`test_postgres.py`) | new app + new connection → the same proposal came back → approve → done |
| Tests | 42 passing (in-memory MCP client, real stdio spawn, Docker sandbox, real Postgres, fake Claude) |

---

## 4. Interview questions, with short answers

1. **What problem does MCP solve, and what are its primitives?**
   - It standardizes tool integration: M + N adapters instead of M × N.
   - **Tools** are model-invoked, **resources** are app-attached context, **prompts** are user-invoked templates.
   - Transport: stdio locally, Streamable HTTP remotely, JSON-RPC either way.
2. **What are the security risks of MCP servers?**
   - They run with your privileges, and their descriptions and results enter the model's context (prompt injection, "tool poisoning").
   - Pin and review the servers you install; give them least privilege; validate every argument (argument injection, path traversal); treat results as data.
3. **How do you sandbox LLM-written code?**
   - A disposable container with no network, a read-only root plus tmpfs, all capabilities dropped, no-new-privileges, a non-root user, CPU/memory/PID limits, and a timeout that kills the *container*.
   - Install dependencies before the untrusted step, never with the network on during it.
   - For hostile multi-tenant code: gVisor or microVMs, because containers share the kernel.
4. **Why `str_replace` edits instead of letting the model rewrite files?**
   - They're small, reviewable and verifiable: exact-once matches, all-or-nothing, a dry run before anything is written.
   - Fewer output tokens, no accidental rewrites of unrelated code.
   - Protected paths (tests) are enforceable.
5. **How do you keep a write → test → fix loop from burning money?**
   - A try budget (≤ 2).
   - Feed back the output tail and failing test names, not the whole log.
   - One-line history per attempt.
   - Fresh state per try, and a "gave up" outcome as a normal result.
6. **How do you show a long-running agent's progress in a UI?**
   - Stream `tasks` (node start/finish), `custom` (node messages) and `__interrupt__` over SSE.
   - POST to change state, GET only to stream; guard against duplicate streams; resume a cut stream from the checkpoint.
   - Escape everything, because it comes from untrusted input.
7. **Why deterministic tools before the LLM in code review?**
   - They're free, exact and reproducible.
   - They shrink the model's job to judgment on small, line-anchored units.
   - The model's output can then be validated against facts: findings outside the function get dropped.
8. **How do you evaluate a code-review or fix agent honestly?**
   - Real bugs with hidden regression tests: reverse merged fixes, hide the fix's new tests, grade on them plus the full suite.
   - Check every case with an oracle first.
   - Never let the agent see the PR title or the test.
   - Report n, not a demo.
9. **Your agent found the bug but didn't fix it. What happened?**
   - A gate on the model's own severity label: it said "warning", and only "blocking" proceeds.
   - Detection and calibration are separate metrics.
   - Fixes: calibration rules in the prompt, a different gate (warnings with a concrete failing input also proceed), or a stronger model. Evaluate on *more* cases, not the 4 you tuned on.
10. **Where does the human approval go, and what must it show?**
    - Right before the first side effect (here: running code, even sandboxed). It shows the exact patch and the diagnosis.
    - Approve, or reject with feedback that loops back to the fixer, with a proposal budget.
    - The interrupt node re-runs from its start on resume, so it must have no side effects.
11. **How do you make "approve tomorrow" work?**
    - A durable checkpointer (Postgres) and the same `thread_id`.
    - The paused state lives in the database; the server can restart.
    - The client keeps the thread id (here in the URL), and the server rebuilds the run from its checkpoint and re-sends the pending question.
12. **Why didn't you put the app in Docker Compose?**
    - The app starts sandbox containers. Inside a container that means mounting `docker.sock` (root on the host), and the sandbox's bind mounts would resolve on the host, not inside the app container.
    - A Postgres-only compose with the app on the host is simpler and honest.
    - For a real multi-user deployment: a hosted sandbox or a separate runner service.

---

## 5. War stories (the things that bit me)

| What happened | Lesson |
|---|---|
| `changed_functions` returned 71 separate text blocks | MCP renders a `list[Model]` as one block per item. Return a wrapper model, and design tool output for the token budget. |
| A sandbox test flaked: the traceback printed *before* earlier output | Docker forwards stdout and stderr as two streams. Merge them inside the container and run Python unbuffered. |
| The retry prompt carried the same traceback twice | The history repeated the last test output. History = one line per attempt; full detail only for the latest. |
| The UI ran the whole graph twice on one thread (85 tasks per stream) | A second GET during a run took the "resume mid-run" path. Guard with a flag, and **set it with no `await` after the check**: my first fix had one in between and still raced. |
| pr1270 "missed", but the cached review had found the exact bug | Read what the model actually said before concluding. The failure was the severity label feeding a gate. |
| `except OSError` for "Postgres is down" | `psycopg.OperationalError` is *not* an `OSError`. Checked it instead of trusting my own comment. |
| The plan's one-command compose would have broken the sandbox | Bind mounts through a mounted docker socket resolve on the host. Trace where each path *actually* lives before containerizing. |
| `pkill -f` killed its own shell (exit 144) | The pattern matched the command line running it. Kill by PID (`lsof -iTCP:8004`). |

---

## 6. If I had more time *(speculation: not measured)*

- **Grow the eval to 20+ cases across 2–3 repos.** Then measure detection and severity calibration separately, Haiku vs Sonnet, and variance with the cache off.
- **Fix the severity gate:** let warnings that include a concrete failing input go to the fixer too. I'd expect pr1270 to flip, at the price of more proposals on noise.
- **Edit in the approval panel** (the human tweaks the patch directly), as in Week 3.
- **GitHub wiring:** `gh pr diff` for real PRs; post the report only on a fork or test repo I own; a webhook with signature verification for a real bot.
- **Traces across runs** (Week 5: Langfuse or Phoenix): latency and cost per node, not just per run.
- **Clip lists in UI events** to cut the ~426 KB per run.
- **A run list in Postgres,** so the UI can show past and paused runs without a saved URL.

---

## Sources

- Model Context Protocol docs (modelcontextprotocol.io): Architecture, Server concepts, Transports, Security best practices
- MCP Python SDK v2 (github.com/modelcontextprotocol/python-sdk): `docs/whats-new.md`, `docs/migration.md`
- Claude Code docs: MCP (`--mcp-config`, `--strict-mcp-config`, `/mcp`, prompts as slash commands), headless mode
- Docker docs: `docker run` security options, resource constraints; gVisor and Firecracker docs for the kernel-sharing caveat
- LangGraph docs: Streaming (`tasks`, `updates`, `custom`, v2 parts), Send, Interrupts, Persistence; `langgraph-checkpoint-postgres` source (`AsyncPostgresSaver.setup`, loop binding)
- FastAPI docs: `fastapi.sse` (`EventSourceResponse`, `ServerSentEvent`); MDN: `EventSource` (GET-only, auto-reconnect)
- SWE-bench (Jimenez et al., 2023) for the "real issues + hidden tests" evaluation idea
- My code: `week4/src/reviewer/` (mcp_server, bridge, sandbox, edits, fix_loop, checks, llm_nodes, graph, evaluate, web, config)
