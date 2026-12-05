# Week 3 takeaways: agents and state-machine orchestration

> **What this is:** an interview-review sheet.
> **Setup:** `claude-haiku-5-5` for every call, Week 2's hybrid + rerank search as the only tool, `langgraph` 1.2.25, `anthropic` 2.17.0.
> **Where the numbers come from:** token counts are from my real runs (read back from the response cache). Graph-mechanics numbers are from runs with a scripted fake client against the real index.
> **Code:** `week3/src/agents/`. **Concepts and diagrams:** `docs/week3-plan.md`.

---

## 1. The week in one picture

```
             code picks the path                                           the LLM picks the path
  ◄──────────────────────────────────────────────────────────────────────────────────────────────────►
  single call → chain → ROUTER (Week 2 crag) → parallel → orchestrator–workers → evaluator–optimizer → AGENT (ReAct)
                          │                                   │ (Sat: supervisor)    (Reflection)           │
                          ▼                                   ▼                                            ▼
                LangGraph StateGraph                 Send fan-out, reducers                    loop + step budget
                + checkpointer                       (Sun: Code Review Agent)                  + forced final answer

  LangGraph runtime, per super-step:  run due nodes (parallel) → merge updates via reducers → SAVE CHECKPOINT → follow edges
                                                                                                │
                      everything "advanced" falls out of that checkpoint:  resume · time travel · interrupt() for humans
```

**One sentence:** an agent is a while-loop where the LLM chooses the next action. LangGraph is a state machine that saves its state after every step. Most production "agents" should be workflows with one or two LLM-chosen branches.

---

## 2. Concepts, one by one

### Workflow vs agent (Mon)

- **Workflow** = your code decides the path; the LLM fills in steps. **Agent** = the LLM decides the path, in a loop, with tools, until it decides it's done.
- **Rule:** pick the leftmost (most code-driven) pattern that solves it, and move right only when you can name what the flexibility buys.
- **Agents pay off** when the steps can't be known in advance: debugging, open-ended research, multi-hop questions.
- **Workflows win** on cost, latency, testability and predictability *when the path is known*.
- Both cost models are *distributions*, not constants. My g02 run is the counter-example in §3.

### ReAct with native tool calling (Mon, `react.py`)

| Paper (2022) | Today's API |
|---|---|
| "Thought" text | thinking blocks / text before the tool call |
| "Action: search[...]" parsed from text | a `tool_use` block `{id, name, input}` |
| "Observation" | a `tool_result` block, matched by `tool_use_id` |

Four rules that make the ~30-line loop safe:

1. **A step budget,** with `tool_choice: {"type": "none"}` on the last step, so the model *must* answer with what it has. Without it, the loop either hangs or ends with no answer.
2. **Append `resp.content` unchanged.** Haiku 5.5 returned **thinking blocks** in my runs. The API needs the assistant turn back exactly as sent; editing or dropping blocks gives a 400.
3. **`strict: true` on the tool,** so the input is guaranteed to match the schema and you write no defensive parsing.
4. **Tool results are untrusted data,** not instructions. Wrap them in tags and say so in the system prompt (Week 1 Ex3).

**Cost shape:** every step re-sends the whole history, so cost grows roughly quadratically with step count. Step 2's input (1,999) was 3.3× step 1's (609).

### Plan-and-Execute and Reflection (Mon)

- **Plan-and-Execute:**
  - **What:** one planner call produces a step list, an executor works through it (often with small ReAct loops), and a re-planner revises.
  - **Pros:** a readable, approvable plan; it stays on track on long tasks.
  - **Failure mode:** a bad early plan is followed faithfully. The re-planner is the fix.
- **Reflection (evaluator–optimizer):**
  - **What:** generate → critique → revise.
  - **The design question is the stop condition:** make it *checkable* (tests pass, every citation valid, rubric ≥ 4) plus a round limit. "Until the critic is happy" can run forever.
- **Where they show up in my code:**
  - `team.py`'s `bad_citations()` is a deterministic critic.
  - The Code Review Agent's fix ⇄ test loop is Reflection with `pytest` as the critic.

### LangGraph core (Wed–Thu, `router_graph.py`)

| Concept | What it is | The gotcha |
|---|---|---|
| **State** | one `TypedDict` that every node reads | keep it JSON-plain (dicts, not Pydantic objects): it is serialized at every checkpoint |
| **Node** | `state → partial update` (only the changed keys) | returning the whole state is legal, but hides what changed |
| **Edge** | normal `a → b`, or conditional `fn(state) → next node name` | the conditional edge *is* the router; keep it pure (no I/O) |
| **Reducer** | how an update merges: default overwrite; `Annotated[list, operator.add]` appends | no reducer + parallel writers = lost updates |
| **Super-step** | run the due nodes in parallel → reduce → checkpoint → follow edges | why parallel nodes writing one key need a reducer |
| **Checkpointer + thread** | `compile(checkpointer=InMemorySaver())`; `thread_id` = one run's timeline | a different `thread_id` on resume starts a *new* run |

**The port:** Week 2's `while True:` loop with a `rewritten` flag became a `rewrite → search` cycle plus a guard in the conditional edge. The logic is identical; what's new is that every step is saved.

**Sync vs async nodes:** a plain `def` node is wrapped in `run_in_executor`, so under `ainvoke` it runs in a thread pool. I checked this in the 1.2.25 source (`coerce_to_runnable`). That makes a blocking file write fine in a sync node and wrong in an `async def` one.

### Time travel (Wed–Thu)

```
get_state_history(cfg)            → every checkpoint of the thread, newest first (.values, .next, .config)
invoke(None, cp.config)           → REPLAY from cp: nodes after it re-execute (LLM calls run again)
update_state(cp.config, {...}, as_node="rewrite") → FORK: a new checkpoint "as if rewrite wrote this"; continue with invoke(None, fork)
```

- **Replay and fork both *add* checkpoints; nothing is erased.** My run had 6 checkpoints, became 10 after the replay, and 13 after the fork. Even the replay *branched*: its new checkpoints started from step 2 again.
- **`as_node` decides what runs next:** the graph follows *that node's* outgoing edges. Forking as `rewrite` sends it to `search`.
- **What it's for:**
  - debugging from the exact step that went wrong;
  - "what if the rewrite had been X?" experiments;
  - re-running one checkpoint with a new prompt or threshold.
- **Replay ≠ deterministic:** checkpoints store *state*, not the model's randomness. My disk cache made replays free *and* hid the nondeterminism. Know which one you're measuring.

### Human in the loop (Fri, `hitl.py`)

```python
decision = interrupt(payload)        # 1st run: pause + checkpoint. On resume: returns Command(resume=...)'s value
return Command(goto="save")          # or Command(goto="draft", update={"feedback": ...})
```

- **The node with `interrupt()` re-runs from its first line on resume.** I saw `[review] node started` print twice per review. Any side effect above `interrupt()` runs twice.
- **So side effects go in their own node *after* approval** (`save`), never in the review node.
- **A pause is just a checkpoint.** Nothing runs while waiting. With a durable checkpointer (SQLite or Postgres), "resume tomorrow" is the same `invoke(Command(resume=...), same thread_id)`. With `InMemorySaver`, the pause dies with the process.
- **Show the exact action** (what and where), not just "approve?". Allow approve, reject + feedback, and ideally *edit*. Budget the loop too (3 drafts).
- **Route feedback to the node that caused the problem** (my war story in §5).

### Multi-agent (Sat, `team.py`)

- **What a split buys:**
  - context isolation (the researcher reads 5 docs, the writer sees 3 notes);
  - specialization (different prompt, tools or model per role);
  - parallelism.
- **What it costs:** more tokens (Anthropic's research system reported ~15× a single chat) and coordination bugs: duplicated work, contradictions, ping-pong.
- **Supervisor vs swarm:**
  - **Supervisor (hub and spoke):** one place to budget, log and stop, but an extra hop (and an extra LLM call, if the supervisor is an LLM).
  - **Swarm (peer handoffs):** fewer hops, but the control flow is spread out.
  - Mine was a supervisor written as a **pure conditional edge**: it costs 0 tokens.
- **Share state *fields*, not one message list:** `notes` + `sources` are an explicit contract between agents.
- **Loop prevention, cheapest first:**
  1. A `hops` counter in state.
  2. A checkable exit: every `[source]` is in the set the researcher actually saw.
  3. No-progress detection.
  4. **`recursion_limit` as the last net. Set it yourself:** the default in 1.2.25 is **10,007** (measured), not the 25 older tutorials quote.
- **Demo ($0):**
  - the stub agents' ping-pong stopped at `hops=4`;
  - with the budget at 99, `recursion_limit=12` raised `GraphRecursionError`.

### Fan-out with `Send` (Sun, `code_review.py`)

```python
def fan_out(st):  # a conditional edge returning Sends
    return [Send("static_check", files), Send("security_scan", files)] + [Send("logic_review", {"fn": f}) for f in st["functions"]]
```

- `Send(node, input)` = "run this node with *this* input". It's how you map over a list whose length is only known at runtime: one `logic_review` per changed function.
- **The worker receives only its Send payload,** not the whole state. Give it its own small `TypedDict`.
- **Workers append to `findings`** (a reducer). `aggregate` has an edge from every worker but runs **once**, in the next super-step.
- **Deterministic before LLM:** `git diff -U0` hunk headers → changed lines → `ast` → the *innermost* enclosing function per changed line. The LLM gets small, exact units, and findings cite real lines.

### Keeping an agent week cheap (`llm.py`)

- **One wrapper around the client** counts tokens per role (`ContextVar` label) and caches identical requests on disk (sha1 of the request JSON).
- **Re-runs, replays, and shared calls cost $0.** For example, the router graph's rewrite call is byte-identical to `react --compare`'s.
- **Searching is local** (fastembed + Postgres), so tool calls are free; only reasoning is billed.

---

## 3. My results

**g02** ("open a connection pool once when the server boots… where does that code go?"), Haiku 5.5:

| | Calls | Input tokens | Output tokens | Path taken |
|---|---|---|---|---|
| **ReAct agent** | 2 | **2,608** | 514 | first tool call already searched `"lifespan events startup shutdown"` → answered (lifespan, before/after `yield`) |
| **Workflow** (Week 2 router + 1 answer call) | 3 | 3,833 | 419 | raw-question search scored **−4.06** (low) → rewrite → gray zone → grader: relevant → answer |

- **My prediction was wrong** (the plan said the agent would cost 2–4× more). On g02 the agent used **32% fewer input tokens**.
- **Why:**
  - the model rewrote the query *inside its first tool call*, because it already speaks FastAPI's vocabulary;
  - the workflow paid for a wasted search, a rewrite *and* a grade.
- **Caveat: n = 1.** On easy questions the router takes the high-zone path (search → 1 answer call) and should be cheapest *(speculation: not measured)*. The honest claim is "it depends on how often the gate has to correct the query", which is measurable on the golden set.
- **Output tokens include thinking:** the agent's answer step produced 456 output tokens, some of them thinking.

**HITL on g02 (real run):**
- `retrieve` used the raw question: top hit `websockets.md` at −4.06.
- **Draft 1** (1,735 in / 719 out): "the documents don't cover startup or shutdown".
- I rejected it with feedback. **Draft 2** (2,072 in / 783 out): same conclusion.
- I approved, and the saved answer is an honest refusal. No hallucination, but no answer either. See §5.

**Graph mechanics (fake LLM, real retrieval):**

| Experiment | Result |
|---|---|
| Router graph on g02 | `search(−4.06) → rewrite → search(6.75) → answer`; branch `rewritten` |
| History (`next` per checkpoint, oldest first) | `__start__, search, rewrite, search, answer, ()` |
| Replay from before `rewrite` | rewrite re-ran; history 6 → 10 checkpoints |
| Fork as `rewrite` with the unchanged question (a "bad rewrite") | `search(−4.06) → refuse`; history → 13 |
| Code review of my last commit (`--base HEAD~1`) | 4 files, **7 changed functions**, 7 parallel `logic_review` runs, 1 `aggregate`; $0 |
| Fix loop with failing tests | 2 patches, then "gave up" (MAX_TRIES = 2) |

**Not measured yet:** researcher + writer tokens vs the single agent (`uv run python -m agents.team g02 g01 g03 --compare`).

---

## 4. Interview questions, with short answers

1. **Agent or workflow, how do you decide?**
   - Can you write the steps down in advance? Then use a workflow: cheaper, faster, testable.
   - Use an agent when the path depends on what you discover (debugging, multi-hop research).
   - Measure both on your eval: on my g02 the agent was cheaper because the workflow had to correct a bad first search.
2. **What's in a minimal ReAct loop?**
   - A message list.
   - Call the model with tools; on `tool_use`, run the tools and append `tool_result`s; repeat.
   - A step budget with a forced final answer (`tool_choice: none`).
   - Echo the assistant content unchanged; treat tool results as data.
3. **How do you stop an agent looping forever?**
   - A budget counter in state; a checkable exit criterion; no-progress detection.
   - A hard runtime limit (`recursion_limit`, set explicitly: the default is ~10k in LangGraph 1.2.25).
   - Plus a cost cap per run.
4. **Why LangGraph instead of a while-loop?**
   - Persistence: a checkpoint per step, which gives resume after a crash, pausing for humans, and time travel.
   - Explicit control flow: the diagram is generated from code.
   - For a linear pipeline with none of those needs, plain functions are clearer.
5. **What's a reducer, and when do you need one?**
   - The merge rule for a state key.
   - You need one whenever multiple nodes, or parallel `Send` workers, write the same list. Otherwise the last write wins and updates are silently lost.
6. **Replay vs fork?**
   - **Replay** = `invoke(None, old_config)`: re-executes from there, and LLM calls run again, possibly differently.
   - **Fork** = `update_state(old_config, patch, as_node=...)` then continue: a "what if?" branch.
   - Both add checkpoints; nothing is erased.
7. **How does `interrupt()` work, and what's the classic bug?**
   - It saves a checkpoint and returns control to the caller. `Command(resume=value)` on the same thread re-runs the node *from its start*, and this time `interrupt()` returns `value`.
   - **The bug:** side effects before `interrupt()` run twice. Put them in a node after approval.
8. **Where do you put the human approval gate?**
   - Right before the irreversible side effect (send, merge, delete, pay), showing the exact action and arguments.
   - Choose by policy: tool type, amount, environment.
   - Route rejections to the node that caused the problem.
9. **When is multi-agent worth it?**
   - When a single context would drown (wide research), when roles need different tools or models, or when the work is truly parallel.
   - Otherwise it multiplies tokens and adds coordination failures. Start with one agent plus good tools, and split on a *measured* problem.
10. **How should agents share context?**
    - Explicit state fields (notes, sources, artifacts) rather than one shared transcript.
    - Smaller contexts, clear contracts, and no agent confused by another's tool calls.
11. **Explain map-reduce in LangGraph.**
    - A conditional edge returns `[Send(worker, item) ...]`; the workers run in parallel in one super-step and append through a reducer.
    - A downstream node with edges from the workers runs once, after all of them.
12. **Why deterministic tools before the LLM in code review?**
    - AST, linters and scanners are free, exact and reproducible.
    - They shrink the LLM's job to judgment (logic, intent) on small, line-anchored units, with their findings as context.
    - Fewer hallucinated findings, and every finding cites a line.
13. **How do you test an agent without paying for every run?**
    - A fake client that scripts `tool_use` / `end_turn` responses, for control-flow tests.
    - A real index for tools.
    - A disk cache keyed on the request for re-runs.
    - Real API calls only for quality evals.

---

## 5. War stories (the things that bit me)

| What happened | Lesson |
|---|---|
| The first `react` run crashed before "step 1" | `week3/` had no `.env`. Settings inherit from Week 2's `rag.config`, which reads `.env` from the *current directory*. I added a fail-fast "key not set" check, made only before a real call. |
| HITL: feedback produced the same "docs don't cover it" draft twice | The defect was in `retrieve` (raw question scored −4.06), but reject-with-feedback looped only to `draft`. **Feedback must reach the node that's wrong:** let the reviewer edit the query, or put Ex2's router in front of drafting. |
| The agent beat the workflow on tokens | The plan's prediction was folklore. A strong model rewrites its own queries, and the workflow's correction steps are the expensive part. **Measure per question type.** |
| The replay "re-ran the LLM" but returned the identical rewrite | My disk cache served it. Caches make experiments cheap *and* hide nondeterminism. Use `LLM_CACHE=false` when the variance is the point. |
| Ruff `ASYNC230` on the `save` node | A blocking file write in an `async def` node blocks the event loop. A plain `def` node runs in LangGraph's thread pool (verified in the source). |
| Old tutorials say `recursion_limit` defaults to 25 | It's 10,007 in 1.2.25 (measured). Always pass your own. |

---

## 6. If I had more time *(speculation: not measured)*

- **Run agent vs workflow over all 35 answerable golden questions:** tokens, latency, answer correctness. I expect the agent to win on paraphrases and lose on identifier lookups, where the router's first search is already high-zone.
- **A durable checkpointer** (`langgraph-checkpoint-sqlite` or `-postgres`), so HITL can pause across process restarts. That's the real production story.
- **Plan-and-Execute** on a genuinely multi-hop question (e.g. "compare lifespan vs startup events and say which the docs recommend").
- **Prompt caching** for the agent's system prompt + tools once the prefix is long enough to qualify.
- **An "edit" decision in HITL** (the human fixes the draft directly). It's often faster than a feedback round-trip.

---

## Sources

- Anthropic, "Building effective agents" (2024); "How we built our multi-agent research system" (2025)
- Yao et al., "ReAct" (2022); Wang et al., "Plan-and-Solve" (2023); Shinn et al., "Reflexion" (2023)
- LangGraph docs (docs.langchain.com/oss/python/langgraph): Graph API, Send, Persistence, Time travel, Interrupts, Streaming
- Anthropic SDK for Python: tool use, `strict` tools, `tool_choice`
- My code: `week3/src/agents/` (react, router_graph, hitl, team, code_review, llm)
