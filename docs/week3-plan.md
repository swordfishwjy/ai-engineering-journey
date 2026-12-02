# Week 3: AI agents and state-machine orchestration (22h)

> **Goal:** understand *when* a task needs an agent (and when it doesn't), the three classic agent loops, and how a graph runtime (LangGraph) gives a loop memory, pause/resume, rollback and human approval.
> **Style this week:** explanation first, small code. Every snippet below is the *core* of an idea, not a full app. The LangGraph snippets were run on `langgraph` 1.2.25 with plain-Python nodes (no LLM).

---

## 0. Where this week fits

You've already built the two building blocks this week is about, without naming them:

| You built | What it really was | This week |
|---|---|---|
| Week 1 Ex5: the tool-calling loop (`week1/src/app/agent/loop.py`) | a **ReAct agent** | Name the pattern, compare it with Plan-and-Execute and Reflection |
| Week 2 Ex5: the corrective-RAG router (`crag.py`) | a hand-written **state machine** | Rebuild it as a LangGraph graph and get persistence, time travel and pause/resume for free |

So the week isn't "learn agents from zero". It's **"learn the vocabulary and the runtime"** for things you already understand in code.

```
          Week 1                         Week 2                          Week 3                        Week 4
   ┌──────────────────┐         ┌──────────────────┐          ┌──────────────────────┐      ┌──────────────────────┐
   │ LLM API, tools,  │  ───→   │ RAG: retrieve,   │  ───→    │ agents = LLM + tools  │ ───→ │ MCP, sandboxes,      │
   │ the agent loop   │         │ cite, refuse     │          │ + state + control flow│      │ Code Review Agent    │
   └──────────────────┘         └──────────────────┘          └──────────────────────┘      └──────────────────────┘
                                       RAG becomes a TOOL the agent can call ──┘
```

### Schedule

| Day | Topic | Done when (light coding) |
|---|---|---|
| Mon–Tue (4h) | Workflows vs agents; ReAct, Plan-and-Execute, Reflection | You can explain all three loops with a diagram, and a ~40-line ReAct loop answers a question with your Week 2 RAG search as its only tool |
| Wed–Thu (4h) | LangGraph: state, nodes, edges, checkpoints, time travel | Your Week 2 router runs as a graph. You replay it from a past checkpoint and fork it with changed state. |
| Fri (2h) | Human-in-the-loop | A terminal loop: the graph pauses before a risky action; you approve, or reject with feedback and it revises |
| Sat (6h) | Multi-agent: supervisor vs swarm | A researcher + writer pair produces a cited answer; you can show what stops it looping forever |
| Sun (6h) | Project 2 design: Code Review Agent | A topology diagram, a state schema, and stub nodes wired into a graph that runs end to end |

**Cost:** use `claude-haiku-5-5` while developing. The whole week should stay well under $2.

---

## 1. Mon–Tue: workflows vs agents, and the three classic loops

### 1.1 The most important idea of the week: you usually don't need an agent

Anthropic's "Building effective agents" draws one line:

- **Workflow:** *your code* decides the path. The LLM fills in steps.
- **Agent:** *the LLM* decides the path, in a loop, using tools, until it thinks it's done.

```
  more predictable, cheaper, easier to test                         more flexible, more expensive, harder to test
  ◄──────────────────────────────────────────────────────────────────────────────────────────────────────────────►

  single call     prompt chain      routing        parallel         orchestrator–      evaluator–        autonomous
  + retrieval     A → B → C         ┌→ A          ┌→ A ┐            workers            optimizer         agent
                                    x → B         x → B ├→ merge     plan → [w1,w2,…]   gen ⇄ critique    loop: think →
                                    └→ C          └→ C ┘            → combine                            act → observe

  (Week 2 Ex4)    (Week 2's         (Week 2 Ex5    (hybrid search:  (Sat: supervisor)  (Mon: Reflection)  (Mon: ReAct,
                   pipeline)         router!)       dense ‖ FTS)                                           Week 1 Ex5)
```

**The rule:** pick the leftmost box that solves the problem. Move right only when you can name what the extra flexibility buys you. Every step right costs tokens, latency and predictability.

**Interview phrasing:** "An agent is a while-loop where the LLM chooses the next action. Use one when the steps can't be known in advance, for example debugging or open-ended research. When the steps *are* known, a workflow is cheaper, faster and testable."

### 1.2 ReAct: Reason + Act

The original paper (Yao et al., 2022) had the model write `Thought: … Action: … Observation: …` as plain text, and parsed it. Modern APIs make this native:

```
            ┌───────────────────────────────────────────────────────────────┐
            │                                                               │
 question ──┼─→  LLM call ──→ stop_reason == "tool_use"? ── yes ──→ run the tool(s) ──→ append tool_result
            │       ▲          │                                                         │
            │       │          no                                                        │
            │       │          ▼                                                         │
            │       │       final answer (text)                                          │
            │       └────────────────────────────────────────────────────────────────────┘
            │                       (until done, or max_steps)                            │
            └───────────────────────────────────────────────────────────────┘

  Paper term     →  Today's API
  "Thought"      →  thinking blocks / text before the tool call
  "Action"       →  a tool_use block  {name, input}
  "Observation"  →  a tool_result block you append and send back
```

**Why it works:** the model *grounds* each next step in real observations instead of imagining them. **Why it fails:**
- it can loop, calling the same search again and again;
- it can wander off-task;
- every step re-sends the whole history, so cost grows with step count.

That's why every real loop has a **step budget** and a **forced final answer** (Week 1: `forced_final`).

### 1.3 Plan-and-Execute (Plan-and-Solve)

```
  question ─→ PLANNER (1 LLM call) ─→ plan: [step 1, step 2, step 3]
                                          │
                                          ▼
                     ┌──── EXECUTOR: do the next step (may be a small ReAct loop) ────┐
                     │                                                                 │
                     └──→ RE-PLANNER: done? ── no → revise the remaining steps ───────┘
                                          │
                                         yes → final answer
```

- **Why:** a ReAct agent plans one step at a time and can lose the big picture. Writing the plan *first* keeps long tasks on track, and the plan is a readable artifact you can show, edit, or approve.
- **Costs:** a bad plan made early is followed faithfully. The re-planner is the fix.
- **Where you'll meet it:** coding agents ("first list the files to change"), research agents, and Sunday's Code Review Agent.

### 1.4 Reflection (evaluator–optimizer)

```
  task ─→ GENERATOR ─→ draft ─→ CRITIC ─→ "good enough?" ── yes ─→ done
              ▲                     │
              └──── feedback ───────┘  no (max N rounds)
```

- **Why:** models are often better at *judging* an output than at producing it right the first time. A separate critique pass (a different prompt, sometimes a different model) catches errors.
- **The key design choice is the stop condition.** Use something *checkable* (tests pass, all citations valid, rubric score ≥ 4), plus a hard round limit. "Until the critic is happy" can run forever.
- **You've half-built this already:** Week 2 Ex4's `verdict()` is a deterministic critic. Reflection adds a loop back to the generator with the critic's reason.

### 1.5 The three loops side by side

| | ReAct | Plan-and-Execute | Reflection |
|---|---|---|---|
| Who decides the next step | the LLM, every step | the planner, up front (then revised) | fixed: generate → critique → revise |
| Good for | exploring with tools, unknown steps | long multi-step tasks | quality-sensitive output (code, writing) |
| Typical failure | loops, drift | a rigid bad plan | endless polishing, a critic that agrees too easily |
| Guardrail | step budget + forced answer | re-plan step + step budget | checkable stop criterion + round limit |

### 1.6 Exercise: a ReAct loop in ~40 lines, with RAG as a tool

Set up `week3/` the Week 2 way (`uv init --package week3`), then `uv add anthropic pydantic-settings` and **`uv add --editable ../week2`**, so `rag` (your Week 2 search) is importable.

The core of the loop, all you need to understand ReAct:

```python
SEARCH_TOOL = {
    "name": "search_docs",
    "description": "Search the FastAPI documentation. Returns the 5 best passages with their source ids.",
    "input_schema": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "search terms, in FastAPI's vocabulary"}},
        "required": ["query"],
        "additionalProperties": False,
    },
    "strict": True,
}


async def react(client, question: str, run_tool, max_steps: int = 6) -> str:
    messages = [{"role": "user", "content": question}]
    for step in range(max_steps):
        last = step == max_steps - 1
        resp = await client.messages.create(
            model="claude-haiku-5-5",
            max_tokens=4096,
            system=SYSTEM,
            tools=[SEARCH_TOOL],
            tool_choice={"type": "none"} if last else {"type": "auto"},  # last step: must answer in text
            messages=messages,
        )
        messages.append({"role": "assistant", "content": resp.content})  # append as-is (thinking + tool_use)
        if resp.stop_reason != "tool_use":
            return "".join(b.text for b in resp.content if b.type == "text")
        results = [
            {"type": "tool_result", "tool_use_id": b.id, "content": await run_tool(b.name, b.input)}
            for b in resp.content
            if b.type == "tool_use"
        ]
        messages.append({"role": "user", "content": results})  # the "observation"
    raise RuntimeError("unreachable: the last step is forced to answer")
```

Things to notice (worth more than the code):

- **The whole "agent" is a `for` loop plus a message list.** There's no magic.
- **`tool_choice: none` on the last step** is the step budget made safe: the model *must* answer with what it has.
- **Append `resp.content` unchanged.** The API expects the assistant's blocks back exactly as sent, including thinking blocks. Rewriting history breaks things.
- **`run_tool` is yours:** call Week 2's hybrid search + rerank and return the passages as text. Tool results are **untrusted data** (Week 1 Ex3).

**Try:** g02 ("open a connection pool once when the server boots…"). Watch whether the agent *reformulates its own search* after a weak result. That's query rewriting, decided by the model instead of your Week 2 gate. Compare cost and latency with Week 2's router. *(Prediction, unmeasured: the agent costs 2–4× more tokens for similar quality on single-hop questions. Agents pay off on multi-hop ones.)*

---

## 2. Wed–Thu: LangGraph, a state machine with memory

### 2.1 Why a graph runtime at all?

Your Week 2 router was an `async` generator with a `while` loop. It worked. What it **couldn't** do:

| Need | Plain loop | Graph runtime with a checkpointer |
|---|---|---|
| Survive a crash or deploy mid-run | lost | resume from the last checkpoint |
| Pause for hours waiting for a human | can't (you'd hold a request open) | `interrupt()`, state saved, resume later |
| "What did the agent know at step 3?" | add logging and hope | `get_state_history()`: every step's full state |
| "Re-run from step 3 with a fix" | re-run everything | **time travel:** replay or fork from any checkpoint |
| See the control flow | read the code | `graph.get_graph().draw_mermaid()` |

**When NOT to use it:** a linear pipeline with no pausing, no long runs, no branching. Then plain functions are clearer. LangGraph earns its place through **persistence + control flow**, not through "it's for agents".

### 2.2 The five concepts

```
              State (a TypedDict): the single shared "memory" of the run
          ┌───────────────────────────────────────────────────────────────────┐
          │ question: "…server boots…"   query: "…"   top: -4.1   rewritten: F  │
          └───────────────────────────────────────────────────────────────────┘
               ▲  each node READS the whole state, RETURNS a partial update
               │
   START ──→ [search] ──conditional edge: gate(state)──┬──→ [answer] ──→ END
                ▲                                       ├──→ [refuse] ──→ END
                │                                       └──→ [rewrite]
                └────────────── normal edge ────────────────────┘

   after EVERY step, the checkpointer saves a snapshot of State  ──→  checkpoint 0, 1, 2, 3 …  (per thread_id)
```

1. **State:** a `TypedDict`. Nodes don't pass data to each other directly; they all read and write this one object. That's what makes snapshots possible.
2. **Nodes:** plain functions `state → partial update` (a dict of only the changed keys).
3. **Edges:** normal (`a → b`, always) or **conditional** (a function looks at the state and returns the next node's name). The conditional edge is where an "agent decides" or a "router routes".
4. **Reducers:** how an update merges into the state. Default: **overwrite**. `Annotated[list, operator.add]`: **append**. You need this for message lists, or each node would erase the history.
5. **Checkpointer + thread:** `compile(checkpointer=…)` saves the state after every step, keyed by `thread_id` (one conversation or run = one thread). `InMemorySaver` for learning; SQLite or Postgres savers in production.

**How a run executes (the "super-step" model).** LangGraph runs in rounds. Each round:
1. it runs the nodes that are due (in parallel, if several are);
2. it applies their updates to the state through the reducers;
3. it saves a checkpoint;
4. it follows the edges to decide the next round.

That's why two parallel nodes writing the same key need a reducer: two overwrites in one round conflict.

### 2.3 Exercise: your Week 2 router as a graph

This is the real wiring. The node bodies call your Week 2 functions; here they're stubs with the scores faked:

```python
class RagState(TypedDict, total=False):
    question: str
    query: str
    top: float
    rewritten: bool
    branch: str


def gate(s: RagState) -> Literal["answer", "rewrite", "refuse"]:  # the conditional edge = the router
    if s["top"] >= 5.0:
        return "answer"
    return "refuse" if s.get("rewritten") else "rewrite"  # one rewrite only


b = StateGraph(RagState)
for node in (search, rewrite, answer, refuse):  # each: state -> partial update
    b.add_node(node)
b.add_edge(START, "search")
b.add_conditional_edges("search", gate)
b.add_edge("rewrite", "search")  # the loop
b.add_edge("answer", END)
b.add_edge("refuse", END)
graph = b.compile(checkpointer=InMemorySaver())

graph.invoke({"question": "server boots"}, {"configurable": {"thread_id": "t1"}})  # -> branch "rewritten"
```

What came out of the test run:

```
server boots -> rewritten          (search -4.1 → rewrite → search 6.2 → answer)
celery beat  -> refused            (search -8.0 → rewrite → search -7.0 → refuse)
```

Your `crag.py` `while True:` loop with a `rewritten` flag became **a graph cycle (`rewrite → search`) plus a condition**. The logic is identical; what's new is that every step is now saved.

**To do:** swap the stubs for your real Week 2 calls (`search` = hybrid + rerank, `rewrite` = the Haiku rewriter), add a `grade` node for the gray zone, and print `graph.get_graph().draw_mermaid()`. Paste the output into any Mermaid viewer: that's your architecture diagram, generated from the code.

### 2.4 Time travel: replay and fork

The checkpointer keeps every snapshot, so you can go back:

```
 thread "t1":   cp0 ──→ cp1 ──→ cp2 ──→ cp3 ──→ cp4 ──→ cp5 (done)
              (start) (search) (rewrite) (search) (answer)
                          │
                          │  update_state(cp1.config, {...})   ← FORK: new branch from cp1 with edited state
                          ▼
                         cp1' ──→ … continues with the edited state; the original branch is untouched
```

```python
history = list(graph.get_state_history(config))  # newest first; each has .values, .next, .config
before_rewrite = next(h for h in history if h.next == ("rewrite",))

graph.invoke(None, before_rewrite.config)  # REPLAY: re-run from that point (LLM calls run again!)

fork = graph.update_state(before_rewrite.config, {"query": "...", "rewritten": True}, as_node="rewrite")
graph.invoke(None, fork)  # FORK: "what if the rewrite had produced X?"
```

In the test run, the history read `[(), ('answer',), ('search',), ('rewrite',), ('search',), ('__start__',)]`, the `next` node at each snapshot, newest first. Forking before `rewrite` with an injected *bad* rewrite (the query left unchanged) ended in `refused`. That's exactly the "what if?" experiment time travel is for.

**Why this matters in practice:**
- **Debugging:** reproduce a bad run from the exact step it went wrong, without re-running the expensive early steps.
- **Rollback:** a human says "that step was wrong": fork from before it with a correction.
- **Evaluating a change:** replay the same checkpoint with a new prompt or threshold and compare.

**Two gotchas:**
- **Replaying re-executes nodes:** LLM calls happen again and may give different answers. Checkpoints store *state*, not *determinism*.
- **`update_state` doesn't delete history.** It *adds* a branch. "Rollback" means "continue from an older point", never "erase".

---

## 3. Fri: human in the loop (HITL)

### 3.1 The idea

Some actions are **irreversible or high-impact**: sending an email, deleting data, merging code, paying. You want the agent to do the work *up to* that point, then **stop and ask**, possibly for hours, without holding a server request open.

```
 agent ──→ [draft action] ──→ [review] ── interrupt(payload) ──┐
                                 ▲                               │  state saved (checkpoint)
                                 │                               ▼
                                 │                        ┌───────────────┐
                                 │                        │ graph returns │  → your UI / terminal shows the payload
                                 │                        │  __interrupt__│
                                 │                        └───────────────┘
                                 │                               │   … minutes or days later …
                                 │                               ▼
                                 │        graph.invoke(Command(resume=decision), same thread_id)
                                 │                               │
                                 │            decision.approve ──┼── yes ──→ [do the action] ──→ END
                                 └─────── no: Command(goto="draft", update={"feedback": …})
```

### 3.2 How it works mechanically

```python
def review(s: State) -> Command[Literal["draft", "send"]]:
    decision = interrupt({"draft": s["draft"], "ask": "approve? or give feedback"})  # pauses HERE
    if decision["approve"]:
        return Command(goto="send")
    return Command(goto="draft", update={"feedback": decision["feedback"]})  # loop back and revise


graph.invoke(inputs, cfg)  # runs until interrupt → result has "__interrupt__"
graph.invoke(Command(resume={"approve": False, "feedback": "cite sources"}), cfg)  # revise, pauses again
graph.invoke(Command(resume={"approve": True}), cfg)  # proceeds to send
```

The test run (`draft` writes v1, the human rejects with "cite sources", the draft revises to v2, the human approves):

```
paused:       {'draft': 'draft v1', 'ask': 'approve? or give feedback'}
paused again: draft v2 (fixed: cite sources)
final:        sent draft v2 (fixed: cite sources)
calls: ['write', 'review-before-interrupt', 'review-before-interrupt', 'write', 'review-before-interrupt', 'review-before-interrupt']
```

**Look at `calls`: the review node ran *twice* for each review.** That's the single most important HITL fact:

> **On resume, the node with `interrupt()` re-runs from its first line.** `interrupt()` then returns the resume value instead of pausing.

So any code **before** `interrupt()` in that node runs twice. Keep it **idempotent**: no "send email" or "charge card" before the interrupt. Do side effects in a *separate node after* approval (`send` above).

### 3.3 Design choices

| Choice | Options |
|---|---|
| What to show the human | the exact action and arguments (who/what/where), plus the agent's reason. Never just "approve?" |
| What the human can answer | approve · reject · **edit** the arguments · reject **with feedback** (loops back) |
| Where to put the gate | right before the side effect, not at the start (the human needs the finished draft to judge) |
| Which actions need it | a policy: by tool (`delete_*`, `send_*`), by amount, by environment (prod vs dev) |

**Exercise:** a terminal loop: `while "__interrupt__" in result: show the payload → input() → resume`. Gate one risky action. Ideas:
- "append this question to `golden.jsonl`"
- "write the reviewed answer to a file"

Make sure reject-with-feedback actually changes the next draft.

---

## 4. Sat: multi-agent systems

### 4.1 Why split into several agents, and why not

**Reasons that hold up:**
1. **Context isolation:** each agent's context window holds only *its* job. A researcher can read 30 pages and pass on a 10-line summary, so the writer never sees the noise.
2. **Specialization:** different system prompts, tools and even models per role (a cheap model for search, a strong model for writing).
3. **Parallelism:** independent sub-questions researched at the same time.

**The costs** (from Anthropic's write-up of its multi-agent research system):
- multi-agent runs used **many times more tokens** than a single chat (they report ~15×);
- coordination failures: agents duplicate work, contradict each other, or **hand the task back and forth forever**.

**Rule:** start with one agent plus good tools. Split only when context size, specialization or parallelism is a *measured* problem.

### 4.2 Two topologies

```
        SUPERVISOR (hub and spoke)                                SWARM (peer-to-peer handoffs)

               ┌────────────┐                                ┌────────────┐   handoff   ┌────────────┐
       user ─→ │ supervisor │ ←─ results come back           │ researcher │ ──────────→ │   writer   │
               └─────┬──────┘                                └────────────┘ ←────────── └────────────┘
          decides who│works next                                    ▲          handoff         │
          ┌──────────┼──────────┐                                   └──── whoever is active ───┘
          ▼          ▼          ▼                                         talks to the user
    [researcher] [writer]  [fact-checker]

  + one place that controls the flow (easy to budget,       + fewer hops (no middleman), each agent knows
    log, and stop)                                            when to hand off
  − the supervisor is an extra LLM call per hop, and a     − control is spread out: harder to see why
    bottleneck                                                it's looping
```

**Context sharing** is the real design question, whatever the topology:

| Strategy | How | Trade-off |
|---|---|---|
| Shared message list | every agent sees the whole conversation | simple, but contexts bloat and agents get confused by others' tool calls |
| **Shared state fields** | the researcher writes `notes`, the writer reads only `notes` | explicit contracts; **recommended**: it's just your graph `State` |
| Artifacts | agents write files or DB rows and pass references | scales to large outputs; needs storage |

### 4.3 What stops an infinite loop

```
 researcher ⇄ writer ⇄ researcher ⇄ writer …   ← "need more info" / "here's more info", forever
```

Defense in depth, from cheapest:
1. **`recursion_limit`:** LangGraph's hard stop (`GraphRecursionError` after N steps). **Set it yourself:** `graph.invoke(inputs, {"recursion_limit": 20, ...})`. In `langgraph` 1.2.25 the default turned out to be **10,007 steps** (measured), not the 25 that older tutorials quote, so by default it protects nothing. The test run with `recursion_limit: 10` stopped with `Recursion limit of 10 reached…`. It's a safety net, not a design.
2. **A counter in state:** `handoffs: int`, so the router sends to `END` (or a forced "final answer" node) when it hits the budget.
3. **Checkable exit criteria:** "the writer finishes when every claim has a citation", not "when it feels done".
4. **No-progress detection:** if the researcher returns the same sources twice, stop researching.

### 4.4 Exercise: researcher + writer with a hand-rolled supervisor

Build the supervisor yourself, as a conditional edge, rather than using a prebuilt package. You'll see every decision, and it keeps the repo's "no heavy frameworks" rule:

```python
class TeamState(TypedDict, total=False):
    question: str
    notes: Annotated[list[str], operator.add]  # researcher appends; writer only reads
    draft: str
    hops: int


def supervisor(s: TeamState) -> Literal["researcher", "writer", "__end__"]:
    if s.get("hops", 0) >= 4:  # budget: never loop forever
        return "__end__"
    if not s.get("notes"):
        return "researcher"
    if not s.get("draft"):
        return "writer"
    return "__end__"
```

- **Researcher** = Monday's ReAct loop with `search_docs`. It returns 3–5 short notes, each with a `source` id.
- **Writer** = a single call that turns the notes into an answer citing those ids.
- **Stretch:** let the writer return "need more on X" → add a `requests` field → the supervisor sends the researcher back with that focus. Then watch the `hops` budget do its job.

**What to observe:** total tokens vs Monday's single agent on the same 3 questions. Is the split worth it here? *(Prediction: not for single-hop FastAPI questions. Splitting pays off when research is wide, like comparing 3 libraries, and the writer would drown in raw search output.)*

---

## 5. Sun: Project 2 design, a Code Review Agent

Today is **design + wiring**, not a finished product. Week 4 adds the sandbox, MCP and GitHub.

### 5.1 The topology

```
                         ┌──────────────────────────────────────────────────────────────┐
  git diff / PR ──→ [ingest] ──→ [parse_ast] ──→ fan-out (parallel, one per changed file/function)
                                                    │
                     ┌──────────────────────────────┼───────────────────────────────┐
                     ▼                              ▼                               ▼
              [static_check]                 [security_scan]                 [logic_review]
              ruff (deterministic)           bandit/semgrep (deterministic)  LLM, per changed function
                     └──────────────────────────────┼───────────────────────────────┘
                                                    ▼
                                         [aggregate]  dedupe + rank by severity
                                                    │
                                    any blocking findings? ── no ──→ [report] ──→ END
                                                    │ yes
                                                    ▼
                                         [propose_fix]  LLM writes a patch
                                                    │
                                         [human_approval]  ← interrupt(): show the diff
                                           │ reject + feedback ──→ back to propose_fix
                                           ▼ approve
                                         [apply_and_test]  (Week 4: in a sandbox)
                                           │ tests fail (≤ 2 tries) ──→ back to propose_fix
                                           ▼ pass
                                         [report] ──→ END
```

### 5.2 Design principles you're practising

| Principle | Where it shows up |
|---|---|
| **Deterministic before LLM** | AST, ruff and bandit run first: free, exact, reproducible. The LLM gets *their* findings as context and focuses on logic. |
| **Workflow, not a free agent** | The steps are known, so it's a graph with fixed edges. The only loops are fix ⇄ test and fix ⇄ human, both with budgets. |
| **Fan-out per unit** | Review each changed function separately: smaller contexts, parallel, and findings point at exact lines (Week 2's citation habit). LangGraph's `Send` API fans out a node over a list. |
| **Human gate before side effects** | Nothing touches the repo until a human approves the patch. |
| **Checkable stop criteria** | The fix loop ends on "tests pass" or "2 tries", never "the LLM is satisfied". |

### 5.3 Deliverables for Sunday

1. **The state schema:** write it down first. It's the contract between nodes. For example: `diff`, `files`, `functions` (from the AST), `findings: Annotated[list[Finding], operator.add]` (the parallel nodes append), `patch`, `approval`, `test_result`, `attempts`.
2. **Every node as a stub** returning fake data, wired into the graph. `graph.invoke(...)` runs START → END and `draw_mermaid()` matches the diagram above.
3. **One real node:** `parse_ast`, using stdlib `ast` (you did this in Week 2 Ex1). Extract the changed functions with `lineno`/`end_lineno`.
4. **A one-page design note:** for each node, whether it's deterministic or LLM, its inputs and outputs, and how it fails.

---

## 6. Key ideas to be able to say out loud

1. **Workflow vs agent:** code chooses the path vs the LLM chooses the path. Default to workflows.
2. **ReAct** = loop(LLM → tool_use → tool_result), always with a step budget and a forced final answer.
3. **Plan-and-Execute** plans first (readable, approvable), then executes and re-plans. **Reflection** = generate ⇄ critique with a *checkable* stop.
4. **LangGraph** = state + nodes + (conditional) edges + reducers, plus a **checkpointer that snapshots after every step**. Everything else (resume, time travel, HITL) follows from the snapshots.
5. **Time travel** = replay from a checkpoint (re-executes nodes) or fork with `update_state` (adds a branch, never erases).
6. **`interrupt()`** pauses and saves; `Command(resume=…)` continues; **the node re-runs from its start**, so side effects go *after* approval, in their own node.
7. **Multi-agent** buys context isolation, specialization and parallelism, at many times the tokens. Prevent loops with budgets in state, checkable exits, and `recursion_limit` as the last net.
8. **Deterministic tools before LLM judgment** (the Code Review Agent design).

## 7. Common pitfalls

| Pitfall | Why it bites |
|---|---|
| Building an agent where a fixed pipeline would do | More cost and latency, less testability, for no gain |
| No step budget | One confused loop burns your monthly budget. LangGraph's default `recursion_limit` is ~10,000 steps in 1.2.25, so set your own. |
| A list in state with no reducer | Each node overwrites the history instead of appending |
| Side effects before `interrupt()` | They run twice on resume |
| A different `thread_id` on resume | It starts a *new* run instead of resuming |
| Trusting tool and agent outputs as instructions | Prompt injection travels through tool results and between agents (Week 1 Ex3) |
| Splitting into many agents "because it's cleaner" | Tokens multiply; coordination bugs appear. Measure first. |

## 8. Resources (in reading order)

1. **Anthropic: "Building effective agents"** (blog + talk). The workflow-vs-agent map in §1.1 comes from here. Read it first, on Monday.
2. **ReAct:** Yao et al., 2022, "ReAct: Synergizing Reasoning and Acting in Language Models". Skim §1–3 and the trajectory figures.
3. **Plan-and-Solve:** Wang et al., 2023. **Reflexion:** Shinn et al., 2023. Abstracts plus the method diagram are enough.
4. **LangGraph docs** (docs.langchain.com/oss/python/langgraph): *Graph API* (state, reducers, edges), *Persistence* (checkpointers, threads), *Time travel*, *Interrupts*. These are the pages the snippets above were checked against.
5. **Anthropic: "How we built our multi-agent research system"** (2025): real numbers on the token cost and the failure modes of multi-agent setups.
6. **Your own code:** `week1/src/app/agent/loop.py` (ReAct, done by hand) and `week2/src/rag/crag.py` (a state machine, done by hand). Re-read them on Monday with this week's vocabulary.
