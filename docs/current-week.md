# Current Week: Week 3 — AI Agents & State-Machine Orchestration (22h)

Goal: know when a task needs an agent (and when a workflow is enough), the three classic loops (ReAct, Plan-and-Execute, Reflection), and how LangGraph adds persistence, time travel, human approval and multi-agent control. Explanation-first week: code covers only the core of each idea. Full plan with diagrams: `docs/week3-plan.md`.

| Day     | Exercise                                     | Done when                                                                                               |
| ------- | -------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| Mon–Tue | 1. Agent patterns + ReAct from scratch       | Can explain ReAct / Plan-and-Execute / Reflection with diagrams; ~40-line ReAct loop uses Week 2 RAG search as its only tool |
| Wed–Thu | 2. LangGraph: Week 2 router as a graph       | Router runs as a `StateGraph` with a checkpointer; replay and fork from a past checkpoint demonstrated   |
| Fri     | 3. Human-in-the-loop                         | Terminal loop: graph pauses before a risky action; approve, or reject with feedback → revised draft     |
| Sat     | 4. Multi-agent: researcher + writer          | Hand-rolled supervisor produces a cited answer; hop budget + `recursion_limit` stop loops; tokens compared with single agent |
| Sun     | 5. Project 2 design: Code Review Agent       | Topology diagram, state schema, stub nodes wired end to end, real `parse_ast` node, one-page design note |

## Stack

- `langgraph` (1.2.x): `StateGraph`, conditional edges, reducers, `InMemorySaver` checkpointer, `interrupt()` / `Command(resume=...)`, `get_state_history` / `update_state`
- Raw `anthropic` SDK (`AsyncAnthropic`) inside nodes; no `langchain-anthropic`, no prebuilt agent/supervisor packages
- Week 2 retrieval reused as a tool: `uv add --editable ../week2` (imports `rag`)
- Haiku 5.5 for development; whole week well under $2
- Code lives in `week3/`

## Exercise specs

**1. Agent patterns + ReAct**

- Workflow (code picks the path) vs agent (LLM picks the path); default to the simplest workflow that works
- ReAct loop on native tool calling: `search_docs` tool (`strict: true`), `max_steps`, last step `tool_choice: none` (forced answer), append `resp.content` unchanged, tool results are untrusted data
- Compare cost/latency with Week 2's router on the same questions (e.g. g02)
- Skip: framework agents, text-parsed "Thought/Action" prompts

**2. LangGraph router**

- State as `TypedDict`; nodes return partial updates; `gate` as a conditional edge; `rewrite → search` cycle with a one-rewrite guard
- `compile(checkpointer=InMemorySaver())`, `thread_id` per run; `draw_mermaid()` for the diagram
- Time travel: `get_state_history` → replay (`invoke(None, cp.config)`) and fork (`update_state(..., as_node=...)`)
- Remember: replay re-executes nodes (LLM calls run again); forks add branches, never erase

**3. Human-in-the-loop**

- `interrupt(payload)` in a review node, resume with `Command(resume=...)` on the same `thread_id`
- Approve / reject-with-feedback (loops back to drafting); side effects only in a node *after* approval (the interrupt node re-runs from its start on resume)

**4. Multi-agent**

- Supervisor as a conditional edge; researcher = ReAct + `search_docs`, writer = one call over `notes` (shared state fields, not a shared message list)
- Loop prevention: `hops` budget in state, checkable exit, explicit `recursion_limit` (default is ~10k in 1.2.25)
- Measure tokens vs Monday's single agent; justify (or reject) the split

**5. Code Review Agent design**

- Nodes: ingest → parse_ast → fan-out (static_check / security_scan / logic_review) → aggregate → propose_fix → human_approval → apply_and_test (≤2 tries) → report
- Deterministic tools (ast, ruff, bandit/semgrep) before LLM judgment; findings cite exact lines
- Week 4 continues with sandboxed execution, MCP, GitHub
