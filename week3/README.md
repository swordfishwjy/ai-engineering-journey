# Week 3: agents and LangGraph

Concepts and diagrams: `../docs/week3-plan.md`. Each file's docstring has its commands and a diagram.

## Setup (once)

```bash
cd week3
cp ../week2/.env .env               # ANTHROPIC_API_KEY (+ DATABASE_URL if you changed it)
(cd ../week2 && docker compose up -d --wait)
```

Every Claude call goes through `agents/llm.py`. It does two things:

- **Counts tokens per role** and prints a table at the end of every run.
- **Caches identical requests** in `.cache/llm/`, so a re-run costs $0. Disable with `LLM_CACHE=false`.

## Run order and API cost (Haiku 5.5)

| Ex | Command | Claude calls |
|---|---|---|
| 1 | `uv run python -m agents.react g02 --compare` | ~2–4 (agent) + 1–3 (workflow) |
| 2 | `uv run python -m agents.router_graph --mermaid` | 0 |
| 2 | `uv run python -m agents.router_graph g02 --travel` | ~1–2 (rewrite; the replay is a cache hit) |
| 3 | `uv run python -m agents.hitl g02` | 1 per draft |
| 4 | `uv run python -m agents.team --demo-loop` (add `--max-hops 99` for the no-budget run) | 0 |
| 4 | `uv run python -m agents.team g02 --compare` | ~3 (team) + ~2 (single) |
| 5 | `uv run python -m agents.code_review --base HEAD~1 --fake-blocking` | 0 |

## Files

| File | Exercise | Read first |
|---|---|---|
| `react.py` | 1. ReAct + RAG tool | `react()`: the whole agent |
| `router_graph.py` | 2. Router as a graph, time travel | `build()` edges; `main()` replay and fork |
| `hitl.py` | 3. Human in the loop | `review()`: `interrupt` and `Command(goto=…)` |
| `team.py` | 4. Supervisor + researcher + writer | `supervisor()`, `bad_citations()` |
| `code_review.py` | 5. Project 2 skeleton | `ReviewState`, `fan_out()` (`Send`), `functions_in()` |
| `llm.py`, `search.py` | shared | token meter + cache; Week 2 search as one callable |
