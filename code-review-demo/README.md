# Code Review Agent: demo site

A static Next.js page that explains the Week 4 Code Review Agent and replays 4 real runs of it on the graph.
**It never calls the Claude API.** Every model output shown is a real `claude-haiku-5-5` response, generated
during the Week 4 eval and replayed from `week4/.cache/llm`.

```
week4 eval (real API calls, once) ──► week4/.cache/llm/*.json        the real responses
reviewer.record_demo ($0)          ──► data/traces/pr*.json          real graph + cached LLM + real sandbox
next build (output: "export")      ──► out/                          slim() at build time → static HTML
browser                            ──► fold(events, cursor)          the replay is a pure function of a cursor
```

## Run locally

```bash
npm install
npm run dev          # http://localhost:3000
npm run build        # static export in out/
```

## Re-record the traces ($0)

```bash
cd ../week4
env -u ANTHROPIC_API_KEY uv run python -m reviewer.record_demo   # Docker must be running (sandbox + grader)
```

`ReplayLLM` serves `.messages.parse` only from the cache and raises on a miss, so it cannot make a live call.
`scrub()` rewrites local paths and refuses to write a trace that contains your home path or git email.

## Deploy on Vercel

Import the GitHub repo in Vercel and set **Root Directory = `code-review-demo`**. Vercel detects Next.js, and the
defaults work. Or, from this folder: `npx vercel` (preview), then `npx vercel --prod`.

## Files

| File | What |
|---|---|
| `lib/trace.ts` | trace types, `slim()` (build time), `fold()` (replay state at a cursor), pricing |
| `components/WorkflowGraph.tsx` | SVG of `week4/src/reviewer/graph.py`: same nodes, edges, conditions; lit edges = path actually taken |
| `components/ReplayPlayer.tsx` | case picker, pacing, pause at `human_approval`, per-step result cards |
| `app/page.tsx` | concept, replay, eval table, architecture, Weeks 1–4 |
| `data/traces/` | written by `week4/src/reviewer/record_demo.py` |
