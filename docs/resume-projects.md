# Resume: project experience (Weeks 1–5)

Paste-ready. Every number is from my own runs (see `docs/week*-takeaways.md`). Version A uses two projects; Version B is for a one-page resume with room for one.

---

## Version A: two projects

**AI Code Review Agent** | Python, LangGraph, Claude API, MCP, Docker, FastAPI, PostgreSQL | Nov–Dec 2026
*Personal project* · github.com/swordfishwjy/ai-engineering-journey

- Built a LangGraph agent that reviews a git diff and proposes fixes. Deterministic checks run first (AST, ruff, bandit on changed lines only), then a parallel per-function Claude review. Fixes are exact-match `str_replace` edits, shown to a human for approval (`interrupt`/resume), then verified by running tests.
- Ran all LLM-written code in a hardened Docker sandbox: no network, read-only filesystem, all capabilities dropped, non-root, CPU/memory/PID limits, and a container-level kill on timeout. Test files were write-protected, and the fix loop was capped at 3 proposals and 2 test runs.
- Evaluated it on real bugs: reintroduced 4 merged fixes from an open-source library (more-itertools) and graded with the maintainers' hidden regression tests. **3/4 fixed with hidden tests passing**, using ~14k tokens for all 4 on Claude Haiku. Traced the miss to severity mis-calibration (the agent found the bug but rated it non-blocking).
- Exposed repo tools as an MCP server (tools, resource, prompt), used by both Claude Code and my own agent. Built a live FastAPI/SSE UI that streams node-level progress. Approvals pause on Postgres-backed checkpoints and survive server restarts. 42 automated tests run with a fake LLM ($0 per CI run).

**Retrieval-Augmented Q&A with Citations** | Python, PostgreSQL (pgvector), FastAPI, Claude API, LangGraph | Nov 2026
*Personal project*

- Built hybrid retrieval over 8.1k documentation chunks in a single Postgres: HNSW vector search plus full-text search, fused with RRF, then a cross-encoder reranker. **Recall@5 rose from 0.63 (vector only) to 0.77, and MRR from 0.48 to 0.57**, on a 40-question golden set I labeled.
- Added grounded answers with native citations and a post-check. A corrective gate, calibrated on rerank scores, answers, grades, rewrites the query once, or refuses, so unanswerable questions get an honest refusal instead of a hallucination.
- Chose the reranker by benchmarking 5 models on my own eval; two of them (both Jina models) scored *below* no reranker at all. Cut reranking latency from 769 to 532 ms with length-sorted batching.
- Rebuilt the pipeline as a LangGraph state machine with checkpointing, replay/fork, and a ReAct agent that uses retrieval as a tool. The foundation is an async FastAPI backend with SSE streaming, jittered retries, bounded concurrency, structured outputs, and prompt-injection defenses.

**Skills line:** LLM APIs (Anthropic: tool use, structured outputs, citations, prompt caching) · RAG (pgvector, hybrid search, reranking) · Agents (LangGraph, ReAct, human-in-the-loop, multi-agent) · MCP · LLM evaluation (golden sets, hidden-test grading, LLM-as-judge) · Docker sandboxing · FastAPI, asyncio, PostgreSQL

---

## Version B: one project (tight resume)

**Production-Style LLM Systems: RAG and Code Review Agent** | Python, LangGraph, Claude API, MCP, pgvector, Docker, FastAPI | Nov–Dec 2026

- Built a code-review agent: static checks (AST, ruff, bandit) → parallel per-function LLM review → fix proposals behind human approval → tests in a no-network, read-only Docker sandbox. **Fixed 3/4 real open-source bugs**, graded by the maintainers' hidden regression tests.
- Built hybrid RAG (pgvector HNSW + full-text, RRF, cross-encoder reranking) with native citations and a calibrated refusal gate. **Recall@5 0.63 → 0.77** on a 40-question golden set I labeled.
- Exposed tools via an MCP server used by Claude Code and my own agent. Built a live SSE UI with Postgres-backed checkpoints, so paused approvals survive restarts. 42 tests run on a fake LLM ($0 CI).

---

## Rules I followed (don't break them when editing)

- **Don't claim:** Ragas/DeepEval, vLLM or self-hosted models, semantic caching, Langfuse, "40% cost reduction", or users and traffic. I studied these (Week 5) but didn't build them.
- **Keep n visible in interviews:** 3/4 and 40 questions are small. Say so before they ask, then explain why hidden-test grading beats a demo.
- **"Production-style", not "production":** nothing here served real users.

## The 30-second spoken version

"I spent six weeks building LLM systems the way I'd build backend services: measured first. The RAG system's hybrid retrieval raised recall@5 from 0.63 to 0.77 on a golden set I labeled. The code-review agent runs static analysis before the LLM, asks a human before acting, and only runs model-written code in a locked-down container. I evaluated it on real bugs with the maintainers' hidden tests: it fixed 3 of 4, and the miss taught me that agents fail on calibration more than on detection."
