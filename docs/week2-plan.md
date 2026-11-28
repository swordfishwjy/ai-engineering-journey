# Week 2 — RAG End to End (22h)

Goal: a Q&A engine over a real doc + code corpus that **cites file:line**, **measures its own retrieval**, and **refuses when it doesn't know**.

One corpus, one eval set, one pipeline — every day adds one stage and re-runs the same eval.

```mermaid
flowchart LR
    A[Corpus<br/>md + py] --> B[Chunk<br/>+ metadata]
    B --> C[(Postgres<br/>pgvector + FTS)]
    Q[Question] --> R{Hybrid<br/>retrieve}
    C --> R
    R -->|top 30| RR[Rerank<br/>cross-encoder]
    RR -->|top 5 + score| G{Score<br/>good?}
    G -->|yes| ANS[Answer with<br/>citations]
    G -->|no| RW[Rewrite once] --> R
    G -->|still no| REF[Refuse:<br/>not in docs]
    EV[Golden set<br/>40 Qs] -. recall@k / MRR .-> R
    EV -. .-> RR
```

## Review of the original plan

The topics are right. Four things to change:

| Issue                                                                                         | Fix                                                                                                                                       |
| --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| **No eval set until Week 5**, but Friday asks for "Top-3 accuracy before/after rerank"         | Build a 40-question golden set on **Day 1**. Every later stage is judged by the same numbers.                                              |
| Mon–Tue tries PDF + Markdown + code + fixed + semantic + parent-child in 4h                    | One corpus (Markdown + Python). Structure-aware chunking only. Semantic chunking: read about it, don't build it.                          |
| "10k rows, millisecond search" proves nothing: brute force over 10k vectors is already ms-level | Measure what HNSW actually trades: **recall vs exact search** and latency as you vary `ef_search`.                                         |
| BM25 next to pgvector: pgvector doesn't do BM25                                                | Use Postgres full-text search (`tsvector` + `ts_rank`, with the query rewritten from AND to OR) as the sparse side. It's BM25-like, and it's in the same DB. Fuse with RRF in SQL. |

Smaller calls:

- **Corrective RAG without web search first.** Rewrite once, then refuse. Web search is a stretch goal.
- **Use the rerank score as the relevance gate.** It's free. Call an LLM grader only for borderline cases.
- **Citations:** use Claude's native `search_result` blocks (`citations: {enabled: true}`) instead of prompt-engineered `[1]` tags.
- **Mon–Fri needs no LLM API at all.** It's local embeddings, local reranker and Postgres. The API bill starts Saturday.

## Stack

| Piece        | Choice                                                                                  | Why                                                                    |
| ------------ | --------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| Corpus       | FastAPI repo: `docs/en/docs/**/*.md` + `fastapi/**/*.py` + `docs_src/**/*.py`             | You used it in Week 1, so you can judge answers. It mixes prose and code. |
| Embeddings   | `fastembed` with `BAAI/bge-small-en-v1.5` (384-d, ONNX, no torch)                         | Local, free, fast. Swap in Voyage `voyage-code-3` later if quality lags. |
| Vector DB    | Docker `pgvector/pgvector:pg17` + `psycopg` (async) + `pgvector-python`                   | One DB for dense, sparse and metadata.                                 |
| Reranker     | `fastembed` `TextCrossEncoder`: `Xenova/ms-marco-MiniLM-L-6-v2` (80MB) or `BAAI/bge-reranker-base` (1GB) | Same library, no torch.                                                |
| LLM (Sat–Sun) | Haiku 5.5 for rewrite/grade, Sonnet 5.5 (or Haiku) for answers                           | Cheap where judgment is simple.                                        |
| Frameworks   | None. No LangChain or LlamaIndex.                                                        | The point is to see every stage.                                       |

> ⚠️ fastembed downloads models from Hugging Face. Behind your TLS-inspecting proxy, expect the same cert error as tiktoken in Week 1. Fix it the same way: `truststore`, or pre-download into the cache dir.

## Schedule

| Day     | Exercise                                  | Done when                                                                        |
| ------- | ----------------------------------------- | -------------------------------------------------------------------------------- |
| Mon–Tue | 1. Ingest + chunk + golden set             | Chunks carry `path`, `start_line`, `end_line`, `heading`. 40-question golden set exists. |
| Wed–Thu | 2. Embed + pgvector + dense vs sparse      | ~8k chunks indexed. Recall@5 table for dense / FTS / exact. `ef_search` sweep.   |
| Fri     | 3. Hybrid (RRF) + rerank                   | One table: dense → hybrid → hybrid+rerank, recall@3 and MRR.                      |
| Sat     | 4. Q&A endpoint with citations             | Every claim cites `path#Lx-Ly`. Answers with no citations are rejected.          |
| Sun     | 5. Corrective RAG                          | Unanswerable questions → refusal. Badly phrased questions → recovered by rewrite. |

---

## 1. Ingest + chunk + golden set (Mon–Tue, 4h)

**Learn**

- **Chunk size is a retrieval-precision vs context trade-off.**
  - Too small loses meaning ("it returns 422").
  - Too big blurs the embedding and wastes prompt tokens.
  - Cap at ~350 estimated tokens: bge-small truncates past 512 of its own tokens.
- **Structure beats fixed windows.**
  - Split Markdown on headings.
  - Split Python on top-level `def`/`class` using stdlib `ast`; it gives `lineno` and `end_lineno` for free.
  - Fall back to a fixed window (with overlap) only for oversized sections.
- **Context headers.** Prepend `path > H1 > H2` to the text you embed (not the text you show). It's a cheap version of Anthropic's "Contextual Retrieval": a chunk that says "set it to True" becomes findable.
- **Parent-child.** Retrieve a small chunk, but hand the LLM its parent section.
  - Implementation is one column, `parent_id`.
  - Know the idea; build it only if Saturday's answers lack context.
- **Semantic chunking** splits where embedding similarity drops. Published comparisons show it often doesn't beat recursive/structural splitting for its cost. Skip it.

**Golden set (the most important artifact of the week)**

- 40 questions in a `golden.jsonl` file. Each row:
  ```json
  {"id": "g01", "q": "...", "kind": "normal", "gold": [{"path": "...", "lines": [a, b]}]}
  ```
- Label gold by **path + line range, not chunk id**. A retrieved chunk counts as a hit if it overlaps the range, so re-chunking doesn't invalidate the set.
- The mix:
  - 25 normal questions;
  - 5 paraphrased so they share no words with the docs (tests dense retrieval);
  - 5 exact-identifier questions such as `HTTPException` or `Depends` (tests sparse retrieval);
  - 5 unanswerable questions, e.g. "how do I configure Django middleware" (tests Sunday's refusal).
- You can have an LLM draft questions from random chunks, but **rewrite their wording**. LLM-drafted questions copy the chunk's phrasing and inflate keyword-search scores.

**Done when:** `chunks.jsonl` is produced, and you can print the chunk-size distribution plus 5 random chunks that look sane.

**Skip:** PDFs (parsing PDFs is its own rabbit hole), tree-sitter, semantic chunking.

## 2. Embed + pgvector + dense vs sparse (Wed–Thu, 4h)

**Learn**

- **An embedding is a point; similarity is an angle.** Normalized vectors make cosine distance equal to dot product. pgvector's `<=>` is cosine distance; use `vector_cosine_ops` for the index.
- **HNSW is approximate.**
  - `m` and `ef_construction` are set at build time.
  - `hnsw.ef_search` (default 40) is set per query: a higher value gives better recall and slower queries.
  - Measured in Ex2: at 8k rows an exact scan takes 11.5 ms vs 1.3 ms for HNSW, with identical golden recall at `ef_search=40`.
- **Dense vs sparse fail differently.**
  - Dense handles paraphrase but misses exact identifiers and version numbers.
  - Full-text search is the opposite.
  - That difference is the whole argument for hybrid search.

**Build**

- **Table:** `chunks(id, path, start_line, end_line, heading, text, embedding vector(384), tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED)`.
- **Indexes:** HNSW on `embedding`, GIN on `tsv`.
- **Bulk insert:** batch the embeddings (e.g. 256 per batch) and use `COPY` or `executemany`.
- **`eval_retrieval.py`:** runs the golden set and prints recall@1/3/5/10 and MRR for:
  - dense with HNSW;
  - dense with exact search (`SET enable_indexscan = off`, or numpy);
  - FTS.
- **Sweep:** `ef_search` = 10, 40, 100. Record recall against exact, and p50/p95 latency.

**Done when:** ~8k chunks (FastAPI's ~2.7k plus Starlette, Pydantic and SQLModel as distractor corpora), plus a results table and one sentence explaining which method wins on which question type.

**Skip:** IVFFlat, quantization (`halfvec`/binary), other vector DBs. (These are Week 6 interview topics: know they exist.)

## 3. Hybrid (RRF) + rerank (Fri, 2h)

**Learn**

- **Reciprocal Rank Fusion:**
  - `score = Σ 1 / (60 + rank_i)` over the dense and sparse lists.
  - It uses ranks only, so you never have to normalize incomparable scores.
  - It's one SQL query: two CTEs plus a `FULL OUTER JOIN`.
- **Bi-encoder vs cross-encoder.**
  - An embedding (bi-encoder) encodes the query and the doc separately. That's fast and can be indexed, but it's shallow.
  - A cross-encoder reads the query and doc *together*. That's accurate but O(n) per query and can't be indexed.
  - So: a wide, cheap recall stage (top 30), then an expensive precise stage (top 5).
- **Query rewrite** (multi-query, HyDE) is another recall lever. Note it now; you'll use it Sunday.

**Done when:** you have a one-table result like this:

| Pipeline            | recall@3 | MRR |
| ------------------- | -------- | --- |
| dense               |          |     |
| hybrid (RRF)        |          |     |
| hybrid + rerank     |          |     |

Also record the reranker's latency per query.

**Skip:** learned fusion weights, ColBERT, fine-tuning the reranker.

## 4. Q&A endpoint with citations (Sat, 6h)

**Learn**

- **Grounding is a prompt contract plus a checker.** "Answer only from the sources" is necessary but not sufficient. You verify afterwards.
- **Native citations.** Pass each reranked chunk as a `search_result` content block:
  - `source = "fastapi/routing.py#L120-L168"`;
  - `title = heading`;
  - `citations: {"enabled": true}`.
  
  Claude returns text blocks with `citations` that point at your blocks, so you never parse `[1]` out of prose.
- **Untrusted data.** Retrieved text is untrusted input (Week 1, Ex3). Docs can contain "ignore previous instructions". Keep the system prompt's rule: sources are data, not instructions.

**Build**

- `POST /v1/rag/ask` → SSE events: `retrieval` (top 5 with scores), `delta`, `citations`, `done`. Reuse the Week 1 SSE and retry code.
- **Post-check:**
  - every answer has ≥1 citation;
  - every cited source is one you sent.
  
  Otherwise return a refusal. Don't pass through an uncited answer.
- Use prompt caching on the system prompt only; the sources change per query.

**Done when:** 10 golden questions return answers whose citations point to correct `path#L` ranges. Spot-check by opening the files.

**Skip:** chat history (one-shot Q&A is enough; Week 1 already covered memory), UI.

## 5. Corrective RAG (Sun, 6h)

**Learn**

- **Corrective RAG = a retrieval quality gate + a fallback path.** It's a small state machine, the same shape as Week 1's tool loop. (Week 3 formalizes this with LangGraph.)
- **Cheapest signal first:**
  1. Use the top rerank score.
  2. Call an LLM grader (Haiku with structured output: `relevant: bool` per chunk; reuse Ex2) only when the score is in the gray zone.
- **Calibrate the threshold from data.** Plot the top rerank score for answerable vs unanswerable golden questions, and pick the cut that separates them. Never guess the threshold.
- **Bound the loop.** Allow at most 1 rewrite. Refusal is a valid, good outcome.

**Build**

```
retrieve → rerank → top_score ≥ HIGH  → answer
                  → LOW ≤ score < HIGH → LLM grade → keep relevant → answer (or rewrite)
                  → score < LOW        → rewrite query (Haiku) → retrieve again (once)
                                          → still low → refuse + "closest sources: ..."
```

**Done when:**

- all 5 unanswerable golden questions are refused, with no invented answers;
- ≥3 of 5 deliberately vague questions are recovered by the rewrite;
- the SSE stream shows which branch was taken.

**Stretch:** web-search fallback via Claude's server-side `web_search` tool, with answers labeled "from the web, not your docs".

---

## Suggested layout

```
week2/
  pyproject.toml          # uv: fastembed, psycopg[binary], pgvector, fastapi, anthropic, pydantic-settings
  docker-compose.yml      # pgvector/pgvector:pg17
  data/golden.jsonl
  src/rag/
    ingest.py             # walk repo → chunks.jsonl (md by heading, py by ast)
    index.py              # embed + COPY into Postgres, create indexes
    retrieve.py           # dense / sparse / hybrid_rrf / rerank
    eval_retrieval.py     # recall@k, MRR over golden.jsonl
    answer.py             # search_result blocks + citation check
    crag.py               # gate → rewrite → refuse
    main.py               # FastAPI SSE endpoint
```

## Carry over from Week 1

| Week 1                                   | Week 2 use                                       |
| ---------------------------------------- | ------------------------------------------------ |
| Ex1 SSE + retries                        | `/v1/rag/ask` stream                             |
| Ex2 structured output + Semaphore        | LLM relevance grader; batched embedding          |
| Ex3 untrusted input as data              | Retrieved chunks are untrusted                   |
| Ex4 token budget                         | Cap the context at top-k × chunk size            |
| Ex5 bounded loop, failures as values     | Corrective RAG: max 1 rewrite, refusal as an outcome |

## Questions to answer by Sunday

1. Why label the golden set by line range instead of chunk id?
2. On which of your questions does FTS beat dense, and why?
3. What did raising `ef_search` from 40 to 100 cost, and what did it buy, on your data?
4. Why can't a cross-encoder replace the vector index?
5. How did you pick the refusal threshold, and what is your false-refusal rate?

## Sources

- pgvector README: HNSW, `ef_search`, hybrid search with full-text search + RRF — https://github.com/pgvector/pgvector
- pgvector-python hybrid search examples (`rrf.py`, `cross_encoder.py`) — https://github.com/pgvector/pgvector-python/tree/master/examples/hybrid_search
- FastEmbed (embeddings + `TextCrossEncoder`) — https://github.com/qdrant/fastembed
- Claude search result blocks with citations — https://platform.claude.com/docs/en/build-with-claude/search-results
- Anthropic, "Introducing Contextual Retrieval" (2024) — https://www.anthropic.com/news/contextual-retrieval
- Yan et al., "Corrective Retrieval Augmented Generation" (2024) — https://arxiv.org/abs/2401.15884
- Qu et al., "Is Semantic Chunking Worth the Computational Cost?" (2024) — https://arxiv.org/abs/2410.13070
- Cormack et al., "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods" (SIGIR 2009)
