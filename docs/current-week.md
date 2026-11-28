# Current Week: Week 2 — RAG End to End (22h)

Goal: a Q&A engine over a doc + code corpus that cites `path#Lx-Ly`, measures its own retrieval, and refuses when it doesn't know. Full plan with rationale: `docs/week2-plan.md`.

| Day     | Exercise                                  | Done when                                                                        |
| ------- | ----------------------------------------- | -------------------------------------------------------------------------------- |
| Mon–Tue | 1. Ingest + chunk + golden set            | Chunks carry `path`, `start_line`, `end_line`, `heading`; 40-question golden set |
| Wed–Thu | 2. Embed + pgvector + dense vs sparse     | ~8k chunks; recall@k table (dense / FTS / exact); `ef_search` sweep              |
| Fri     | 3. Hybrid (RRF) + rerank                  | Table: dense → hybrid → hybrid+rerank, recall@3 + MRR                            |
| Sat     | 4. Q&A endpoint with citations            | Every answer cites `path#L` ranges; uncited answers rejected                     |
| Sun     | 5. Corrective RAG                         | Unanswerable → refusal; vague question → recovered by one rewrite                |

## Stack

- Corpus: FastAPI repo (`docs/en/docs/**/*.md`, `fastapi/**/*.py`, `docs_src/**/*.py`); pinned to tag `0.165.0` (~2.7k chunks); Ex2 adds Starlette/Pydantic/SQLModel as distractors (~8.1k total)
- `fastembed`: `BAAI/bge-small-en-v1.5` embeddings + `TextCrossEncoder` reranker (local, no torch)
- Docker `pgvector/pgvector:pg17`, async `psycopg` + `pgvector-python`; Postgres FTS as the sparse side
- Haiku 5.5 for rewrite/grading, Sonnet 5.5 or Haiku for answers; no LLM API needed Mon–Fri
- No LangChain / LlamaIndex
- Code lives in `week2/`

## Exercise specs

**1. Ingest + chunk + golden set**

- Markdown split by heading, Python by top-level `def`/`class` via stdlib `ast` (`lineno`/`end_lineno`); fixed window + overlap only for oversized sections; max ~350 est. tokens (fits bge's 512)
- Embed `path > H1 > H2` header + text; display raw text
- `data/golden.jsonl`: `{"id", "q", "kind", "gold": [{"path", "lines": [a, b]}]}`, `kind` ∈ normal/paraphrase/identifier/unanswerable; gold by line range, not chunk id (hit = overlap)
- Mix: 25 normal, 5 paraphrased, 5 exact-identifier, 5 unanswerable
- Skip: PDFs, tree-sitter, semantic chunking

**2. Embed + pgvector**

- `chunks(id, path, start_line, end_line, heading, text, embedding vector(384), tsv tsvector GENERATED ... STORED)`; HNSW (`vector_cosine_ops`) + GIN
- Batched embedding, bulk insert
- `eval_retrieval.py`: recall@1/3/5/10 + MRR for dense-HNSW, dense-exact, FTS
- Sweep `hnsw.ef_search` 10/40/100: recall vs exact, p50/p95 latency
- Skip: IVFFlat, quantization, other vector DBs

**3. Hybrid + rerank**

- RRF in SQL: `Σ 1/(60 + rank)` over dense + FTS lists
- Top 30 → cross-encoder → top 5; record rerank latency
- Same golden-set eval, one comparison table

**4. Q&A with citations**

- `POST /v1/rag/ask` SSE: `retrieval`, `delta`, `citations`, `done` (reuse Week 1 SSE + retries)
- Chunks sent as Claude `search_result` blocks (`source="path#Lx-Ly"`, `citations: {enabled: true}`)
- Post-check: ≥1 citation, every cited source was sent; else refuse
- Retrieved text is untrusted data (Ex3 rules)

**5. Corrective RAG**

- Gate on top rerank score: high → answer; gray zone → Haiku structured grader; low → rewrite once → still low → refuse + closest sources
- Calibrate thresholds from answerable vs unanswerable golden scores
- SSE shows branch taken
- Stretch: Claude `web_search` server tool fallback, labeled as web-sourced
