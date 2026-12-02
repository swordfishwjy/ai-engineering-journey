# Week 2 takeaways: RAG end to end

> Interview-review sheet. Every number below comes from my own runs on FastAPI 0.165.0 + Starlette/Pydantic/SQLModel distractors: 8,118 chunks, a 40-question golden set (35 answerable).
> Detailed guides: `week2-ex1` … `week2-ex5` in this folder.

---

## 1. The pipeline in one picture

```
OFFLINE (once per corpus change)
  docs + code ─→ structure-aware chunks ─→ bi-encoder (bge-small, 384-d) ─→ Postgres: text + metadata + vector + tsvector
                 (path, start/end line)                                      HNSW index      GIN index

ONLINE (per question)
  question ─┬─ embed (same model + query prefix) ─→ HNSW top 50 ─┐
            └─ tsquery (OR) ─────────────────────→ GIN top 50 ───┴─ RRF ─→ top 30 ─→ cross-encoder ─→ top 5
                                                                                                    │
            gate on top rerank score: high → answer | gray → LLM grader | low → rewrite once → refuse
                                                                                                    │
            Claude + search_result blocks ─→ streamed answer with native citations ─→ post-check (≥1 valid citation)
```

**R** (retrieval) finds evidence. **G** (generation) writes the answer from that evidence. Every stage gets measured on its own.

---

## 2. Concepts, one by one

### Chunking (Ex1)

- **Split by structure, not by a fixed window:** Markdown by heading (H1–H3, skipping code fences); Python by top-level `def`/`class` via `ast` (`lineno`/`end_lineno`); a big class is split into its methods. A fixed window with a 3-line overlap is the fallback *only* when a section is too big.
- **Size cap 350 estimated tokens:** the bge context is 512 *real* tokens, and I had estimated at chars/3.5. At 400, six chunks went over 512 and were silently truncated. Always **verify the estimate with the model's real tokenizer** (the max measured was 510).
- **Keep line numbers exact:** cleaning may change *what* a line says, never *how many* lines there are. Use `split("\n")`, not `splitlines()`, which also splits on `\x0c` and friends. That's what makes `path#Lx-Ly` citations possible.
- **Embed `path > heading` + text, display the raw text:** metadata in the embedded text is a cheap, strong signal.
- **Lesson:** FastAPI's giant `Doc()` parameter docstrings looked like "fine retrieval material" and turned out to be the biggest source of noise. Only the eval revealed it.

### Golden set and evaluation (Ex1–2)

- **Label by line range, not chunk id:** a hit is any retrieved chunk *overlapping* a gold span. That way the labels survive re-chunking.
- **Mix of 25 normal, 5 paraphrase, 5 identifier, 5 unanswerable:** each kind stresses a different failure (vocabulary gap, exact tokens, refusal).
- **The honest labeling rule:** widen a label only if you'd accept that chunk as the citation *on its own*. Never because "the retriever found it", since that tunes the exam to the student.
- **`expand_includes`:** a doc span that embeds `{* docs_src/x.py *}` is equally answered by `x.py`. Credited uniformly in the eval: dense R@5 went from 0.57 to 0.63.
- **Noise floor:** with 35 questions, one question = 0.029. **Differences under ~0.06 are probably noise.**

### Metrics

| Metric | Meaning | Why it matters |
|---|---|---|
| **R@k** | fraction of questions with the answer anywhere in the top k | R@5 = "will the LLM even *see* the answer?" |
| **MRR** | mean of 1/rank of the first hit (0 if missed) | rewards putting it *first*; reranking often moves MRR more than R@k |
| **Index recall** | overlap of HNSW top-k with the exact top-k | measures the *ANN approximation*, not answer quality |
| **Candidate recall@30** | answer in the pool handed to the reranker | the **hard ceiling** for every downstream stage |

**Two different "recalls":** index recall = "did HNSW find the true nearest vectors?" Golden recall = "did retrieval find the chunk that answers?" Exact search had the same golden R@5 as HNSW, so the misses were the *embedder's* fault, not the index's.

### Dense vs sparse (Ex2)

| | Dense (bi-encoder embeddings) | Sparse (Postgres full-text search) |
|---|---|---|
| Representation | 384 floats, all non-zero, meaning-space | stemmed-word → weight, mostly zeros |
| Good at | paraphrases, conceptual questions | identifiers, exact tokens, error strings |
| Fails on | rare exact tokens; look-alikes (Starlette vs FastAPI) | vocabulary mismatch ("server boots" vs "lifespan") |
| Index | HNSW (`vector_cosine_ops`, `<=>`) | GIN on a generated `tsvector` column |
| My R@5 / MRR | **0.63 / 0.48** | **0.51 / 0.37** |
| p50 latency | 1.3 ms | 13.5 ms (OR matches many rows; *all* get ranked before `LIMIT`) |

- **Example of each winning:** g34 `response_model_exclude_unset` was found by FTS only. g16 "async def or plain def?" was found by dense only.
- **bge query prefix** ("Represent this sentence for searching…"): the model card says to use it, but on my set it made no difference (within noise). **The eval is the judge, not the model card.**
- **Postgres FTS ≠ BM25:** `plainto_tsquery` ANDs every word, so 30 of 35 questions matched *nothing* (R@5 0.06). Rewriting `&` → `|` (OR) plus `ts_rank` gave R@5 0.51. Heading weight `'B'` (0.4) beat `'A'` (1.0) and no weighting.

### pgvector and HNSW (Ex2)

- **HNSW is a layered proximity graph.** Search greedily from a top-layer entry point, descend, and keep a candidate list of size **`ef_search`** at layer 0. Build knobs: `m` (links per node, 16) and `ef_construction` (64).
- **It's approximate. The `ef_search` sweep** (index recall@10): 1 → .08, 10 → .83, 40 → .98, 100 → 1.0. Golden R@10 plateaus at 40 on my reference graph.
- **The build isn't deterministic.** Random layer assignment plus parallel insert order meant *my* rebuilt index had index recall **0.926** at `ef_search` 40 and lost 2 questions that exact search found at rank 1. Raising it to 100 (0.994) cost ~0.2 ms. **Measure index recall after every rebuild.**
- **Gotchas I hit:**
  - **HNSW returns at most `ef_search` rows:** `LIMIT 50` with `ef_search=20` returns 20, silently.
  - **The planner cliff:** at `ef_search` 200, the planner's cost estimate made a full scan cheaper, so the "1.000 index recall" was really a seq scan. Check with `EXPLAIN`.
  - **`SET LOCAL` needs a transaction:** with autocommit, wrap it in `conn.transaction()`, or it silently does nothing.
  - **Build the index *after* the bulk load:** one pass beats per-insert graph updates. It needs `maintenance_work_mem` and a Docker `shm_size` above the 64 MB default (that was a `DiskFull` error).
  - **The opclass must match the operator:** `vector_cosine_ops` only serves `ORDER BY embedding <=> q LIMIT k`.
  - **Filters run after the HNSW scan:** a `WHERE` can leave fewer than k rows. pgvector 0.8 has `hnsw.iterative_scan` for this.
- **Exact search as ground truth:** `SET LOCAL enable_indexscan = off` → seq scan + top-N heapsort. That was 11.5 ms at 8k rows, and it grows linearly. That growth is why ANN exists.

### Hybrid search with RRF (Ex3)

- **`score = Σ 1/(k + rank)`, k = 60,** over the dense and FTS lists. It uses **ranks only**, because cosine distance and `ts_rank` live on incomparable scales.
- **A chunk found by *both* lists beats a chunk ranked #1 by one:** 2/80 = 0.025 > 1/61 = 0.016. Agreement between two very different methods is strong evidence.
- **One SQL query:** two CTEs (each `ORDER BY … LIMIT pool` inside a subquery, so HNSW and GIN are still used), a `FULL OUTER JOIN`, and `coalesce(…, 0)`.
- **Knobs:** pool 50 per side was best. k = 60 is robust: small k lets one list dominate, while large k (200) behaved about the same as 60.

### Reranking with a cross-encoder (Ex3)

| | Bi-encoder (bge) | Cross-encoder (MiniLM-L-6) |
|---|---|---|
| Input | one text → vector | (question, chunk) **together** → one score |
| Interaction | one dot product of two summaries made separately | attention between every question word and every chunk word, in every layer |
| Precompute? | yes: chunk vectors indexed ahead of time | no: the score depends on the question |
| Cost | ~5 ms per query | ~17 ms per pair → **~520 ms for 30** (8,118 pairs would take ~140 s) |

- **Retrieve wide and cheap for recall, rerank narrow and expensive for precision.** The reranker can only *reorder* what it gets.
- **Model bake-off** (hybrid top 30 → rerank): **MiniLM-L-6 won** (R@1 .46, MRR .57). L-12 was 2× slower and no better. Both Jina models were *worse than no reranker*. bge-reranker-base had the best R@3/R@10 but worse R@1, at 3.5 s per query. **Leaderboards don't predict your corpus.**
- **The `path > heading` header mattered more than the model choice:** without it, R@1 dropped from 0.46 to 0.29. The path is how the model tells `fastapi/…` from `starlette:…`.
- **Latency trick:** length-sorted batches of 8 instead of one batch of 30, because each batch pads to its longest pair. That took 769 ms down to 532 ms.

### Grounded answers with citations (Ex4)

- **Claude `search_result` blocks** (`source = "path#Lx-Ly"`, `citations: {enabled: true}`): the **API** attaches citations, and they can only point at content you sent. That beats asking the model to write "[1]", which it can garble or invent.
- **Claude cites whole text blocks.** One block per *paragraph* (with known line ranges) narrows a citation from `cors.md#L35-L54` to `#L37-L37`. Median of 4 paragraphs per chunk.
- **The post-check is still required:** native citations are *valid when present*, but nothing forces Claude to cite. Reject on zero citations, an unknown source, `max_tokens`, or `refusal`.
- **Streaming vs validation trade-off:** deltas are sent *before* the post-check, so the client treats the text as provisional until `done.status == "answered"`. The alternative, buffering, loses streaming.
- **Retrieved text is untrusted.** It lives inside `search_result` blocks, the system prompt says "data, not instructions", and the endpoint has no tools, which limits the blast radius.
- **Plumbing that matters in production:**
  - a **connection pool** (`SET LOCAL` inside a transaction can't be shared across concurrent requests);
  - **`asyncio.to_thread`** for the sync, CPU-bound embedder and reranker;
  - **lifespan** model loading;
  - **SDK `max_retries`** (it retries only before the first byte);
  - **server-side `fallbacks`** for safety-classifier declines;
  - **`.env` git-ignored *before* the key goes in.**

### Corrective RAG (Ex5)

- **Gate on the top rerank score *before* paying for an answer.** Calibrated on my golden set:

| Zone | Score | Answerable | Unanswerable | Action |
|---|---|---|---|---|
| high | ≥ 5.0 | 14 | 0 | answer (no extra call) |
| gray | −3 to 5 | 18 | 3 | Haiku grader (structured output) |
| low | < −3 | 3 (all paraphrases) | 2 | rewrite the query **once** → search → gate again → else refuse with the closest sources |

- **`gate_high` sits above the highest unanswerable score** (g39 Alembic: 4.4), because above it there's no check at all. `gate_low` sits *inside* the answerable range, because below it the action is a rewrite, not a refusal.
- **Relevance ≠ answerability:** a reranker scores "on topic". g39 and g40 looked answerable to it. That's why there's an LLM grader for the gray zone, with the instruction "being on the same topic is not enough".
- **The grader judges the *original* question** against the same 5 chunks the answer would get. This prevents query drift (rewrite "Kafka" → "message processing" → a confident answer to a question nobody asked).
- **`refused`** (decided before generation, cheap) ≠ **`rejected`** (answered, then failed the post-check, so paid for and wasted). A high `rejected` rate means the gate is too lenient.
- **Structured outputs and citations can't be combined** (400), so the grader and rewriter get plain-text docs.

---

## 3. My results, one table

| Pipeline | R@1 | R@3 | R@5 | R@10 | MRR | Latency (p50) |
|---|---|---|---|---|---|---|
| FTS (OR + ts_rank) | .26 | .43 | .51 | .63 | .37 | 13 ms |
| Dense (HNSW, ef 100) | .37 | .54 | .63 | .74 | .48 | 2 ms |
| Hybrid (RRF) | .43 | .63 | .71 | .80 | .55 | 8 ms |
| Hybrid + rerank (MiniLM-L-6) | .46 | .66 | .77 | .80 | .57 | +520 ms |

**In one sentence each:**
- **Hybrid** was the big, cheap win (+3 questions at R@3; identifier R@3 hit 1.00).
- **Reranking** added a little at large cost.
- **Neither** fixes paraphrases or labels that are too narrow; that's query rewriting's job and the golden set's job.

---

## 4. Interview questions, with short answers

1. **Why RAG instead of fine-tuning?** Fresh, citable, per-user knowledge without retraining. Fine-tuning teaches *style and format*, not reliable facts, and it can't cite.
2. **How do you choose chunk size?** Fit the embedder's context (with the *real* tokenizer), split on document structure, and keep sections that answer one question whole. Then measure R@k across sizes rather than arguing.
3. **Dense vs sparse: when does each win?** Dense handles paraphrases and concepts; sparse handles exact tokens and identifiers. Use both (hybrid), because their misses barely overlap (union 24/35 vs 22 and 18 individually).
4. **Why RRF instead of a weighted score sum?** Scores aren't comparable across retrievers and drift per query. Ranks are always 1..n. No normalization, no tuning: k = 60 just works.
5. **What does HNSW trade off, and how do you tune it?** Recall vs latency via `ef_search` at query time; `m`/`ef_construction` vs build time and memory. Tune by sweeping index recall against an exact scan, on *your* index.
6. **Why rerank, and why not use the cross-encoder for everything?** It reads the question and chunk jointly, so it's more precise. But it costs O(candidates) per query with nothing to precompute: 30 pairs ≈ 0.5 s, all 8k ≈ 140 s.
7. **The reranker can't find something. Why?** It's not in the candidate pool. Candidate recall@30 is the ceiling. Fix it upstream: query rewrite, better chunking, hybrid, a bigger pool.
8. **How do you evaluate retrieval without labels everywhere?** A small golden set with line-range labels, overlap as the hit test, and per-kind breakdowns. Report R@k plus MRR, and know the noise floor (1 question ≈ 3 points at n = 35).
9. **How do you make answers trustworthy?** Native citations tied to source ids, a post-check (≥ 1 citation, only sent sources), and refusing when the evidence is weak. Show the citations to the user.
10. **How do you handle questions the corpus can't answer?** Gate on retrieval quality before generating: calibrated thresholds on the rerank score, an LLM grader for the ambiguous middle, one query rewrite, then an honest refusal with the closest sources.
11. **Prompt injection through retrieved documents?** Treat retrieved text as data: put it in structured blocks (`search_result`), add a system-prompt rule, give the endpoint no tools or side effects, and run output checks. Never rely on a regex to block.
12. **What would you change at 10M chunks?** HNSW memory (consider `halfvec`/quantization), filtered search (iterative scans or partitioning), real BM25 or learned sparse vectors (SPLADE), an embedding cache keyed by content hash, and async ingestion. Measure p95, not just p50.
13. **How do you know a change helped?** The same golden set, the same metrics, before and after. Treat differences under the noise floor as no change, and don't tune and report on the same split.

---

## 5. War stories (the things that bit me)

| What happened | Lesson |
|---|---|
| `plainto_tsquery` returned nothing for 30/35 questions | Default FTS is AND. Questions need OR plus ranking. |
| A test fixture `DROP TABLE chunks` deleted the *real* table | An unqualified name resolved through `search_path` to `public`. Isolate tests with a separate *database*, not a schema. |
| HNSW lost 2 rank-1 answers after a rebuild | Builds aren't deterministic. Measure index recall every time. |
| `ef_search` 200 "reached 1.000 recall" | It was a seq scan; the planner dropped the index. Benchmarks can measure the wrong thing. |
| An RRF ranking test failed | "requests" stems to "request", matching "Request Body" too, which produced a score tie. Check test data against the tokenizer. |
| Two of five rerankers made results worse | A model is a hypothesis; the eval decides. |
| A citation line range was off by one at the end | Count lines; don't trust a second source of truth (`end_line`). |
| Hugging Face download failed with `CERTIFICATE_VERIFY_FAILED` | A corporate TLS proxy: `truststore.inject_into_ssl()` before importing the library. |
| `week2/.env` wasn't git-ignored | Ignore it *before* creating it. Check with `git check-ignore -v .env`. |

---

## 6. If I had more time *(speculation: not measured)*

- **Learned sparse (SPLADE via fastembed `SparseTextEmbedding`) or real BM25** (ParadeDB) in place of `ts_rank`: likely a better sparse side and faster than ranking every OR match.
- **Late interaction (ColBERT):** near-cross-encoder quality with precomputed token vectors, so it could rerank hundreds of candidates instead of 30.
- **Exclude `Doc()` docstring windows** from the index, or down-weight them. That was the single biggest noise source.
- **Query rewriting for every low-confidence query** (multi-query + RRF), not just the gate's low zone.
- **Split the golden set into tune and test halves,** and grow it from every surprising failure seen by hand.

---

## Sources

- Malkov & Yashunin, "HNSW" (2016); pgvector README (HNSW, `ef_search`, iterative scans)
- Cormack et al., "Reciprocal Rank Fusion" (SIGIR 2009)
- Nogueira & Cho, "Passage Re-ranking with BERT" (2019); Reimers & Gurevych, "Sentence-BERT" (2019)
- Yan et al., "Corrective Retrieval Augmented Generation" (2024)
- Claude docs: Search results, Citations, Structured outputs
- My guides: `docs/week2-ex1-ingest-chunking.md` … `docs/week2-ex5-corrective-rag.md`
