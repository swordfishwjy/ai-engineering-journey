# Week 5 takeaways: evaluation, inference and robustness (concepts only)

> **What this is:** an interview-review sheet for Week 5, written to *understand*, not to build. No code was written this week.
> **Why concepts only:** the coding-heavy part (self-hosting with vLLM) needs an NVIDIA GPU; vLLM targets CUDA, not a Mac. The eval part I had already built twice: Week 2's golden set and Week 4's reverse-the-fix harness. This sheet maps each concept to where I did it, or says plainly that I didn't.
> **Level:** entry-level AI engineer: what each idea is, why it exists, the trade-off, and what to say in an interview.
> **Numbers:** generic arithmetic (memory math) or from my own earlier weeks. Anything else is marked *(speculation)*.

---

## 1. The week in one picture

```
                         BEFORE SHIP (offline)                         AFTER SHIP (online)
  change (prompt/model/ ─→ eval suite: golden set + graders ─→ gate ─→ prod traffic ─→ traces + metrics + sampled judging
  retriever/threshold)        "did it get better or worse?"     │                         │
                                                                 │          failures ──────┘ become new golden cases
                                                                 ▼
  every request:   input guardrails → cache? → router (small/large model) → LLM call (timeout, retry, fallback) → output guardrails
                                                                                  │
                                                       self-hosted? quantization · KV cache · continuous batching
```

**One sentence:** evaluation tells you *whether* the system is good. Robustness (caching, routing, fallbacks, guardrails, observability) keeps it good, cheap and up under real traffic. Each robustness trick needs the eval to prove it didn't make answers worse.

---

## 2. Evaluation

### Why LLM apps need evals (not just unit tests)

- **The output isn't deterministic,** and "correct" is often a judgment call. A unit test checks one exact answer; an eval measures a **rate** over many cases.
- **Every change can regress something:** a prompt tweak, a model upgrade, a new chunk size, a threshold. Without an eval, "it seems better" is an anecdote from 3 questions you happened to try.
- **An eval is the unit-test suite of an LLM system:** a dataset + graders + a number you compare before and after a change.

### The two levels: component and end-to-end

| Level | Question | My version |
|---|---|---|
| **Component** | Is each stage doing its job? | Week 2: R@k, MRR, candidate recall@30 for retrieval |
| **End-to-end** | Is the final answer right, grounded, useful? | Week 4: is the hidden test T green after the agent's patch? |

- **Component metrics tell you *where* it broke.** End-to-end tells you *whether users notice*. You need both: Week 2's reranker can't fix what retrieval never found (candidate recall@30 is the ceiling).

### The golden set: the real asset

- **What:** 50–200 cases of input → expected output (or a label like "the answer lives in `lifespan.md` lines 10–40"). The tools around it are thin; the dataset is the work.
- **Mix case types on purpose,** because each stresses a different failure. My Week 2 set had 25 normal, 5 paraphrase, 5 identifier and 5 unanswerable questions.
- **Where cases come from:**
  1. **Real failures** first: every surprising bad answer becomes a case.
  2. **Synthetic** cases: an LLM writes questions from your documents, then a human reviews them. Cheap to get volume, but unreviewed synthetic cases test what the LLM finds easy.
  3. **Adversarial** cases: injection attempts, out-of-scope questions, edge inputs.
- **Split it:** a *tune* half you look at while iterating and a *test* half you report on. Tuning and reporting on the same cases overfits. That's why I didn't tune Week 4's severity prompt on the 4 cases.

### Graders, cheapest first

| Grader | Example | Cost | Use when |
|---|---|---|---|
| **Code check** | JSON parses; cites ≥ 1 valid source; test passes; regex | ~$0, exact | anything checkable. **Always start here.** |
| **Reference match** | gold chunk in top 5; exact or fuzzy match to the expected answer | ~$0 | there's one right answer |
| **LLM-as-a-judge** | "Is every claim supported by the context? yes/no + quote" | 1 call per case | open-ended text: faithfulness, relevance, tone |
| **Human** | you label 50 answers | your time | to calibrate the judge, and for final calls |

My Week 2 citation post-check and Week 4's hidden test are code graders. They're the most trustworthy kind.

### LLM-as-a-judge

- **What:** a model grades another model's output against a rubric.
- **Known biases** (Zheng et al., 2023):
  - **position bias:** in A-vs-B comparisons it prefers whichever comes first (or second);
  - **verbosity bias:** it prefers longer answers;
  - **self-preference:** it rates its own model family higher.
- **Make it reliable:**
  1. **One criterion per question, binary or a 1–3 scale.** "Is it faithful? yes/no" beats "rate quality 1–10".
  2. **Ask for evidence first:** quote the supporting sentence, then give the verdict.
  3. **In pairwise comparisons, swap the order and count only consistent verdicts.**
  4. **Calibrate against humans:** label 30–50 cases yourself and measure agreement. Below ~80% *(rule of thumb)*, fix the rubric before trusting the judge.
  5. **Use structured output** for the verdict (as I did for Week 2's gray-zone grader).
- **A judge is a model too:** it can be wrong, it costs money, and it can drift when its model is upgraded. Pin its version.

### RAG metrics, in Ragas vocabulary

| Metric | Question | Needs labels? | My closest equivalent |
|---|---|---|---|
| **Context recall** | did retrieval find what's needed to answer? | yes (reference) | Week 2 R@k with line-range labels |
| **Context precision** | are the retrieved chunks relevant, and ranked first? | partly | MRR, R@1 |
| **Faithfulness** | is every claim in the answer supported by the retrieved context? | no | citation post-check (weaker: it checks *that* the answer cites, not *what* it claims) |
| **Answer relevancy** | does the answer address the question? | no | not measured |

- **Hallucination rate = 1 − faithfulness:** split the answer into claims, ask per claim "supported by the context?", and report the unsupported fraction. Ragas and DeepEval do this with LLM calls under the hood.
- **Ragas vs DeepEval:** both supply these metrics. DeepEval feels like pytest (assertions in CI); Ragas is more of a metrics library. promptfoo is a config-driven alternative. Pick one; the dataset matters more than the tool.

### Statistics an entry-level engineer should still know

- **Small n is noisy.** For a pass rate near 50% on n = 50, the 95% margin is about **±14 points** (≈ 2 × √(0.25/50)). At n = 35, one question is ~3 points, my Week 2 "noise floor". "62% → 66%" on 50 cases is not a result.
- **LLMs are nondeterministic:** run each case k times for variance. Agents report **pass@k** (at least one of k tries succeeds) and **pass^k** (all k succeed: a reliability metric).
- **Caches hide variance:** my Weeks 3–4 disk cache made re-runs free *and* identical. Turn it off when variance is the question.

### Offline gates and online monitoring

- **Offline, in CI:** a small smoke set (10–20 cases, code graders) on every PR; the full set with judges nightly or before a release. Fail the build if the score drops more than the noise.
- **Online:** production has no labels. Watch proxies instead:
  - thumbs up/down and "regenerate" clicks;
  - refusal and post-check rejection rates (my Week 2 `refused` vs `rejected`);
  - an LLM judge run on a **sample** of traces;
  - latency and cost drift.
- **Close the loop:** bad production traces become new golden cases. That's how the golden set grows.

---

## 3. Inference and self-hosting (why my Mac sat this one out)

### When to self-host an open model

- **For:** data that can't leave your network, high steady volume (cheaper per token than an API), latency control, or a fine-tuned model.
- **Against:** GPU cost when idle, ops work (drivers, scaling, upgrades), and usually a quality gap versus frontier APIs.
- **Default for an app team:** an API, until one of the "for" reasons is real and measured.

### Memory math: whether it fits

- **Weights = parameters × bytes per parameter.**
  - 8B params × 2 bytes (fp16) = **16 GB**;
  - 8B × 0.5 bytes (4-bit) ≈ **4–5 GB** (plus a little overhead);
  - 70B at fp16 = 140 GB: multiple GPUs.
- **Plus the KV cache,** which grows with context length × concurrent requests (next section).

### Quantization

- **What:** store weights in fewer bits (16 → 8 or 4). Less memory, and faster decoding because decode is limited by memory bandwidth. The cost is a small quality loss.
- **Formats:**

  | Format | Runs on | Typical tool |
  |---|---|---|
  | **GGUF** | CPU / Apple Silicon / GPU | llama.cpp, Ollama |
  | **AWQ**, **GPTQ** | NVIDIA GPU | vLLM |
  | **FP8** | recent NVIDIA GPUs | vLLM, TensorRT-LLM |

- **Check the quality loss on *your* eval,** not on a leaderboard (same lesson as Week 2's reranker bake-off).

### KV cache, prefill vs decode

- **Prefill:** process the whole prompt at once. It's compute-bound and sets **TTFT** (time to first token).
- **Decode:** generate one token at a time. It's memory-bandwidth-bound and sets **inter-token latency** (tokens/s).
- **KV cache:** each layer's keys and values for past tokens are stored so they aren't recomputed every step.
  - **Size per token** = 2 (K and V) × layers × KV heads × head dim × bytes.
  - **Example:** a Llama-3-8B-shaped model (32 layers, 8 KV heads, head dim 128, fp16) needs 2 × 32 × 8 × 128 × 2 B = **128 KB per token**. That's **1 GB for one 8k-token context**, and 10 such requests at once need 10 GB.
- **Prompt caching on the Claude API is the same idea:** a reused prompt prefix skips its prefill. You get it without hosting anything.

### Batching: why vLLM is fast

- **Static batching** waits for the slowest request in the batch, so the GPU idles.
- **Continuous batching** adds and removes requests *at every decode step*, so the GPU stays full. That's the big throughput win.
- **PagedAttention** (vLLM; Kwon et al., 2023) stores the KV cache in fixed-size pages, like OS virtual memory. No big reserved blocks means less waste and more concurrent requests.
- **The trade-off:** a bigger batch raises throughput (tokens/s across all users) but raises each user's latency. Report both, at a stated concurrency, with p95.

### Ollama vs vLLM

| | Ollama | vLLM |
|---|---|---|
| For | one developer, a laptop | many concurrent users on a GPU server |
| Hardware | CPU / Apple Silicon / GPU | NVIDIA GPU (CUDA) first |
| API | OpenAI-compatible | OpenAI-compatible |
| Strength | one command, GGUF models | continuous batching, PagedAttention, throughput |

**Both speak the OpenAI-compatible API,** so the app code barely changes. Only the `base_url` and model name do. That's the portable skill.

---

## 4. Robustness: cache, route, fall back

### Caching

| Kind | Key | Hit when | Risk |
|---|---|---|---|
| **Exact** (my Weeks 3–4 disk cache) | hash of the full request | byte-identical request | none; low hit rate in production |
| **Semantic** | embedding of the question | cosine similarity > a threshold | **false hits:** "how do I cancel my order" ≈ "how do I *not* cancel my order" |
| **Provider prompt cache** | a prompt prefix | same prefix | none; saves prefill cost and latency, not the answer |

Rules for semantic caching:
- **Tune the threshold on the golden set:** measure false hits, not just hit rate.
- **Scope keys by user or tenant:** one user's answer must never be served to another.
- **Set a TTL,** and never cache personalized or time-sensitive answers.

### Model routing

- **What:** send easy requests to a small, cheap model and hard ones to a large model.
  - A **classifier router** decides upfront.
  - A **cascade** tries the small model first, checks the result, and escalates if it fails.
- **I already built routers:**
  - Week 2's gate (high / gray / low by rerank score);
  - Week 4's severity gate (only `blocking` goes to the fixer).
  - pr1270 showed the risk: **a router is only as good as the signal it routes on.**
- **"Cut cost 40% at the same accuracy" is an eval claim:** cost from the token meter, accuracy from the golden set, before and after. Without the second number, it's just "cheaper".

### Reliability patterns around every LLM call

- **Timeouts** on connect and on the whole request (streams too: a stalled stream needs its own timeout).
- **Retries with exponential backoff + jitter,** only on retryable errors: 429 rate limit, 5xx, 529 overloaded. Never retry a 400; it will fail the same way. Respect `retry-after`.
- **Circuit breaker:** after N failures, stop calling (*open*), fail fast for a cool-down, then let one request through (*half-open*) to test recovery. It protects you and the provider during an outage.
- **Fallbacks:** another model, another region or provider, or a **degraded answer** ("here are the most relevant sources" without generation, which is Week 2's honest refusal).
- **Budgets:** max tokens, max steps, max cost per request (Weeks 3–4's hop and try budgets are the agent version).
- **Validate structured output** with a schema, and retry once on failure. Strict tool schemas mostly remove the need.

---

## 5. Observability

- **A trace is the tree of spans for one request:** retrieve → rerank → LLM call → tool call → LLM call. Each span records latency, model, input and output tokens, cost, prompt version, and errors.
- **Tools:** Langfuse, Phoenix (Arize), LangSmith. **OpenTelemetry's GenAI semantic conventions** standardize span attributes, so you're not locked into one vendor.
- **My Week 4 UI was a single-run trace viewer:** node starts, ends, inputs and outputs live. A tracing platform does that across *all* runs, with search and aggregates.
- **Finding the slow node:** open a slow trace's waterfall (a timeline of its spans). The usual suspects:
  - **sequential awaits that could run in parallel** (`asyncio.gather`: two independent searches, N per-function reviews);
  - long outputs (cap `max_tokens`, ask for less);
  - one big prompt (prompt caching);
  - a slow reranker (smaller batches, a smaller model: Week 2 took 769 → 532 ms).
- **Dashboards:**
  - p50/p95 latency and TTFT;
  - cost per request;
  - error, refusal and fallback rates;
  - cache hit rate;
  - online judge scores.
- **Traces hold user data:** redact PII before export and set retention limits.

---

## 6. Guardrails

| Where | Check | Cheap → expensive |
|---|---|---|
| **Input** | size limits, PII redaction, prompt-injection signals, off-topic / policy | regex and allowlists → a PII detector (e.g. Microsoft Presidio) → a classifier model → an LLM judge |
| **Output** | schema valid; no PII or secrets leaked; grounded (cites only given sources); policy | code checks first (my citation post-check), then models |

- **Layer them cheapest-first,** and run slow checks in parallel with generation where possible. Each layer adds latency and false positives (blocking good requests is also a failure, and it needs its own eval cases).
- **Guardrails are filters, not security boundaries.** A clever injection will eventually get past a classifier. What limits the damage is **privilege**: least-privilege tools, a sandbox with no network, a human approval before side effects. That's Week 4's design, and it's the stronger answer in interviews.

---

## 7. What I already built that maps to this week

| Week 5 concept | Where I did it | Gap |
|---|---|---|
| Golden set + component metrics | Week 2: 40 questions, R@k / MRR / candidate recall, per-kind breakdown | 40, not 50 cases; no tune/test split recorded |
| End-to-end eval with hidden ground truth | Week 4: reverse-the-fix, oracle-checked, hidden T + full suite | n = 4 |
| LLM-as-a-judge | Week 2: gray-zone grader (structured output) | used as a *gate*, never calibrated against my own labels |
| Faithfulness proxy | Week 2: citation post-check (≥ 1 valid citation) | doesn't check claim by claim |
| Routing | Week 2 score gate; Week 4 severity gate | no cost-at-equal-accuracy measurement |
| Caching | Weeks 3–4 exact disk cache | no semantic cache |
| Budgets / loop limits | Week 3 hops + `recursion_limit`; Week 4 ≤ 3 proposals, ≤ 2 tries | no retry/backoff/circuit breaker of my own (the SDK retries by default) |
| Tracing | Week 4 live UI (per-run) + token meter per role | no cross-run tracing platform |
| Guardrails | Week 1 injection-resistant prompts; Week 4 sandbox + HITL + argument validation | no PII redaction |
| Self-hosting | none | concept only (this sheet) |

**How to say it in an interview:** "I didn't self-host, because the apps I built didn't need it and I had no GPU. But I built two evaluation harnesses, and the second used hidden regression tests so the agent couldn't see the answer. Here's what they caught." That's more credible than a vLLM throughput number with no eval behind it.

---

## 8. Interview questions, with short answers

1. **How do you evaluate an LLM application?**
   - A golden set of real and adversarial cases, split into tune and test halves.
   - Code graders where possible, an LLM judge calibrated against human labels where not.
   - Component metrics to locate failures, end-to-end metrics to decide.
   - The same suite before and after every change; differences inside the noise count as no change.
2. **How do you trust an LLM-as-a-judge?**
   - Narrow binary criteria; evidence before the verdict; order swapped in pairwise comparisons.
   - Measure agreement with ~50 human labels before relying on it; pin the judge's model version.
3. **What's faithfulness, and how is a hallucination rate computed?**
   - Faithfulness is whether every claim in the answer is supported by the retrieved context.
   - Split the answer into claims, check each against the context (judge or NLI model), and report the unsupported fraction.
   - It is different from correctness: an answer can be faithful to a wrong document.
4. **Your eval went from 62% to 66%. Ship it?**
   - On 50 cases that's inside the ±14-point noise. Look at *which* cases flipped, run more cases or repeats, and check the test half.
   - Ship only if no important category regressed.
5. **How do you build a golden set with no labels?**
   - Start with 30–50 cases you label yourself, from real or expected queries, including unanswerable ones.
   - Grow it from production failures; add reviewed synthetic cases for coverage.
6. **What is quantization and what does it cost?**
   - Fewer bits per weight: less memory, faster decoding, small quality loss.
   - GGUF for llama.cpp/Ollama on CPU or Mac; AWQ/GPTQ/FP8 for GPU serving.
   - Verify the loss on your eval.
7. **Explain the KV cache and continuous batching.**
   - The KV cache stores past tokens' keys and values so decoding doesn't recompute them; its memory grows with context × concurrency.
   - Continuous batching swaps requests in and out at every decode step, so the GPU stays full.
   - PagedAttention pages the KV cache to avoid waste.
8. **TTFT vs throughput?**
   - TTFT is set by prefill (prompt length, queueing). Tokens/s per user is set by decode.
   - Server throughput rises with batch size while per-user latency gets worse. Report both at a given concurrency, with p95.
9. **What are the risks of semantic caching?**
   - False hits on similar-looking but different questions, cross-user leaks, and stale answers.
   - Tune the threshold on an eval, scope keys by tenant, set a TTL, and skip personalized answers.
10. **How do you cut LLM cost without losing quality?**
    - Prompt caching, then shorter prompts and outputs.
    - Route easy traffic to a smaller model, batch offline work, exact or semantic caching.
    - Each change is proven on the eval: cost down, accuracy flat.
11. **The provider is down or rate-limiting you. What happens?**
    - Timeouts; retries with backoff + jitter on 429/5xx/529 only; a circuit breaker to fail fast.
    - Fall back to another model or provider, or degrade (show sources without an answer).
    - Alert on the fallback rate.
12. **A request is slow. How do you find out why?**
    - Open its trace and read the span waterfall.
    - Typical fixes: parallelize independent calls, stream to cut perceived latency, cap output, cache prefixes, use a smaller model for the slow step.
13. **Are guardrails enough against prompt injection?**
    - No. They're probabilistic filters.
    - Limit what a successful injection can *do*: least-privilege tools, no-network sandboxes, human approval before side effects, outputs treated as untrusted.

---

## 9. If I want one small hands-on later *(optional, cheap)*

- **Calibrate a judge (~$0.10, speculation):** take 20 Week 2 answers, label each "faithful: yes/no" by hand, run a Haiku judge with a quote-then-verdict rubric, and compute agreement. It teaches more about LLM-as-a-judge than any library tutorial.
- **Feel quantization on a Mac ($0, just disk space):** `ollama run` a small GGUF model at two quantization levels and compare tokens/s and a few answers. No vLLM needed.

---

## Sources

- Ragas docs (faithfulness, context precision and recall, answer relevancy); DeepEval docs
- Anthropic docs: "Define your success criteria", "Create strong empirical evaluations", prompt caching
- Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (2023): position, verbosity and self-enhancement biases
- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (2023): vLLM
- Frantar et al., "GPTQ" (2022); Lin et al., "AWQ" (2023); llama.cpp GGUF docs; Ollama and vLLM docs
- AWS Architecture Blog, "Exponential Backoff and Jitter"; Martin Fowler, "CircuitBreaker"
- OpenTelemetry semantic conventions for GenAI; Langfuse and Arize Phoenix docs
- Microsoft Presidio (PII detection and redaction)
- My earlier sheets: `docs/week2-takeaways.md` (golden set, gate, metrics), `docs/week4-takeaways.md` (reverse-the-fix eval, sandbox, HITL)
