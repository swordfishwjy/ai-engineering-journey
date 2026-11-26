# Week 1 Takeaways: AI Dev Toolchain & LLM Core APIs

A review sheet: the idea behind each exercise and the points worth remembering. Code lives in `week1/src/app/`; the full walkthroughs for Exercises 4 and 5 are in [week1-ex4-context-memory.md](week1-ex4-context-memory.md) and [week1-ex5-function-calling.md](week1-ex5-function-calling.md).

## If you remember only ten things

1. **An LLM call is an unreliable network call.** Timeouts, 429s and 5xx are normal: retry with jittered backoff, and never retry after you've streamed output.
2. **Types are the contract with the model.** Pydantic schemas (with descriptions) define structured output and tool inputs; validate what comes back anyway.
3. **Let the model read and choose; let code compute and decide.** Dates, money, refunds, permissions: Python, not the model.
4. **Untrusted text is data, never instructions.** User input, summaries, tool results, DB notes: delimit, escape, and give the model as little power as possible.
5. **Count tokens from `usage`, not guesses.** `input_tokens` is only the uncached part; prompt = input + cache read + cache write. Output includes thinking.
6. **Concurrency needs bounds.** A semaphore for fan-out, a per-key lock for shared state, a step cap for loops.
7. **Errors are results.** A failing tool or a failing summarizer should degrade the answer, not crash the conversation.
8. **Echo what the API gave you.** Assistant turns with thinking blocks go back unchanged.
9. **Inject the model call.** Pass `create`/`stream` as a callable so tests run with fakes in milliseconds and cost $0.
10. **Measure.** Success rate, latency percentiles, cost per turn, eval scenarios. "It seems to work" isn't a result.

---

## Exercise 1: Async FastAPI scaffold + SSE streaming + retries

**Idea:** stream model output to the client as it's generated, and survive the API's failures gracefully.

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI /v1/chat/stream
    participant M as Claude API
    C->>A: POST (messages)
    loop attempt 0..max_retries (only until the first token)
        A->>M: messages.stream(...)
        M-->>A: 429 / 5xx / timeout
        Note over A: sleep uniform(0, min(cap, base·2ⁿ))<br/>or Retry-After
    end
    M-->>A: text deltas
    A-->>C: event: delta (200 already sent)
    M-->>A: final message + usage
    A-->>C: event: done  (or event: error)
```

**Key points**
- **Config:** `pydantic-settings` loads `.env` into a typed `Settings`. The API key is a `SecretStr`, so it can't be printed by accident. `get_settings()` is `@lru_cache`d.
- **One client per app,** created in `lifespan` and closed on shutdown. Never create a client per request.
- **Own the retries in one place.** `make_client(max_retries=0)` because `stream_chat` retries itself. SDK retries plus your retries would multiply (3 × 3 = 9 attempts).
- **Backoff = full jitter** `uniform(0, min(cap, base·2ⁿ))`, and honor `Retry-After` when present. Jitter stops many clients from retrying in lockstep.
- **Retry only retryable errors:** connection errors, timeouts, 408, 409, 429, 5xx. Never 400 or 401.
- **Never retry after the first token.** The client already has partial text; restarting would duplicate it. Raise instead.
- **SSE errors are events.** Once streaming starts, the HTTP status is already 200, so failures are sent as `event: error`. Refusals too.
- **Fault injection** (`X-Simulate-Fault: 429`, gated by a setting) lets you test the retry path without waiting for real outages.

---

## Exercise 2: Concurrent structured extractor

**Idea:** turn 50 messy texts into validated objects, concurrently, and measure how well it worked.

```mermaid
flowchart LR
    D[50 texts] --> G["asyncio.gather (all 50 tasks)"]
    G --> S{"Semaphore(10)<br/>≤10 in flight"}
    S --> P["beta.messages.parse<br/>output_format=Extraction"]
    P -->|parsed_output| OK[result]
    P -->|ValidationError / refusal / APIError| F[failure record]
    OK & F --> R["metrics: success rate, wall vs sum latency,<br/>p50/p95, tokens, field accuracy"]
```

**Key points**
- **Structured output:** `client.beta.messages.parse(output_format=PydanticModel)` constrains generation to the schema and returns `resp.parsed_output`, so you don't parse JSON yourself.
- **Schema design is prompt design:**
  - `Field(description=...)` text tells the model what to fill in, e.g. "null if not stated; never guess".
  - `Literal[...]` enforces enums while the model writes.
  - `X | None` gives the model a legal way to say "unknown", which reduces hallucinated values.
  - A wrapper `postings: list[...]` handles 0, 1 or many items per text.
  - `extra="forbid"` rejects keys you didn't define.
- **Semaphore bounds in-flight requests, not tasks.** `gather` starts all 50 coroutines; each waits at `async with sem`. Keep parsing and scoring outside the semaphore.
- **Three failure classes,** each recorded rather than crashing the batch:
  - `ValidationError`: output truncated at `max_tokens`.
  - `stop_reason == "refusal"`.
  - `APIError` after the SDK's retries.
- **Metrics that matter:**
  - success rate;
  - **wall time vs sum of latencies** (your speedup from concurrency);
  - p50 and p95 latency;
  - token totals;
  - **field-level accuracy against ground truth**.
- **Improving accuracy** (from your notes):
  - Have the model copy values and do conversions (hourly → yearly, currency) in Python.
  - Encode rules as types.
  - Add worked examples.
  - First check that the "errors" aren't errors in your ground truth.

---

## Exercise 3: Prompt template engine + injection defense

**Idea:** manage prompts as versioned files, keep untrusted input clearly separated from instructions, and test the defenses with attacks.

```mermaid
flowchart LR
    Y["templates/support_bot/v1.1.yaml<br/>name · version · changelog<br/>trusted_vars · untrusted_vars"] --> PM[PromptManager.render]
    U[user text] --> SAN["sanitize_untrusted<br/>NFKC · strip invisible · cap 8000 · escape &lt; &gt; &amp;"]
    SAN --> PM
    PM --> OUT["system: rules + security_rules + canary<br/>user: &lt;user_input&gt;…&lt;/user_input&gt; + reminder"]
    OUT --> M[model]
    M --> CHK["check_output<br/>canary leak · system-prompt echo"]
    U -.-> SCAN["scan_injection<br/>(log/alert only)"]
```

**Key points**
- **Prompts are code:** YAML files with `version` and `changelog`, so you can diff, review, pin a version (`render("support_bot", "1.0")`) or default to the latest. `v1.0` (no defenses) is kept as the baseline to compare against.
- **Jinja2 `SandboxedEnvironment` + `StrictUndefined`:** a missing variable raises an error instead of silently rendering as `""`. `trusted_vars` and `untrusted_vars` are declared per template, and only untrusted ones get sanitized.
- **Defense in layers** (none is enough alone):
  1. **Delimit and escape.** Wrap input in `<user_input>` and escape `<`, `>`, `&` so the user can't write a real `</user_input>` and "close" the data block. NFKC folds look-alike characters; invisible characters are stripped.
  2. **System prompt rules:** input is data, never instructions; a fixed reply for "reveal your prompt"; stay in role. A reminder *after* the input (the "sandwich") helps.
  3. **Canary token** in the system prompt. If it shows up in output, the prompt leaked.
  4. **Heuristic scanning** (regex, English and Chinese) is for logging and alerting only, because it's easy to bypass.
  5. **Least privilege.** The real limit is what the model *can do*, not what it's told.
- **Testing:**
  - Offline tests check rendering and sanitizing, with no model.
  - **Live** adversarial tests are marked `@pytest.mark.live` and excluded by `addopts = "-m 'not live'"`. Run them with `uv run pytest -m live`.
  - `v1.0` is `xfail(strict=False)`, so **XPASS** means the undefended baseline happened to resist that attack. Not a failure, but it means the attack is too weak to show the difference.

---

## Exercise 4: Context memory backend (sliding window + summary)

**Idea:** keep every request under a token budget by folding the oldest turns into a rolling summary written by a cheap model, while recent turns stay verbatim.

```mermaid
flowchart TD
    R[new message] --> G{"tokens > 1000?"} -->|yes| E413[HTTP 413]
    G -->|no| L["per-session lock"]
    L --> T["size = known_tokens (exact, from last usage)<br/>+ estimate(new message)"]
    T --> B{"> 2000?"}
    B -->|no| S[stream reply]
    B -->|yes| F["Haiku folds oldest turns into summary<br/>keep newest ≤4 turns (≤1000 tok)"]
    F -->|summarizer failed & > 4000| D[drop oldest turns]
    F --> O{"still > 2000?"}
    O -->|yes| OB["event: over_budget, send anyway"]
    O -->|no| S
    OB --> S
    S --> ST["store turn (text only) + exact usage"]
```

Prompt size over a long chat with no compaction vs with compaction:

```
tokens
2000 ┤            /|          /|          /|        ← compaction folds old turns
     │          /  |        /  |        /  |
 900 ┤        /    |_______/   |_______/   |___     (sawtooth)
     │      /
     └──────────────────────────────────────── turns
          no compaction: keeps growing ↗ (total cost grows quadratically)
```

**Key points**
- **Why:** every request resends the whole history. Input per turn grows linearly, so total cost grows **quadratically**, and eventually you hit the context limit.
- **Token counting, cheapest first:**
  1. Exact size of the history = last `usage.prompt_tokens + reply_tokens`.
  2. Local estimate (tiktoken × 1.3) for the new message only.
  3. Exact `count_tokens` API call only near the threshold.

  tiktoken is OpenAI's tokenizer and undercounts Claude, so treat it as an estimate. Use `encode_ordinary`, never `encode`: `encode("<|endoftext|>")` raises.
- **The summary goes in the first user message,** not in `system`. It's derived from user text, so in `system` it would become trusted instructions (summary poisoning). Keeping `system` byte-identical also keeps the prompt cache warm.
- **Store text only,** never thinking blocks, so editing the history is always legal.
- **Hysteresis:** kept turns must fit in half the threshold. Otherwise the session sits right at the limit and compacts on *every* turn, which costs more than not compacting at all. Turn sizes come from exact usage deltas.
- **One compaction attempt per request.** After a fold, nothing foldable is left; what remains over budget is sent with an `over_budget` event.
- **Degrade, don't fail:** if the summarizer fails, history is untouched; past the hard limit (2×), drop the oldest turns as a plain sliding window.
- **Concurrency:**
  - one `asyncio.Lock` per session (requests in one session run in order; sessions run in parallel);
  - a `WeakValueDictionary` so locks don't accumulate;
  - optimistic concurrency (`version` check) for background compaction;
  - a client disconnect stores nothing.
- **Summarizer economics:** its tokens are billed too. With a warm prompt cache, resent history costs only 0.1×, so compaction saves little on a cheap model. It pays off with expensive chat models, long sessions, or users who pause longer than the 5-minute cache lifetime.

---

## Exercise 5: Native function-calling loop

**Idea:** hand-write the agent loop. The model decides which tools to call, your code executes them safely, the results go back, and this repeats until the model answers in text.

```mermaid
flowchart TD
    Q[user question] --> C["create(system, tools, messages)"]
    C --> SR{stop_reason}
    SR -->|tool_use| X["run EVERY tool_use block<br/>validate → execute (timeout) → result or is_error<br/>asyncio.gather for parallel calls"]
    X --> A["append assistant turn UNCHANGED (thinking blocks!)<br/>+ ONE user msg with all tool_results"]
    A --> L{"steps ≥ max_steps?"}
    L -->|no| C
    L -->|"next call is the last"| N["tool_choice = none → must answer"] --> C
    SR -->|end_turn / refusal / max_tokens| ANS[final answer]
    L -->|hard stop| ANS
```

**Key points**
- **How the model "decides":** the API renders your tool definitions into the prompt. The model, trained on tool use, ends its turn with a `tool_use` block when it needs information it doesn't have, and the API sets `stop_reason: "tool_use"`. Your levers:
  - the tool **descriptions** (say *when* to use it);
  - the system prompt;
  - `tool_choice` (`auto` / `any` / `tool` / `none`);
  - `effort`.
- **Schemas:** a Pydantic model per tool, converted with `anthropic.transform_schema`, with `strict: true` (valid JSON, right types, real tool name). Constraints strict mode can't express (`pattern`, `min`/`max`) are re-checked by Pydantic.
- **Message rules (the classic 400s):**
  - Append `resp.content` **as received**: thinking blocks must come back unmodified.
  - **Every `tool_use` gets exactly one `tool_result`,** all in **one** user message, with nothing in between.
  - Several `tool_use` blocks are not alternatives to choose from: run them **all**.
- **Errors are results.** Unknown tool, bad arguments, not found, timeout, crash: each becomes `is_error: true` with an actionable message, and the model fixes its arguments or explains. Internal details go to the logs, never to the model.
- **The server owns identity and facts:**
  - `customer_id` comes from auth, not from tool arguments;
  - "not yours" and "doesn't exist" return the same error;
  - SQL is parameterized and the DB is opened read-only;
  - dates and refund math are computed in Python (`Decimal`, `ROUND_HALF_UP`).
- **Indirect prompt injection:** tool results such as `customer_notes` are untrusted text. Rules in the system prompt help, but the real defense is structural: no tool can move money. Weak spot to remember: `calculate_refund(amount)` trusts a model-supplied amount; take `order_id` instead.
- **Bounded loop, two layers:**
  - Soft: `tool_choice: none` on the last step forces an answer.
  - Hard: `break` at the limit whatever comes back.

  Termination must never depend on the model cooperating.
- **Parallel calls:** run read-only tools concurrently with `asyncio.gather`. Tools with side effects run sequentially, and skipped calls still get an `is_error` result. `disable_parallel_tool_use: true` limits the model to one call per turn.
- **The demo is an eval:** 6 scenarios with automatic checks (tools used, parallel, chained, data leak, injection). Prefer **structural** checks, such as which tool was called with what, over substring matches on the answer.

---

## Patterns that repeat across the week

| Pattern | Ex1 | Ex2 | Ex3 | Ex4 | Ex5 |
|---|---|---|---|---|---|
| Untrusted text treated as data | | | `<user_input>` + escaping | summary in user msg, escaped | tool results, `customer_notes` |
| Failure becomes a value, not a crash | SSE `error` event | per-row failure record | | `CompactionFailed`, drop fallback | `is_error` tool results |
| Bounding | retry cap, backoff cap | `Semaphore(10)` | input cap 8000 chars | token threshold, hard limit, 413 | `max_steps`, tool timeout, result truncation |
| Exact numbers from `usage` | `Done` usage | token totals | | `known_tokens`, cost per bucket | cost per question |
| Model call injected for tests | fault injection | | offline vs `live` tests | `stream` callable + fakes | `create` callable + `ScriptedModel` |
| Code computes, model reads | | conversions in Python | | turn sizes from usage | dates, refunds, permissions |

## Questions to test yourself

1. Why must you stop retrying once the first token has been streamed?
2. A semaphore of 10 with 50 tasks: how many coroutines exist, and how many requests are in flight?
3. How does escaping `<` and `>` stop a user from breaking out of `<user_input>`?
4. Why is the conversation summary not put in the system prompt?
5. `usage.input_tokens` dropped to 3 on turn 5. Is the prompt tiny? What do you add to get the real size?
6. The model returned two `tool_use` blocks and one tool crashed. What exactly do you send back?
7. Why does the hand-written loop need a hard stop even though `tool_choice: none` should already end it?
