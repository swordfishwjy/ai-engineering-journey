"""Live demo (REAL API): the same scripted chat with and without compaction.

    uv run python -m app.memory.demo --turns 16 [--model claude-haiku-5-5]

Prints per-turn prompt size for both runs, total cost, and whether facts from turn 1
survived compaction. Roughly $0.01-0.05 with the default Haiku 5.5 chat model.
"""

import argparse
import asyncio

from app.config import get_settings
from app.llm import make_client

from . import ChatService, TurnDone, build_chat_service

FACT = "Hi! I'm Lin. My order id is A-8841 and I'm allergic to peanuts. Please remember both."
TOPICS = [
    "Explain how HTTP caching headers work.",
    "What is the difference between a process and a thread?",
    "How does a B-tree index speed up a SQL query?",
    "Explain eventual consistency with an example.",
    "What does Python's GIL do, and why does asyncio still help?",
    "How does TLS establish a shared key?",
    "What is backpressure in a streaming system?",
    "Compare REST and gRPC for internal services.",
    "Explain the CAP theorem in plain words.",
    "How do CRDTs avoid merge conflicts?",
    "What problem does a Bloom filter solve?",
    "How does consistent hashing work?",
    "What is a write-ahead log for?",
    "Explain idempotency keys for payment APIs.",
]
PROBE = "Quick check: what is my order id, and what am I allergic to?"


async def converse(service: ChatService, sid: str, turns: int) -> tuple[list[int], str]:
    script = [FACT, *TOPICS[: max(0, turns - 2)], PROBE]
    sizes, answer = [], ""
    for i, text in enumerate(script):
        reply = []
        async for ev in service.chat(sid, text):
            if isinstance(ev, TurnDone):
                sizes.append(ev.prompt_tokens)
            elif hasattr(ev, "text"):
                reply.append(ev.text)
            else:
                print(f"  turn {i + 1}: {type(ev).__name__} {ev}")
        answer = "".join(reply)
    await service.drain()
    return sizes, answer


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=16)
    ap.add_argument("--model", default="claude-haiku-5-5", help="chat model (overrides DEFAULT_MODEL)")
    args = ap.parse_args()

    # DEFAULT_MODEL may be Opus (~40x Haiku's price); pin the chat model for a cheap, repeatable demo.
    settings = get_settings().model_copy(update={"default_model": args.model})
    print(f"chat model: {settings.default_model}, summarizer: {settings.summary_model}")
    client = make_client(settings)
    try:
        baseline = build_chat_service(settings.model_copy(update={"memory_threshold": 10**9}), client)
        compacting = build_chat_service(settings, client)

        print("== without compaction ==")
        base_sizes, _ = await converse(baseline, "baseline", args.turns)
        print(f"== with compaction (threshold {settings.memory_threshold}) ==")
        comp_sizes, answer = await converse(compacting, "compacting", args.turns)

        print("\nturn | prompt tokens (no compaction) | prompt tokens (compaction)")
        for i, (a, b) in enumerate(zip(base_sizes, comp_sizes), 1):
            print(f"{i:>4} | {a:>29} | {b:>26}")
        for name, svc, sid in (("no compaction", baseline, "baseline"), ("compaction", compacting, "compacting")):
            st = await svc.state(sid)
            print(f"{name:>14}: total input {sum(base_sizes if svc is baseline else comp_sizes)}, "
                  f"cost ${st['total_cost_usd']:.4f}, compactions {st['compactions']}")
        print(f"\nsummary: {(await compacting.state('compacting'))['summary']}")
        print(f"probe answer: {answer}")
        print(f"recall: order id {'OK' if 'A-8841' in answer else 'MISSING'}, "
              f"allergy {'OK' if 'peanut' in answer.lower() else 'MISSING'}")
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
