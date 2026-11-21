"""Test doubles: no network, deterministic, instrumented."""

import asyncio
from typing import Any

from app.llm import Done, TextDelta
from app.memory import CallUsage, SummaryError, SummaryResult, TokenCounter


class FakeLLM:
    """Stands in for stream_chat. Records every request and peak concurrency."""

    def __init__(self, counter: TokenCounter, *, delay: float = 0.0, refuse: bool = False) -> None:
        self.counter = counter
        self.delay = delay
        self.refuse = refuse
        self.requests: list[dict[str, Any]] = []
        self.in_flight = 0
        self.peak = 0

    async def __call__(self, *, messages: list[dict], system: str, max_tokens: int):
        self.requests.append({"messages": messages, "system": system})
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
            reply = "" if self.refuse else f"reply to {len(self.requests)}: " + "sure thing " * 25
            for word in reply.split(" "):
                yield TextDelta(word + " ")
            yield Done(
                stop_reason="refusal" if self.refuse else "end_turn",
                input_tokens=self.counter.messages(system, messages),
                output_tokens=self.counter.text(reply),
                attempts=1,
                model="claude-haiku-5-5",
            )
        finally:
            self.in_flight -= 1


class FakeSummarizer:
    def __init__(self, *, delay: float = 0.0, fail: bool = False) -> None:
        self.delay = delay
        self.fail = fail
        self.calls: list[tuple[str, str]] = []

    async def summarize(self, previous: str, transcript: str) -> SummaryResult:
        self.calls.append((previous, transcript))
        await asyncio.sleep(self.delay)
        if self.fail:
            raise SummaryError("summarizer down")
        n = transcript.count("User:")
        text = f"{previous} [+{n} turns]".strip()
        return SummaryResult(text=text, usage=CallUsage(model="claude-haiku-5-5", input=500, output=60))


def msg(i: int) -> str:
    return f"message {i}: " + "lorem ipsum dolor " * 20
