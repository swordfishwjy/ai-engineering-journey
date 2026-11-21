"""Summarizer: a small, cheap model folds old turns into the rolling summary."""

from dataclasses import dataclass
from typing import Protocol

import anthropic

from app.prompting import PromptManager

from .models import CallUsage


class SummaryError(Exception):
    pass


@dataclass(frozen=True)
class SummaryResult:
    text: str
    usage: CallUsage


class Summarizer(Protocol):
    async def summarize(self, previous: str, transcript: str) -> SummaryResult: ...


class ClaudeSummarizer:
    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        model: str,
        *,
        max_words: int = 150,
        prompts: PromptManager | None = None,
        version: str | None = None,  # None = latest template version
    ) -> None:
        # The shared client has max_retries=0 (stream_chat owns its retries). This is a plain,
        # non-streaming call, so let the SDK retry 429/5xx/timeouts for us.
        self.client = client.with_options(max_retries=2)
        self.model = model
        self.max_words = max_words
        self.prompts = prompts or PromptManager()
        self.version = version

    async def summarize(self, previous: str, transcript: str) -> SummaryResult:
        p = self.prompts.render(
            "memory_summarizer",
            self.version,
            max_words=self.max_words,
            previous_summary=previous or "(none yet)",
            transcript=transcript,
        )
        try:
            resp = await self.client.messages.create(
                model=self.model,
                max_tokens=1024,  # thinking counts against this too; summary itself is ~200 tokens
                output_config={"effort": "low"},
                **p.to_anthropic(),
            )
        except anthropic.APIError as err:
            raise SummaryError(f"{type(err).__name__}: {err}") from err

        if resp.stop_reason in ("refusal", "max_tokens"):  # refused, or summary cut off mid-sentence
            raise SummaryError(f"stop_reason={resp.stop_reason}")
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        if not text:
            raise SummaryError("empty summary")

        u = resp.usage
        details = u.output_tokens_details
        return SummaryResult(
            text=text,
            usage=CallUsage(
                model=resp.model,
                input=u.input_tokens,
                output=u.output_tokens,
                cache_read=u.cache_read_input_tokens or 0,
                cache_write=u.cache_creation_input_tokens or 0,
                thinking=(details.thinking_tokens or 0) if details else 0,
            ),
        )
