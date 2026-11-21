"""Session state + token accounting for the chat memory backend."""

from dataclasses import dataclass, field
from typing import Any

# $ per million tokens: (input, output, cache_read, cache_write_5m).
# From the Claude pricing docs (Nov 2026); re-check before trusting the numbers.
# Haiku 5.5 is priced higher above 100K prompt tokens; ignored here (we stay ~2K).
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
}


@dataclass(frozen=True)
class CallUsage:
    """Usage of ONE model call, normalized from the SDK response."""

    model: str
    input: int  # uncached input tokens
    output: int  # includes thinking tokens
    cache_read: int = 0
    cache_write: int = 0
    thinking: int = 0

    @property
    def prompt_tokens(self) -> int:
        """Full prompt size. `input` alone shrinks to ~0 once caching kicks in."""
        return self.input + self.cache_read + self.cache_write

    @property
    def reply_tokens(self) -> int:
        """Tokens of the visible reply. Thinking is billed but never replayed (we store text only)."""
        return self.output - self.thinking

    def cost_usd(self) -> float | None:
        p = PRICES.get(self.model)
        if p is None:
            return None
        p_in, p_out, p_read, p_write = p
        return (self.input * p_in + self.output * p_out + self.cache_read * p_read + self.cache_write * p_write) / 1e6


@dataclass
class TokenUsage:
    """Running totals for one purpose ("chat" or "summarizer") of one session."""

    calls: int = 0
    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0
    thinking: int = 0
    cost_usd: float = 0.0
    unpriced_calls: int = 0  # model missing from PRICES

    def add(self, u: CallUsage) -> None:
        self.calls += 1
        self.input += u.input
        self.output += u.output
        self.cache_read += u.cache_read
        self.cache_write += u.cache_write
        self.thinking += u.thinking
        cost = u.cost_usd()
        if cost is None:
            self.unpriced_calls += 1
        else:
            self.cost_usd += cost


@dataclass
class Turn:
    """One user message + the assistant's reply. Text only: no thinking blocks."""

    user: str
    assistant: str
    tokens: int  # local estimate of both messages, computed once when stored


def _usage_buckets() -> dict[str, TokenUsage]:
    return {"chat": TokenUsage(), "summarizer": TokenUsage()}


@dataclass
class Session:
    id: str
    summary: str = ""  # rolling summary of every folded turn
    turns: list[Turn] = field(default_factory=list)  # verbatim recent turns, oldest first
    folded: int = 0  # turns merged into `summary` so far
    dropped: int = 0  # turns discarded WITHOUT a summary (fallback when summarizing fails)
    compactions: int = 0
    known_tokens: int | None = None  # exact prompt size after the last reply; None = unknown
    usage: dict[str, TokenUsage] = field(default_factory=_usage_buckets)

    @property
    def version(self) -> tuple[int, int]:
        """Changes whenever the history prefix is rewritten. Used for optimistic concurrency."""
        return (self.folded, self.dropped)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Session":
        return cls(
            **{
                **d,
                "turns": [Turn(**t) for t in d["turns"]],
                "usage": {k: TokenUsage(**v) for k, v in d["usage"].items()},
            }
        )

