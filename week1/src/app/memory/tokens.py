"""Token counting for Claude.

tiktoken is OpenAI's tokenizer: it undercounts Claude by ~15-30% (more on Chinese/code).
So: local estimate x margin for the cheap pre-check, exact numbers from the API when it matters.
"""

import logging
import math
from typing import Any

import anthropic
import tiktoken

log = logging.getLogger(__name__)

MESSAGE_OVERHEAD = 4  # rough per-message framing (role, separators)
CHARS_PER_TOKEN = 3.5  # fallback estimate when tiktoken's encoding file can't be loaded


def _load_encoding() -> tiktoken.Encoding | None:
    """tiktoken downloads o200k_base on first use (cached after). A failed download (offline,
    TLS-inspecting proxy) must not stop the app from starting: fall back to a chars-based estimate."""
    try:
        return tiktoken.get_encoding("o200k_base")
    except Exception as err:  # requests SSLError/ConnectionError, or ValueError on a hash mismatch
        log.warning("tiktoken unavailable (%s); estimating tokens as len(text) / %s", type(err).__name__, CHARS_PER_TOKEN)
        return None


class TokenCounter:
    def __init__(
        self,
        client: anthropic.AsyncAnthropic | None = None,
        model: str | None = None,
        *,
        margin: float = 1.3,
    ) -> None:
        self.client = client  # None = estimate only (tests, offline)
        self.model = model
        self.margin = margin
        self._enc = _load_encoding()  # eager: a blocking download at startup, never inside a request

    def text(self, s: str) -> int:
        # encode_ordinary: special-token strings like "<|endoftext|>" are plain text.
        # encode() would raise ValueError on them -> any user could 500 the endpoint.
        n = len(self._enc.encode_ordinary(s)) if self._enc else len(s) / CHARS_PER_TOKEN
        return math.ceil(n * self.margin)

    def messages(self, system: str, messages: list[dict[str, Any]]) -> int:
        n = self.text(system)
        for m in messages:
            content = m["content"]
            texts = [content] if isinstance(content, str) else [b["text"] for b in content if b["type"] == "text"]
            n += MESSAGE_OVERHEAD + sum(self.text(t) for t in texts)
        return n

    async def exact(self, system: str, messages: list[dict[str, Any]]) -> int:
        """Exact count from the API (free, but a network call with its own rate limit)."""
        if self.client is None or self.model is None:
            return self.messages(system, messages)
        try:
            r = await self.client.messages.count_tokens(model=self.model, system=system, messages=messages)
            return r.input_tokens
        except anthropic.APIError as err:
            log.warning("count_tokens failed (%s); using local estimate", type(err).__name__)
            return self.messages(system, messages)
