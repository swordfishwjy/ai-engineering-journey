"""Pure compaction logic: no I/O, no model calls -> unit-testable in microseconds."""

from typing import Any

from app.prompting import sanitize_untrusted

from .models import Session, Turn

SUMMARY_TAG = "conversation_summary"


def summary_block(s: Session) -> str:
    """The summary as a labeled DATA block. It is derived from user text, so it is escaped like any
    untrusted input and lives in a user message, never in the system prompt."""
    parts = []
    if s.summary:
        parts.append(sanitize_untrusted(s.summary))
    if s.dropped:
        parts.append(f"({s.dropped} older turns were dropped without a summary.)")
    body = "\n".join(parts)
    return f'<{SUMMARY_TAG} turns_covered="{s.folded + s.dropped}">\n{body}\n</{SUMMARY_TAG}>'


def build_messages(s: Session, new_user: str | None = None) -> list[dict[str, Any]]:
    """Session -> Messages API `messages`. Summary is prepended to the FIRST user message:
    the system prompt stays byte-identical (prompt cache) and roles still alternate."""
    msgs: list[dict[str, Any]] = []
    for t in s.turns:
        msgs.append({"role": "user", "content": t.user})
        msgs.append({"role": "assistant", "content": t.assistant})
    if new_user is not None:
        msgs.append({"role": "user", "content": new_user})
    if msgs and (s.summary or s.dropped):
        first = msgs[0]["content"]
        msgs[0] = {
            "role": "user",
            "content": [{"type": "text", "text": summary_block(s)}, {"type": "text", "text": first}],
        }
    return msgs


def plan_fold(turns: list[Turn], *, keep: int, kept_budget: int, min_keep: int = 1) -> int:
    """How many of the OLDEST turns to fold. Normally all but the last `keep`. If the kept turns
    alone exceed `kept_budget` (someone pasted a huge document), fold more, keeping >= `min_keep`."""
    n = max(0, len(turns) - keep)
    while len(turns) - n > min_keep and sum(t.tokens for t in turns[n:]) > kept_budget:
        n += 1
    return n


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[:limit]} [...{len(text) - limit} chars truncated]"


def chunk_transcript(turns: list[Turn], *, max_chars: int, clip_chars: int) -> list[str]:
    """Render turns as plain text in chunks of <= max_chars (sanitize_untrusted cuts at 8000 chars:
    a silent cut would drop the NEWEST folded turns). Each message is clipped first."""
    chunks: list[str] = []
    current = ""
    for t in turns:
        piece = f"User: {_clip(t.user, clip_chars)}\nAssistant: {_clip(t.assistant, clip_chars)}\n\n"
        if current and len(current) + len(piece) > max_chars:
            chunks.append(current.strip())
            current = ""
        current += piece
    if current:
        chunks.append(current.strip())
    return chunks


def apply_fold(s: Session, n: int, summary: str) -> None:
    s.summary = summary
    s.turns = s.turns[n:]
    s.folded += n
    s.compactions += 1
    s.known_tokens = None  # history changed: the last exact count is stale


def apply_drop(s: Session, n: int) -> None:
    """Last resort (summarizer down, history past the hard limit): plain sliding window."""
    s.turns = s.turns[n:]
    s.dropped += n
    s.known_tokens = None
