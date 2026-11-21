from functools import partial

import anthropic

from app.config import Settings
from app.llm import stream_chat

from .models import CallUsage, Session, TokenUsage, Turn
from .service import (
    CHAT_SYSTEM,
    ChatEvent,
    ChatService,
    Compacted,
    CompactionFailed,
    MemoryConfig,
    MessageTooLarge,
    OverBudget,
    TurnDone,
)
from .store import InMemoryStore, SessionStore, SqliteStore
from .summarizer import ClaudeSummarizer, Summarizer, SummaryError, SummaryResult
from .tokens import TokenCounter

__all__ = [
    "CHAT_SYSTEM",
    "CallUsage",
    "ChatEvent",
    "ChatService",
    "ClaudeSummarizer",
    "Compacted",
    "CompactionFailed",
    "InMemoryStore",
    "MemoryConfig",
    "MessageTooLarge",
    "OverBudget",
    "Session",
    "SessionStore",
    "SqliteStore",
    "Summarizer",
    "SummaryError",
    "SummaryResult",
    "TokenCounter",
    "TokenUsage",
    "Turn",
    "TurnDone",
    "build_chat_service",
]


def build_chat_service(settings: Settings, client: anthropic.AsyncAnthropic) -> ChatService:
    """Wire the real dependencies. Tests build ChatService with fakes instead."""
    return ChatService(
        stream=partial(stream_chat, client, settings, cache=True),
        summarizer=ClaudeSummarizer(client, settings.summary_model, max_words=settings.memory_summary_words),
        store=SqliteStore(settings.session_db) if settings.session_db else InMemoryStore(),
        counter=TokenCounter(client, settings.default_model, margin=settings.token_margin),
        config=MemoryConfig(
            threshold=settings.memory_threshold,
            keep_turns=settings.memory_keep_turns,
            background=settings.memory_background,
        ),
    )
