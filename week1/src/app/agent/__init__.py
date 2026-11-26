"""Exercise 5: a hand-written function-calling loop (no framework)."""

from pathlib import Path

import anthropic

from app.config import Settings

from .db import seed
from .executor import ToolCallResult, ToolExecutor
from .loop import SYSTEM, Agent, AgentDone, AgentEvent, Answer, ToolCall, ToolResult
from .tools import TOOLS, Tool, ToolContext, ToolError

__all__ = [
    "SYSTEM",
    "TOOLS",
    "Agent",
    "AgentDone",
    "AgentEvent",
    "Answer",
    "Tool",
    "ToolCall",
    "ToolCallResult",
    "ToolContext",
    "ToolError",
    "ToolExecutor",
    "ToolResult",
    "build_agent",
    "make_context",
    "seed",
]


def build_agent(settings: Settings, client: anthropic.AsyncAnthropic) -> Agent:
    # make_client() sets max_retries=0 (Exercise 1's stream_chat retries itself). Here the
    # non-streaming call can safely use the SDK's retries for 429/5xx/timeouts.
    return Agent(
        client.with_options(max_retries=3).messages.create,
        model=settings.agent_model,
        max_steps=settings.agent_max_steps,
        effort=settings.effort,
        tool_timeout=settings.tool_timeout,
    )


def make_context(settings: Settings, customer_id: str) -> ToolContext:
    return ToolContext(customer_id=customer_id, db_path=Path(settings.orders_db), policy_dir=Path(settings.policy_dir))
