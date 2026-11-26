"""Test doubles for the agent: a scripted model and a seeded DB. No network."""

from datetime import date
from pathlib import Path
from typing import Any

import anthropic

from app.agent import ToolContext, seed

TODAY = date(2026, 11, 21)
POLICY_DIR = Path(__file__).resolve().parents[1] / "data" / "policies"


def make_ctx(tmp_path: Path, customer_id: str = "c-42") -> ToolContext:
    db = tmp_path / "orders.db"
    if not db.exists():
        seed(db)
    return ToolContext(customer_id=customer_id, db_path=db, policy_dir=POLICY_DIR, today=TODAY)


def text(t: str) -> dict[str, Any]:
    return {"type": "text", "text": t}


def tool_use(id: str, name: str, input: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": id, "name": name, "input": input}


def thinking(t: str = "Let me look that up.") -> dict[str, Any]:
    return {"type": "thinking", "thinking": t, "signature": "sig-abc123"}


def message(*blocks: dict[str, Any], stop_reason: str | None = None) -> anthropic.types.Message:
    if stop_reason is None:
        stop_reason = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
    return anthropic.types.Message.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": list(blocks),
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 400, "output_tokens": 60},
        }
    )


class ScriptedModel:
    """Stands in for client.messages.create: returns the scripted responses in order and records
    every request (with a snapshot of `messages`, which the loop keeps appending to)."""

    def __init__(self, *responses: anthropic.types.Message) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    async def __call__(self, **params: Any) -> anthropic.types.Message:
        self.requests.append({**params, "messages": list(params["messages"])})
        if not self.responses:
            raise AssertionError("model called more times than scripted")
        return self.responses.pop(0)
