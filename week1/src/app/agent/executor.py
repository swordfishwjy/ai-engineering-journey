"""Run the model's tool calls safely: look up, validate, execute with a timeout, never raise.

Every tool_use block gets exactly one tool_result, success or not. A missing result is a 400
from the API; an exception escaping here would kill the whole conversation instead of letting
the model see the error and recover.
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

import pydantic

from .tools import Tool, ToolContext, ToolError

log = logging.getLogger(__name__)


@dataclass
class ToolCallResult:
    tool_use_id: str
    name: str
    input: dict[str, Any]
    ok: bool
    content: str  # JSON text sent back to the model
    latency_s: float

    def to_block(self) -> dict[str, Any]:
        """The tool_result content block. is_error tells the model the call failed."""
        return {"type": "tool_result", "tool_use_id": self.tool_use_id, "content": self.content, "is_error": not self.ok}


def _validation_message(err: pydantic.ValidationError) -> str:
    # Short and actionable, so the model can fix its arguments and retry.
    return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in err.errors())


class ToolExecutor:
    def __init__(
        self, tools: dict[str, Tool], ctx: ToolContext, *, timeout: float = 5.0, max_result_chars: int = 4000
    ) -> None:
        self.tools = tools
        self.ctx = ctx
        self.timeout = timeout
        self.max_result_chars = max_result_chars

    async def run_all(self, calls: list[Any]) -> list[ToolCallResult]:
        """Parallel tool calls: run them concurrently. gather() keeps the input order, and every
        result carries its tool_use_id anyway. All three tools are read-only, so this is safe;
        tools with side effects (e.g. issue_refund) would need ordering or confirmation."""
        return await asyncio.gather(*(self.run_one(c.id, c.name, c.input) for c in calls))

    async def run_one(self, tool_use_id: str, name: str, raw_input: Any) -> ToolCallResult:
        start = time.perf_counter()

        def done(ok: bool, payload: dict[str, Any]) -> ToolCallResult:
            text = json.dumps(payload, ensure_ascii=False, default=str)
            if len(text) > self.max_result_chars:  # a huge result would eat the context window
                text = text[: self.max_result_chars] + f"... [truncated {len(text) - self.max_result_chars} chars]"
            return ToolCallResult(tool_use_id, name, raw_input, ok, text, time.perf_counter() - start)

        tool = self.tools.get(name)
        if tool is None:  # can't happen with strict tools, but never trust it
            return done(False, {"error": f"Unknown tool {name!r}. Available: {sorted(self.tools)}"})
        try:
            args = tool.input_model.model_validate(raw_input)  # enforces pattern/min/max that strict mode can't
        except pydantic.ValidationError as err:
            return done(False, {"error": f"Invalid arguments: {_validation_message(err)}"})
        try:
            result = await asyncio.wait_for(tool.fn(args, self.ctx), timeout=self.timeout)
        except ToolError as err:  # expected business failure: show the model the message
            return done(False, {"error": str(err)})
        except TimeoutError:
            return done(False, {"error": f"{name} timed out after {self.timeout}s. Try again later."})
        except Exception:  # bug or infra failure: log the details, show the model nothing internal
            log.exception("tool %s failed", name)
            return done(False, {"error": f"{name} failed with an internal error."})
        return done(True, result)
