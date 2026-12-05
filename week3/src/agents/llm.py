"""One Claude client for the whole week: counts tokens per label, and caches identical requests on disk.

Why a cache: time travel *replays* nodes and you'll re-run every script many times while learning.
A replayed LLM call with the same request is answered from disk ("cache hit"), so it costs $0.
Note: the real API would NOT return the same text twice; the cache hides that nondeterminism.
Turn it off with LLM_CACHE=false when you want to see it.
"""

import hashlib
import json
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
from anthropic.types import Message, Usage
from pydantic import BaseModel

from .config import Settings

LABEL: ContextVar[str] = ContextVar("label", default="-")  # who is calling: "researcher", "writer", ...


@contextmanager
def label(name: str):
    token = LABEL.set(name)
    try:
        yield
    finally:
        LABEL.reset(token)


@dataclass
class Tally:
    calls: int = 0
    cache_hits: int = 0
    input: int = 0
    output: int = 0


class Meter:
    def __init__(self) -> None:
        self.by_label: dict[str, Tally] = defaultdict(Tally)

    def add(self, usage: Usage, hit: bool) -> None:
        t = self.by_label[LABEL.get()]
        t.calls += 1
        t.cache_hits += hit
        t.input += usage.input_tokens  # counted even on a hit: comparisons stay stable across runs
        t.output += usage.output_tokens

    def total(self) -> Tally:
        out = Tally()
        for t in self.by_label.values():
            out.calls, out.cache_hits = out.calls + t.calls, out.cache_hits + t.cache_hits
            out.input, out.output = out.input + t.input, out.output + t.output
        return out

    def report(self) -> str:
        rows = [*self.by_label.items(), ("TOTAL", self.total())]
        return "\n".join(
            f"  {name:<12} calls={t.calls} (cached {t.cache_hits})  in={t.input:>6}  out={t.output:>5}"
            for name, t in rows
        )


def _jsonable(o: Any) -> Any:
    if isinstance(o, BaseModel):
        return o.model_dump(mode="json", exclude_none=True)
    if isinstance(o, type) and issubclass(o, BaseModel):  # output_format=Grade
        return o.model_json_schema()
    return str(o)


class _Messages:
    def __init__(self, inner: anthropic.AsyncAnthropic, meter: Meter, cache: Path | None) -> None:
        self._inner, self._meter, self._cache = inner, meter, cache

    def _path(self, kind: str, kw: dict) -> Path | None:
        if self._cache is None:
            return None
        key = hashlib.sha1(json.dumps([kind, kw], sort_keys=True, default=_jsonable).encode()).hexdigest()
        return self._cache / f"{key}.json"

    def _need_key(self) -> None:
        """Checked only before a real call: cache hits and $0 commands work without a key."""
        if not self._inner.api_key:
            raise SystemExit("ANTHROPIC_API_KEY is not set. In week3/: cp ../week2/.env .env")

    async def create(self, **kw: Any) -> Message:
        path = self._path("create", kw)
        hit = bool(path and path.exists())
        if hit:
            msg = Message.model_validate_json(path.read_text())
            print(f"    [llm] cache hit ({LABEL.get()})")
        else:
            self._need_key()
            msg = await self._inner.messages.create(**kw)
            if path:
                path.write_text(msg.model_dump_json())
        self._meter.add(msg.usage, hit)
        return msg

    async def parse(self, **kw: Any) -> Any:
        """Only what Week 2's crag.grade/rewrite read: .parsed_output (+ usage for the meter)."""
        fmt: type[BaseModel] = kw["output_format"]
        path = self._path("parse", kw)
        hit = bool(path and path.exists())
        if hit:
            d = json.loads(path.read_text())
            print(f"    [llm] cache hit ({LABEL.get()})")
        else:
            self._need_key()
            msg = await self._inner.messages.parse(**kw)
            d = {"parsed": msg.parsed_output.model_dump(mode="json"), "usage": msg.usage.model_dump(mode="json")}
            if path:
                path.write_text(json.dumps(d))
        usage = Usage.model_validate(d["usage"])
        self._meter.add(usage, hit)
        return SimpleNamespace(parsed_output=fmt.model_validate(d["parsed"]), usage=usage)


class Claude:
    """Duck-types the bit of AsyncAnthropic we use: client.messages.create / .parse."""

    def __init__(self, s: Settings, meter: Meter | None = None, cache_dir: Path = Path(".cache/llm")) -> None:
        key = s.anthropic_api_key.get_secret_value() if s.anthropic_api_key else None
        self._inner = anthropic.AsyncAnthropic(api_key=key, max_retries=3)
        self.meter = meter or Meter()
        cache = None
        if s.llm_cache:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache = cache_dir
        self.messages = _Messages(self._inner, self.meter, cache)

    async def close(self) -> None:
        await self._inner.close()
