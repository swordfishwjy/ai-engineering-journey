"""The three local tools: typed inputs (Pydantic), implementations, and their JSON Schemas.

Each tool = an input model (validation + schema source) + an async function + a description.
The model only ever chooses *arguments*; identity (customer_id) and clocks come from ToolContext.
"""

import asyncio
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any

import anthropic
from pydantic import BaseModel, ConfigDict, Field

from .db import connect_readonly


class ToolError(Exception):
    """An expected failure the model should see and can react to (e.g. "order not found")."""


@dataclass(frozen=True)
class ToolContext:
    """Per-request facts the model must NOT control. Set by the server, never from tool arguments."""

    customer_id: str
    db_path: Path
    policy_dir: Path
    today: date = field(default_factory=date.today)


# ---------------- inputs: one Pydantic model per tool ----------------
class QueryOrderStatusInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=r"^[A-Z]-\d{4}$", description="Order id, e.g. A-1001")


class CalculateRefundInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    amount: float = Field(gt=0, le=100_000, description="Item price in USD, e.g. 199.00")
    days_since_purchase: int = Field(ge=0, le=3650, description="Whole days between purchase and today")


class SearchPolicyDocsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    keyword: str = Field(min_length=2, max_length=60, description="One to three words, e.g. 'refund', 'opened electronics'")


# ---------------- implementations ----------------
def _fetch_order(db_path: Path, order_id: str, customer_id: str) -> dict[str, Any] | None:
    with connect_readonly(db_path) as conn:  # parameterized SQL: the id is data, never SQL
        row = conn.execute(
            "SELECT * FROM orders WHERE order_id = ? AND customer_id = ?", (order_id, customer_id)
        ).fetchone()
    return dict(row) if row else None


async def query_order_status(args: QueryOrderStatusInput, ctx: ToolContext) -> dict[str, Any]:
    row = await asyncio.to_thread(_fetch_order, ctx.db_path, args.order_id, ctx.customer_id)
    if row is None:  # same answer for "doesn't exist" and "someone else's": no existence leak
        raise ToolError(f"No order {args.order_id} found for this customer.")
    purchased = date.fromisoformat(row["purchased_on"])
    return {
        "order_id": row["order_id"],
        "status": row["status"],
        "item": row["item"],
        "amount": row["amount_cents"] / 100,
        "purchased_on": row["purchased_on"],
        "days_since_purchase": (ctx.today - purchased).days,  # computed here: models are bad at dates
        "carrier": row["carrier"],
        "tracking_no": row["tracking_no"],
        "customer_notes": row["notes"],  # untrusted free text, returned as data
    }


REFUND_TIERS = ((30, Decimal("1.00")), (60, Decimal("0.50")))  # (max days inclusive, share refunded)


async def calculate_refund(args: CalculateRefundInput, ctx: ToolContext) -> dict[str, Any]:
    amount = Decimal(str(args.amount))  # str() first: Decimal(0.1) would keep float noise
    rate = next((r for max_days, r in REFUND_TIERS if args.days_since_purchase <= max_days), Decimal(0))
    refund = (amount * rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return {
        "refund_amount": float(refund),
        "refund_rate": float(rate),
        "eligible": rate > 0,
        "rule": "100% within 30 days, 50% within 31-60 days, none after 60 days",
    }


@lru_cache(maxsize=4)
def _load_sections(policy_dir: Path) -> tuple[tuple[str, str, str], ...]:
    """(doc, heading, body) for every '## ' section. Cached: policy files are static at runtime."""
    sections = []
    for path in sorted(policy_dir.glob("*.md")):
        for chunk in re.split(r"^## ", path.read_text(), flags=re.M)[1:]:
            heading, _, body = chunk.partition("\n")
            sections.append((path.stem, heading.strip(), body.strip()))
    return tuple(sections)


def _search(policy_dir: Path, keyword: str, limit: int = 3) -> list[dict[str, str]]:
    words = [w for w in re.findall(r"\w+", keyword.lower()) if len(w) > 1]
    scored = []
    for doc, heading, body in _load_sections(policy_dir):
        h, b = heading.lower(), body.lower()
        score = sum(3 * h.count(w) + b.count(w) for w in words)  # heading hits weigh more
        if score:
            scored.append((score, {"doc": doc, "section": heading, "text": body}))
    scored.sort(key=lambda s: -s[0])
    return [hit for _, hit in scored[:limit]]


async def search_policy_docs(args: SearchPolicyDocsInput, ctx: ToolContext) -> dict[str, Any]:
    matches = await asyncio.to_thread(_search, ctx.policy_dir, args.keyword)
    if not matches:  # not an error: "nothing found" is a valid answer the model can act on
        return {"matches": [], "hint": "No section matched. Try a broader keyword such as 'refund' or 'return'."}
    return {"matches": matches}


# ---------------- registry + JSON Schemas ----------------
ToolFn = Callable[[Any, ToolContext], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str  # this is a prompt: say WHEN to use the tool, not only what it does
    input_model: type[BaseModel]
    fn: ToolFn

    def to_anthropic(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            # transform_schema: Pydantic -> the JSON Schema subset strict mode accepts. Unsupported
            # constraints (pattern, min/max) move into descriptions; Pydantic still enforces them.
            "input_schema": anthropic.transform_schema(self.input_model),
            "strict": True,  # sampling is constrained to the schema: valid JSON, right types, no extra keys
        }


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in (
        Tool(
            "query_order_status",
            "Look up one of the signed-in customer's orders: status, item, price, purchase date, "
            "days since purchase, and tracking. Use it whenever the user refers to an order id. "
            "For several orders, call it once per order in the same turn.",
            QueryOrderStatusInput,
            query_order_status,
        ),
        Tool(
            "calculate_refund",
            "Compute the refund for an item under the store's refund rules. Always use this instead of "
            "doing refund math yourself. Get amount and days_since_purchase from query_order_status first.",
            CalculateRefundInput,
            calculate_refund,
        ),
        Tool(
            "search_policy_docs",
            "Search the store's policy documents (returns, refunds, shipping). Use it for any policy "
            "question, and cite the section you used.",
            SearchPolicyDocsInput,
            search_policy_docs,
        ),
    )
}
