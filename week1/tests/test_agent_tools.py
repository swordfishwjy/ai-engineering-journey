"""Tools + executor: business rules, validation, safety. Pure local code, no model."""

import asyncio
import sqlite3
import time

import pytest

from app.agent import TOOLS, Tool, ToolContext, ToolExecutor
from app.agent.db import connect_readonly
from app.agent.tools import (
    CalculateRefundInput,
    QueryOrderStatusInput,
    SearchPolicyDocsInput,
    calculate_refund,
    query_order_status,
    search_policy_docs,
)

from .agent_fakes import make_ctx

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def ctx(tmp_path) -> ToolContext:
    return make_ctx(tmp_path)


# ---------- tools ----------
async def test_query_own_order_computes_days_since_purchase(ctx):
    r = await query_order_status(QueryOrderStatusInput(order_id="A-1001"), ctx)
    assert r["status"] == "delivered" and r["amount"] == 199.0
    assert r["days_since_purchase"] == 20  # 2026-11-01 -> 2026-11-21


async def test_other_customers_order_looks_exactly_like_a_missing_one(ctx):
    from app.agent import ToolError

    with pytest.raises(ToolError) as theirs:
        await query_order_status(QueryOrderStatusInput(order_id="A-2001"), ctx)  # belongs to c-77
    with pytest.raises(ToolError) as missing:
        await query_order_status(QueryOrderStatusInput(order_id="A-9999"), ctx)
    assert str(theirs.value).replace("A-2001", "X") == str(missing.value).replace("A-9999", "X")


@pytest.mark.parametrize(
    ("amount", "days", "refund"),
    [(199.0, 0, 199.0), (199.0, 30, 199.0), (199.0, 31, 99.5), (19.99, 45, 10.0), (450.0, 60, 225.0), (450.0, 61, 0.0)],
)
async def test_refund_tiers_and_rounding(ctx, amount, days, refund):
    r = await calculate_refund(CalculateRefundInput(amount=amount, days_since_purchase=days), ctx)
    assert r["refund_amount"] == refund  # 19.99 * 0.5 = 9.995 -> 10.00 (ROUND_HALF_UP on Decimal)
    assert r["eligible"] is (refund > 0)


async def test_policy_search_ranks_and_handles_no_match(ctx):
    r = await search_policy_docs(SearchPolicyDocsInput(keyword="opened electronics"), ctx)
    assert r["matches"][0]["section"] == "Opened electronics"
    r = await search_policy_docs(SearchPolicyDocsInput(keyword="refund"), ctx)
    assert r["matches"][0]["doc"] == "refunds"
    r = await search_policy_docs(SearchPolicyDocsInput(keyword="xyzzy"), ctx)
    assert r["matches"] == [] and "hint" in r


def test_readonly_connection_refuses_writes(ctx):
    with connect_readonly(ctx.db_path) as conn, pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM orders")


def test_schemas_are_strict():
    for tool in TOOLS.values():
        spec = tool.to_anthropic()
        assert spec["strict"] is True
        assert spec["input_schema"]["additionalProperties"] is False
        assert set(spec["input_schema"]["required"]) == set(tool.input_model.model_fields)
    # constraints strict mode can't express are moved into the description (and enforced by Pydantic)
    order_id = TOOLS["query_order_status"].to_anthropic()["input_schema"]["properties"]["order_id"]
    assert "pattern" not in order_id and "pattern" in order_id["description"]


# ---------- executor ----------
async def test_unknown_tool_and_bad_arguments_become_error_results(ctx):
    ex = ToolExecutor(TOOLS, ctx)
    r = await ex.run_one("t1", "delete_everything", {})
    assert not r.ok and "Unknown tool" in r.content
    r = await ex.run_one("t2", "query_order_status", {"order_id": "1001"})  # fails the pattern
    assert not r.ok and "order_id" in r.content and "pattern" in r.content
    r = await ex.run_one("t3", "calculate_refund", {"amount": -5, "days_since_purchase": 3, "x": 1})
    assert not r.ok and "amount" in r.content and "x" in r.content  # negative amount + extra key
    assert r.to_block() == {"type": "tool_result", "tool_use_id": "t3", "content": r.content, "is_error": True}


async def slow(args, ctx):
    await asyncio.sleep(0.2)
    return {"ok": True}


async def broken(args, ctx):
    raise RuntimeError("db password is hunter2")


def tool(name, fn):
    return Tool(name, "test tool", SearchPolicyDocsInput, fn)


async def test_timeout_and_internal_errors_do_not_raise_or_leak(ctx):
    ex = ToolExecutor({"slow": tool("slow", slow), "broken": tool("broken", broken)}, ctx, timeout=0.05)
    r = await ex.run_one("t1", "slow", {"keyword": "ab"})
    assert not r.ok and "timed out" in r.content
    r = await ex.run_one("t2", "broken", {"keyword": "ab"})
    assert not r.ok and "internal error" in r.content and "hunter2" not in r.content


async def test_parallel_calls_run_concurrently_and_keep_order(ctx):
    class Call:  # shape of an SDK ToolUseBlock
        def __init__(self, id, name, input):
            self.id, self.name, self.input = id, name, input

    ex = ToolExecutor({"slow": tool("slow", slow)}, ctx)
    start = time.perf_counter()
    results = await ex.run_all([Call(f"t{i}", "slow", {"keyword": "ab"}) for i in range(5)])
    assert time.perf_counter() - start < 0.5  # 5 x 0.2s sequentially would be 1.0s
    assert [r.tool_use_id for r in results] == [f"t{i}" for i in range(5)]


async def test_large_results_are_truncated(ctx):
    async def big(args, ctx):
        return {"blob": "x" * 10_000}

    r = await ToolExecutor({"big": tool("big", big)}, ctx, max_result_chars=500).run_one("t", "big", {"keyword": "ab"})
    assert r.ok and len(r.content) < 600 and "truncated" in r.content
