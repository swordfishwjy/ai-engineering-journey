"""Ex2: Week 2's corrective-RAG router (crag.route's while-loop) rebuilt as a LangGraph StateGraph.

    uv run python -m agents.router_graph --mermaid           # the diagram, generated from code ($0)
    uv run python -m agents.router_graph g02                 # run + print every checkpoint
    uv run python -m agents.router_graph g02 --travel        # + replay and fork from a past checkpoint
    uv run python -m agents.router_graph g02 --travel --fork-query "celery beat schedule"

                         ┌── high ──────────────────────────────→ [answer] → END
    START → [search] ────┼── gray → [grade] ── relevant ────────→ [answer]
               ▲         └── low ─┐            └─ not relevant ─┐
               │                  ▼                             ▼
               └──── [rewrite] ◄── not rewritten yet ── else → [refuse] → END

Only grade/rewrite call Claude (Haiku). The answer node does NOT, unless --answer: answering is
Week 2 Ex4's job; this exercise is about control flow and checkpoints.
"""

import argparse
import asyncio
from typing import Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from rag import crag
from rag.models import Chunk

from .config import Settings, get_settings
from .llm import Claude
from .react import ANSWER
from .search import Searcher, as_text, question

REFUSAL = "I can't find that in the FastAPI docs."


class RagState(TypedDict, total=False):
    # Plain JSON-able values only: the checkpointer serializes the whole state after every step.
    question: str
    query: str  # the query that produced `hits` (the question, or its rewrite)
    hits: list[dict]  # [{"chunk": Chunk.model_dump(), "score": 7.1}, ...]
    top: float
    relevant: bool  # set by grade (gray zone only)
    rewritten: bool  # the one-rewrite guard
    branch: str  # answer | graded | rewritten | refused
    answer: str


def chunks(st: RagState) -> list[Chunk]:
    return [Chunk.model_validate(h["chunk"]) for h in st["hits"]]


def build(searcher: Searcher, client: Claude, s: Settings, llm_answer: bool = False, checkpointer=None):
    # ---- nodes: read the whole state, return ONLY the keys they change ----
    async def search(st: RagState) -> RagState:
        q = st.get("query") or st["question"]
        hits = await searcher(q)
        return {
            "query": q,
            "hits": [{"chunk": c.model_dump(), "score": round(sc, 2)} for c, sc in hits],
            "top": hits[0][1] if hits else float("-inf"),
        }

    async def grade(st: RagState) -> RagState:
        g = await crag.grade(client, s.agent_model, st["question"], chunks(st))  # original question, not the query
        return {"relevant": g.relevant}

    async def rewrite(st: RagState) -> RagState:
        return {"query": await crag.rewrite(client, s.agent_model, st["question"]), "rewritten": True}

    async def answer(st: RagState) -> RagState:
        branch = "rewritten" if st.get("rewritten") else "graded" if st.get("relevant") else "answer"
        if not llm_answer:
            return {"branch": branch, "answer": f"(skipped: would answer from {len(st['hits'])} chunks; pass --answer)"}
        resp = await client.messages.create(
            model=s.agent_model,
            max_tokens=2048,
            system=ANSWER,
            messages=[{"role": "user", "content": f"{as_text([(c, 0.0) for c in chunks(st)])}\n\n<question>{st['question']}</question>"}],
        )
        return {"branch": branch, "answer": "".join(b.text for b in resp.content if b.type == "text")}

    async def refuse(st: RagState) -> RagState:
        return {"branch": "refused", "answer": REFUSAL}

    # ---- conditional edges: the router. Pure functions of state, no side effects ----
    def retry_or_refuse(st: RagState) -> Literal["rewrite", "refuse"]:
        return "refuse" if st.get("rewritten") else "rewrite"  # one rewrite only

    def after_search(st: RagState) -> Literal["answer", "grade", "rewrite", "refuse"]:
        z = crag.zone(st["top"], s)  # same thresholds as Week 2 (gate_high / gate_low)
        return "answer" if z == "high" else "grade" if z == "gray" else retry_or_refuse(st)

    def after_grade(st: RagState) -> Literal["answer", "rewrite", "refuse"]:
        return "answer" if st["relevant"] else retry_or_refuse(st)

    b = StateGraph(RagState)
    for node in (search, grade, rewrite, answer, refuse):
        b.add_node(node.__name__, node)
    b.add_edge(START, "search")
    b.add_conditional_edges("search", after_search, ["answer", "grade", "rewrite", "refuse"])
    b.add_conditional_edges("grade", after_grade, ["answer", "rewrite", "refuse"])
    b.add_edge("rewrite", "search")  # the cycle that replaces Week 2's `while True`
    b.add_edge("answer", END)
    b.add_edge("refuse", END)
    return b.compile(checkpointer=checkpointer)


# ---------------- printing helpers ----------------
def brief(update: dict) -> dict:
    """Hide the big `hits` list: show the top 2 ids instead."""
    out = {k: v for k, v in update.items() if k != "hits"}
    if "hits" in update:
        out["hits"] = [f"{h['chunk']['path']}#L{h['chunk']['start_line']} ({h['score']})" for h in update["hits"][:2]]
    if isinstance(out.get("top"), float):
        out["top"] = round(out["top"], 2)
    return out


async def run(graph, inputs, cfg) -> None:
    """astream(stream_mode="updates") yields {node_name: partial_update} after each node finishes."""
    async for upd in graph.astream(inputs, cfg, stream_mode="updates"):
        for node, delta in upd.items():
            print(f"  [{node}] {brief(delta or {})}")


async def history(graph, cfg) -> list:
    """Every checkpoint of the thread (all branches), oldest first."""
    snaps = [h async for h in graph.aget_state_history(cfg)][::-1]
    for i, h in enumerate(snaps):
        v = h.values
        print(
            f"  #{i:<2} step={h.metadata.get('step'):<2} next={str(h.next):<14} "
            f"query={v.get('query', '-')!r:.50} top={round(v['top'], 1) if 'top' in v else '-'} "
            f"rewritten={v.get('rewritten', False)} branch={v.get('branch', '-')}"
        )
    return snaps


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("q", nargs="?", default="g02", help="a golden id like g02, or a question")
    p.add_argument("--mermaid", action="store_true", help="print the graph as Mermaid and exit")
    p.add_argument("--travel", action="store_true", help="replay and fork from a past checkpoint")
    p.add_argument("--fork-query", help="the query to inject in the fork (default: the question = a 'bad rewrite')")
    p.add_argument("--answer", action="store_true", help="really generate the answer (1 more Haiku call)")
    a = p.parse_args()
    s = get_settings()
    client = Claude(s)

    if a.mermaid:
        print(build(None, client, s).get_graph().draw_mermaid())  # nodes aren't called: no searcher needed
        return

    q = question(a.q)
    cfg = {"configurable": {"thread_id": f"router-{a.q}"}}  # one thread = one run's checkpoint timeline
    async with Searcher(s) as searcher:
        graph = build(searcher, client, s, a.answer, InMemorySaver())
        print(f"Q: {q}\n\n── run " + "─" * 60)
        await run(graph, {"question": q}, cfg)
        final = (await graph.aget_state(cfg)).values
        print(f"\n  branch={final['branch']}  answer={final['answer'][:300]}")

        print("\n── checkpoints (one per super-step) " + "─" * 30)
        snaps = await history(graph, cfg)

        if a.travel:
            # Pick a point in the past: just before `rewrite` if the run rewrote, else just before the 1st search.
            cp = next((h for h in snaps if h.next == ("rewrite",)), None) or next(h for h in snaps if h.next == ("search",))
            print(f"\n── REPLAY from #{snaps.index(cp)} (next={cp.next}): nodes re-execute, LLM calls run again " + "─" * 5)
            await run(graph, None, cp.config)  # input None + an old checkpoint's config = resume from there

            fq = a.fork_query or q
            print(f"\n── FORK from #{snaps.index(cp)}: pretend `rewrite` produced {fq!r} " + "─" * 10)
            # as_node="rewrite": the update is recorded as if rewrite wrote it, so the graph continues with
            # rewrite's outgoing edge (-> search). A NEW checkpoint is added; nothing is erased.
            fork_cfg = await graph.aupdate_state(cp.config, {"query": fq, "rewritten": True}, as_node="rewrite")
            await run(graph, None, fork_cfg)

            print("\n── checkpoints now (old branch kept, replay + fork appended) " + "─" * 5)
            await history(graph, cfg)

    print("\ntokens:\n" + client.meter.report())
    await client.close()


if __name__ == "__main__":
    asyncio.run(main())
