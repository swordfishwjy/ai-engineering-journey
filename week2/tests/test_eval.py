import pytest

from rag.eval_retrieval import first_hit, score
from rag.golden import expand_includes
from rag.models import Chunk, GoldItem, Span


def chunk(path: str, a: int, b: int) -> Chunk:
    return Chunk(path=path, start_line=a, end_line=b, kind="md", heading="h", text="x")


ITEM = GoldItem(id="g", q="how do I x?", kind="normal", gold=[Span(path="a.md", lines=(10, 20))])


def test_first_hit_is_rank_of_first_overlapping_chunk():
    results = [chunk("b.md", 10, 20), chunk("a.md", 1, 9), chunk("a.md", 15, 30), chunk("a.md", 10, 12)]
    assert first_hit(ITEM, results) == 3
    assert first_hit(ITEM, results[:2]) is None


def test_score_recall_at_k_and_mrr():
    s = score([1, 4, None, 2])
    assert s["R@1"] == 0.25 and s["R@3"] == 0.5 and s["R@5"] == 0.75 and s["R@10"] == 0.75
    assert s["MRR"] == pytest.approx((1 + 1 / 4 + 0 + 1 / 2) / 4)


def test_expand_includes_credits_embedded_examples(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs_src/body").mkdir(parents=True)
    (tmp_path / "docs_src/body/tutorial001.py").write_text("a = 1\nb = 2\nc = 3\n")
    (tmp_path / "docs/body.md").write_text(
        "# Body\n\ntext\n\n{* ../../docs_src/body/tutorial001.py hl[2] *}\n\n{* ../../docs_src/missing.py *}\n"
    )
    item = GoldItem(id="g", q="body?", kind="normal", gold=[Span(path="docs/body.md", lines=(1, 7))])
    out = expand_includes(item, tmp_path)
    assert [(s.path, s.lines) for s in out.gold] == [("docs/body.md", (1, 7)), ("docs_src/body/tutorial001.py", (1, 4))]
    narrow = item.model_copy(update={"gold": [Span(path="docs/body.md", lines=(1, 3))]})
    assert expand_includes(narrow, tmp_path) is narrow  # include outside the span: nothing added
