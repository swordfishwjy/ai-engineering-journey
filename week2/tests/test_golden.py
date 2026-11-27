import pytest
from pydantic import ValidationError

from rag.golden import check, load_golden
from rag.models import Chunk, GoldItem, Span, overlaps


def chunk(path: str, a: int, b: int) -> Chunk:
    return Chunk(path=path, start_line=a, end_line=b, kind="md", heading="h", text="x")


@pytest.mark.parametrize(
    ("a", "b", "hit"),
    [(1, 9, False), (1, 10, True), (12, 14, True), (20, 30, True), (21, 30, False)],
)
def test_overlap_is_inclusive_on_both_ends(a, b, hit):
    assert overlaps(chunk("x.md", a, b), Span(path="x.md", lines=(10, 20))) is hit


def test_overlap_requires_same_path():
    assert not overlaps(chunk("y.md", 1, 100), Span(path="x.md", lines=(10, 20)))


@pytest.mark.parametrize(
    "item",
    [
        {"id": "a", "q": "Where is Kafka?", "kind": "unanswerable", "gold": [{"path": "x.md", "lines": [1, 2]}]},
        {"id": "b", "q": "How do I X?", "kind": "normal", "gold": []},
        {"id": "c", "q": "How do I X?", "kind": "normal", "gold": [{"path": "x.md", "lines": [5, 2]}]},
    ],
)
def test_gold_item_rejects_inconsistent_labels(item):
    with pytest.raises(ValidationError):
        GoldItem.model_validate(item)


def test_load_golden_reports_line_number_and_duplicates(tmp_path):
    good = '{"id": "g1", "q": "What is Kafka?", "kind": "unanswerable"}'
    f = tmp_path / "golden.jsonl"
    f.write_text(good + "\n\n" + good + "\n")
    with pytest.raises(SystemExit, match="duplicate id"):
        load_golden(f)
    f.write_text(good + '\n{"id": "g2", "q": "x"}\n')
    with pytest.raises(SystemExit, match=r"golden.jsonl:2"):
        load_golden(f)


def test_check_flags_missing_file_bad_range_and_uncovered_span(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/a.md").write_text("\n".join(f"line {i}" for i in range(1, 31)))
    golden = [
        GoldItem(id="ok", q="good one", kind="normal", gold=[Span(path="docs/a.md", lines=(3, 5))]),
        GoldItem(id="nofile", q="missing", kind="normal", gold=[Span(path="docs/b.md", lines=(1, 2))]),
        GoldItem(id="eof", q="too far", kind="normal", gold=[Span(path="docs/a.md", lines=(25, 40))]),
        GoldItem(id="gap", q="not chunked", kind="normal", gold=[Span(path="docs/a.md", lines=(20, 22))]),
        GoldItem(id="none", q="not here", kind="unanswerable"),
    ]
    chunks = [chunk("docs/a.md", 1, 10)]
    assert check(golden, chunks, tmp_path) == 3
