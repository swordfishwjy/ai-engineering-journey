from rag.models import Chunk
from rag.rerank import rerank


class FakeEncoder:
    """Scores by how often 'cors' appears: no model download, deterministic."""

    def rerank(self, query, documents, batch_size=8):
        return [d.lower().count("cors") for d in documents]


def chunk(path: str, text: str) -> Chunk:
    return Chunk(path=path, start_line=1, end_line=2, kind="md", heading="h", text=text)


def test_rerank_orders_by_score_and_keeps_scores_on_the_right_chunk():
    # lengths and scores disagree, so a bug in un-sorting the length-sorted batches would show
    chunks = [chunk("a.md", "cors " * 3), chunk("b.md", "a long chunk about something else entirely"), chunk("c.md", "cors")]
    out = rerank(FakeEncoder(), "cors?", chunks, top=2, header=False)
    assert [(c.path, s) for c, s in out] == [("a.md", 3.0), ("c.md", 1.0)]


def test_header_lets_the_model_see_the_path():
    chunks = [chunk("starlette:cors.py", "x"), chunk("docs/other.md", "x")]
    [(top, score)] = rerank(FakeEncoder(), "cors?", chunks, top=1)
    assert top.path == "starlette:cors.py" and score == 1.0
