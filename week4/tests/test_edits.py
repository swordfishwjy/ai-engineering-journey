import pytest

from reviewer.edits import Edit, apply_edits

SRC = "def f(x):\n    return x + 1\n\n\ndef g(x):\n    return x + 1\n"


@pytest.fixture
def root(tmp_path):
    (tmp_path / "m.py").write_text(SRC)
    (tmp_path / "test_m.py").write_text("assert True\n")
    (tmp_path.parent / "outside.py").write_text("x = 1\n")
    return tmp_path


def test_exact_once_applies(root):
    assert apply_edits(root, [Edit(path="m.py", old="def f(x):\n    return x + 1", new="def f(x):\n    return x + 2")]) == []
    assert "return x + 2" in (root / "m.py").read_text()


def test_later_edits_see_earlier_ones(root):
    edits = [Edit(path="m.py", old="def f(x):", new="def h(x):"), Edit(path="m.py", old="def h(x):", new="def k(x):")]
    assert apply_edits(root, edits) == []
    assert "def k(x):" in (root / "m.py").read_text()


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (Edit(path="m.py", old="return x + 1", new="?"), "appears 2 times"),  # ambiguous
        (Edit(path="m.py", old="return x+1", new="?"), "appears 0 times"),  # not copied exactly
        (Edit(path="m.py", old="", new="?"), "appears 0 times"),  # empty `old` matches everywhere: refuse
        (Edit(path="nope.py", old="a", new="b"), "does not exist"),
        (Edit(path="../outside.py", old="x = 1", new="x = 2"), "outside the repository"),
        (Edit(path="test_m.py", old="assert True", new="assert 1"), "read-only"),  # the critic is protected
    ],
)
def test_rejections(root, edit, message):
    [error] = apply_edits(root, [edit])
    assert message in error


def test_all_or_nothing(root):
    good = Edit(path="m.py", old="def f(x):", new="def h(x):")
    bad = Edit(path="m.py", old="missing", new="?")
    assert len(apply_edits(root, [good, bad])) == 1
    assert (root / "m.py").read_text() == SRC  # the good edit was NOT written either
