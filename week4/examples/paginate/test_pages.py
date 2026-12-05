import pytest

from pages import page_count, paginate

ITEMS = list(range(10))


def test_first_page():
    assert paginate(ITEMS, 1, 3) == [0, 1, 2]


def test_last_partial_page():
    assert paginate(ITEMS, 4, 3) == [9]


def test_past_the_end():
    assert paginate(ITEMS, 5, 3) == []


def test_rejects_page_zero():
    with pytest.raises(ValueError):
        paginate(ITEMS, 0, 3)


def test_page_count():
    assert (page_count(10, 3), page_count(0, 3)) == (4, 0)
