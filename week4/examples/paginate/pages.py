"""The planted bug for Ex2's fix loop. Don't fix it by hand: the loop's job."""


def paginate(items: list, page: int, per_page: int) -> list:
    """The items on 1-indexed `page`. Pages past the end are empty."""
    if page < 1 or per_page < 1:
        raise ValueError("page and per_page must be >= 1")
    start = page * per_page
    return items[start : start + per_page]


def page_count(n_items: int, per_page: int) -> int:
    """Pages needed for n_items (0 items -> 0 pages)."""
    return -(-n_items // per_page)
