import pytest

from rag import chunking
from rag.chunking import approx_tokens, chunk_markdown, chunk_python, clean_markdown, read_lines
from rag.models import Chunk


def assert_lossless(chunks: list[Chunk], lines: list[str]) -> None:
    """Every non-blank line lands in some chunk, and each chunk's text is exactly its line range."""
    covered = {n for c in chunks for n in range(c.start_line, c.end_line + 1)}
    missing = [n for n, line in enumerate(lines, 1) if line.strip() and n not in covered]
    assert not missing, f"lines dropped: {missing[:10]}"
    for c in chunks:
        assert c.text == "\n".join(lines[c.start_line - 1 : c.end_line])


MD = """---
title: x
---

# Guide { #guide }

Intro paragraph.

## Install { #install }

```bash
# not a heading
pip install thing
```

## Use

{* ../../docs_src/use/tutorial001.py hl[2] *}

<font color="red">Hello</font> &amp; bye <!-- sponsors -->
"""


def test_clean_keeps_line_count_and_strips_noise():
    lines = clean_markdown(MD)
    assert len(lines) == len(read_lines(MD))  # the invariant citations depend on
    assert lines[:3] == ["", "", ""]  # front matter blanked, not removed
    assert lines[4] == "# Guide"
    assert "[code example: docs_src/use/tutorial001.py]" in lines
    assert "Hello & bye" in lines


def test_markdown_splits_on_headings_but_not_inside_code_fences(monkeypatch):
    monkeypatch.setattr(chunking, "MIN_TOKENS", 0)  # no merging: see the raw split
    chunks = chunk_markdown("docs/guide.md", MD)
    assert [c.heading for c in chunks] == ["Guide", "Guide > Install", "Guide > Use"]
    assert "# not a heading" in chunks[1].text
    assert chunks[0].start_line == 5  # trimmed to content: front matter + blank line skipped
    assert_lossless(chunks, clean_markdown(MD))


def test_tiny_parent_section_merges_into_child_and_takes_its_heading():
    text = "# Parent\n\n## Child\n\n" + "Real content here. " * 30
    [chunk] = chunk_markdown("docs/x.md", text)
    assert chunk.heading == "Parent > Child"
    assert chunk.start_line == 1


def test_oversized_section_becomes_overlapping_windows():
    text = "# Big\n\n" + "\n".join(f"Sentence number {i} about something." for i in range(400))
    chunks = chunk_markdown("docs/big.md", text)
    assert len(chunks) > 1
    assert all("(part " in c.heading for c in chunks)
    assert all(approx_tokens(c.text) <= chunking.MAX_TOKENS for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        assert b.start_line <= a.end_line  # overlap
    assert_lossless(chunks, clean_markdown(text))


def test_small_python_file_is_one_chunk():
    src = "from fastapi import FastAPI\n\napp = FastAPI()\n\n\n@app.get('/')\nasync def root():\n    return {}\n"
    [chunk] = chunk_python("docs_src/first/tutorial001.py", src)
    assert (chunk.start_line, chunk.end_line, chunk.heading) == (1, 8, "<module>")


def test_big_python_file_splits_on_defs_and_big_class_on_methods():
    methods = "\n".join(f"    def method_{i}(self, value: int) -> int:\n        return value * {i}\n" for i in range(120))
    src = (
        "import os\n\n\n# helper comment\n@decorator\ndef helper():\n    return os.getcwd()\n\n\n"
        f'class Big:\n    """Docstring."""\n\n{methods}'
    )
    chunks = chunk_python("pkg/mod.py", src)
    lines = read_lines(src)
    assert_lossless(chunks, lines)
    first = chunks[0]
    assert "# helper comment\n@decorator\ndef helper" in first.text  # comment + decorator stay with the def
    big = [c for c in chunks if c.heading.startswith("Big")]
    assert len(big) > 1 and all(c.heading.startswith("Big.") for c in big)  # split by method, not window
    assert not any("(part " in c.heading for c in chunks)
    assert all(approx_tokens(c.text) <= chunking.MAX_TOKENS for c in chunks)


def test_big_function_falls_back_to_windows():
    body = "\n".join(f"    x_{i} = compute({i})  # step {i}" for i in range(300))
    src = f"def huge():\n{body}\n    return x_0\n"
    chunks = chunk_python("pkg/huge.py", src)
    assert len(chunks) > 1 and all(c.heading.startswith("<module>") or "huge (part" in c.heading for c in chunks)
    assert_lossless(chunks, read_lines(src))


def test_syntax_error_falls_back_to_windows():
    src = "def broken(:\n" + "\n".join(f"    line_{i} = {i}" for i in range(400))
    chunks = chunk_python("pkg/broken.py", src)
    assert len(chunks) > 1
    assert_lossless(chunks, read_lines(src))


def test_read_lines_splits_only_on_newline():
    # str.splitlines() would make this 3 lines and shift every later line number
    assert read_lines("a\x0cb\r\nc") == ["a\x0cb", "c"]


def test_chunk_id_and_jsonl_round_trip():
    c = Chunk(path="fastapi/routing.py", start_line=10, end_line=42, kind="py", heading="f", text="x")
    assert c.id == "fastapi/routing.py#L10-L42"
    assert '"id":"fastapi/routing.py#L10-L42"' in c.model_dump_json()
    assert Chunk.model_validate_json(c.model_dump_json()) == c  # computed "id" is ignored on load


@pytest.mark.parametrize("bad", [{"start_line": 0}, {"kind": "pdf"}])
def test_chunk_rejects_bad_fields(bad):
    with pytest.raises(ValueError):
        Chunk(**{"path": "a.py", "start_line": 1, "end_line": 1, "kind": "py", "heading": "h", "text": "x"} | bad)
