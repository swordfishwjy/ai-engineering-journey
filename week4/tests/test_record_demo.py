"""The demo recorder must never call the API and never write a local path into a public trace."""

import pytest

from reviewer.llm_nodes import Review
from reviewer.record_demo import ReplayLLM, scrub


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_cache_miss_refuses_a_live_call(tmp_path):
    llm = ReplayLLM(cache=tmp_path)  # empty cache
    with pytest.raises(LookupError, match="refusing a live API call"):
        await llm.messages.parse(model="m", max_tokens=1, system="s",
                                 messages=[{"role": "user", "content": "x"}], output_format=Review)  # fmt: skip


@pytest.mark.anyio
async def test_cache_hit_is_served_and_metered(tmp_path):
    llm = ReplayLLM(cache=tmp_path)
    kw = {"model": "m", "max_tokens": 1, "system": "s", "output_format": Review,
          "messages": [{"role": "user", "content": '<function file="a.py" name="f" changed_lines="1">'}]}  # fmt: skip
    llm._m._path("parse", kw).write_text(
        '{"parsed": {"findings": []}, "usage": {"input_tokens": 7, "output_tokens": 3}}'
    )
    resp = await llm.messages.parse(**kw)
    assert resp.parsed_output.findings == []
    [call] = llm.calls
    assert call | {"generated_on": None} == {"kind": "review", "function": "f", "input_tokens": 7, "output_tokens": 3,
                                             "generated_on": None}  # fmt: skip


def test_scrub_rewrites_paths_and_refuses_leaks():
    assert scrub("/Users/me/x/repo/a.py", [("/Users/me/x/repo", "<repo>")], ["/Users/"]) == "<repo>/a.py"
    with pytest.raises(ValueError, match="private"):
        scrub("by me@example.com", [], ["me@example.com"])
