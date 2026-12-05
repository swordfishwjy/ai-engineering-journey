"""The write → run → fix loop with a scripted fixer ($0) and the real sandbox."""

import pytest

from reviewer.fix_loop import (
    FIX_DIRECT,
    RIGHT,
    TAMPER,
    WRONG,
    FakeFixer,
    demo_repo,
    fix_loop,
    git,
)

from .test_sandbox import pytestmark as docker_marks

pytestmark = docker_marks


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def test_red_to_green_in_two_tries(tmp_path):
    repo = await demo_repo(tmp_path)
    fixer = FakeFixer([WRONG, RIGHT])
    r = await fix_loop(fixer, "fake", repo)

    assert (r.fixed, r.tries) == (True, 2)
    assert "+    start = (page - 1) * per_page" in r.diff
    # try 2's prompt carries try 1's outcome and the CURRENT code (with try 1's edit in it)
    assert "Attempt 1: start is one too far" in fixer.prompts[1]
    assert "start = page * per_page - 1" in fixer.prompts[1]
    assert "test_first_page" in fixer.prompts[1]  # failing test names come through in the traceback tail
    # isolation: the repo's own working copy is untouched, and the worktree is gone
    assert "start = page * per_page\n" in (repo / "pages.py").read_text()
    assert (await git(repo, "worktree", "list")).count("\n") == 1


async def test_impossible_gives_up_and_tests_stay_untouched(tmp_path):
    repo = await demo_repo(tmp_path, impossible=True)
    fixer = FakeFixer([TAMPER, FIX_DIRECT])
    r = await fix_loop(fixer, "fake", repo)

    assert (r.fixed, r.tries) == (False, 2)
    assert "test_impossible.py" not in r.diff  # the tamper edit was rejected, not applied
    assert "read-only" in fixer.prompts[1]  # and the model was told why


async def test_already_green_costs_no_llm_call(tmp_path):
    repo = await demo_repo(tmp_path)
    src = repo / "pages.py"
    src.write_text(src.read_text().replace("start = page * per_page", "start = (page - 1) * per_page"))
    await git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "fix")
    r = await fix_loop(FakeFixer([]), "fake", repo)  # an empty script would raise if the LLM were called
    assert (r.fixed, r.tries, r.summary) == (True, 0, "already green")
