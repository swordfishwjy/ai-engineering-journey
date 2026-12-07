"""Saturday at $0: the real graph + the reverse-the-fix harness, on a LOCAL 'upstream' repo with a scripted LLM.

upstream history:  bug commit (pages.py has the off-by-one; tests don't cover it)
                   fix commit X (fixes pages.py + adds hidden tests T: test_first_page, test_last_partial_page)
"""

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from reviewer.checks import bandit_findings, ruff_findings
from reviewer.edits import Edit
from reviewer.evaluate import make_case, oracle, run_case
from reviewer.fix_loop import Fix, git
from reviewer.graph import build
from reviewer.llm_nodes import FakeLLM, LLMFinding, Review

from .test_sandbox import pytestmark as docker_marks

BUG = '''def paginate(items, page, per_page):
    """The items on 1-indexed `page`."""
    if page < 1 or per_page < 1:
        raise ValueError("page and per_page must be >= 1")
    start = page * per_page
    return items[start : start + per_page]
'''
FIXED = BUG.replace("start = page * per_page", "start = (page - 1) * per_page")
TESTS = '''import pytest
from pages import paginate


def test_rejects_page_zero():
    with pytest.raises(ValueError):
        paginate([1], 0, 1)


def test_past_the_end():
    assert paginate(list(range(10)), 5, 3) == []
'''
HIDDEN = TESTS + '''

def test_first_page():
    assert paginate(list(range(10)), 1, 3) == [0, 1, 2]


def test_last_partial_page():
    assert paginate(list(range(10)), 4, 3) == [9]
'''
RIGHT = Fix(diagnosis="1-indexed page", edits=[Edit(path="pages.py", old="start = page * per_page", new="start = (page - 1) * per_page")])
WRONG = Fix(diagnosis="guess", edits=[Edit(path="pages.py", old="start = page * per_page", new="start = page * per_page - 1")])
BREAK = Fix(diagnosis="breaks a test", edits=[Edit(path="pages.py", old='raise ValueError("page and per_page must be >= 1")', new="return []")])


def flag_changed_line(prompt: str) -> Review:
    import re

    line = int(re.search(r'changed_lines="(\d+)', prompt)[1])
    return Review(findings=[LLMFinding(line=line, severity="blocking", message="start skips the first page for page=1"),
                            LLMFinding(line=999, severity="blocking", message="hallucinated location")])  # fmt: skip


@pytest.fixture
async def case(tmp_path):
    up = tmp_path / "upstream"
    up.mkdir()

    async def commit(msg):
        await git(up, "add", ".")
        await git(up, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", msg)

    await git(up, "init", "-q")
    (up / "pages.py").write_text(BUG)
    (up / "test_pages.py").write_text(TESTS)
    await commit("bug")
    (up / "pages.py").write_text(FIXED)
    (up / "test_pages.py").write_text(HIDDEN)
    await commit("fix off-by-one (#1)")
    return await make_case(up, "HEAD", "pr1", cases=tmp_path / "cases")


@pytest.fixture
def anyio_backend():
    return "asyncio"


# ---------------- no Docker ----------------
@pytest.mark.anyio
async def test_case_is_the_reverse_of_the_fix(case):
    assert (case.src_files, case.test_files, case.hidden) == (["pages.py"], ["test_pages.py"], ["test_first_page", "test_last_partial_page"])
    assert "start = page * per_page\n" in (case.root / "pages.py").read_text()  # the bug is back
    assert "test_first_page" not in (case.root / "test_pages.py").read_text()  # T is not in the agent's checkout


@pytest.mark.anyio
async def test_static_checks_only_blame_changed_lines(tmp_path):
    (tmp_path / "m.py").write_text("import subprocess\n\n\ndef f(x):\n    subprocess.call(x, shell=True)\n    return undefined + eval(x)\n")
    ruff = await ruff_findings(tmp_path, {"m.py": [6]})
    bandit = await bandit_findings(tmp_path, {"m.py": [6]})
    assert [(f["line"], f["severity"], f["message"][:4]) for f in ruff] == [(6, "blocking", "F821")]
    assert [(f["line"], f["message"][:4]) for f in bandit] == [(6, "B307")]  # eval; line 5's shell=True isn't changed


# ---------------- Docker ----------------
@pytest.mark.anyio
@docker_marks[1]
async def test_oracle_says_the_case_is_valid(case):
    o = await oracle(case)
    assert o["bug reproduces (T red)"] and o["real fix passes (all green)"], o


@pytest.mark.anyio
@docker_marks[1]
async def test_right_fix_turns_the_hidden_test_green(case):
    llm = FakeLLM(review=flag_changed_line, fixes=[RIGHT])
    row = await run_case(case, llm, "fake", auto_approve=True)
    assert row | {"outcome": ""} == {"case": "pr1", "flagged": True, "blocking": 1, "dropped": 1, "proposals": 1,
                                     "agent tests": "pass", "hidden T": "✔", "full suite": "✔", "outcome": ""}  # fmt: skip
    review_prompt = next(p for kind, p in llm.prompts if kind == "Review")
    assert "-    start = (page - 1) * per_page" in review_prompt  # the reviewer sees the "before" side of the diff
    assert "test_first_page" not in "".join(p for _, p in llm.prompts)  # T never reaches the model


@pytest.mark.anyio
@docker_marks[1]
async def test_wrong_fix_fools_the_agent_but_not_the_grader(case):
    row = await run_case(case, FakeLLM(review=flag_changed_line, fixes=[WRONG]), "fake", auto_approve=True)
    assert (row["agent tests"], row["hidden T"]) == ("pass", "✘")  # why the eval needs a hidden test


@pytest.mark.anyio
@docker_marks[1]
async def test_failing_tests_loop_back_then_give_up(case):
    llm = FakeLLM(review=flag_changed_line, fixes=[BREAK, BREAK])
    row = await run_case(case, llm, "fake", auto_approve=True)
    assert (row["proposals"], row["agent tests"], row["hidden T"]) == (2, "fail", "✘")
    assert "gave up" in row["outcome"]
    second_fix_prompt = [p for kind, p in llm.prompts if kind == "Fix"][1]
    assert "<failing_test_run>" in second_fix_prompt and "test_rejects_page_zero" in second_fix_prompt


@pytest.mark.anyio
async def test_bad_edits_get_one_self_correction_and_feedback_reaches_the_fixer(case):
    bad = Fix(diagnosis="typo", edits=[Edit(path="pages.py", old="start = page*per_page", new="x")])
    llm = FakeLLM(review=flag_changed_line, fixes=[bad, RIGHT, RIGHT])
    g = build(case.root, llm, model="fake", checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t"}}
    await g.ainvoke({"base": case.fix}, cfg)
    v = (await g.aget_state(cfg)).interrupts[0].value
    assert "+    start = (page - 1) * per_page" in v["patch"]  # the retry fixed the edit
    assert "<your_edits_did_not_apply>" in llm.prompts[-1][1]

    await g.ainvoke(Command(resume={"approve": False, "feedback": "keep it on one line"}), cfg)
    assert "keep it on one line" in llm.prompts[-1][1]
    assert (await g.aget_state(cfg)).values["attempts"] == 2
