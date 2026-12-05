"""Step 0 ($0): the server through a real MCP client. In memory (no subprocess) + one stdio smoke test."""

import json
import subprocess

import pytest
from mcp import Client

from reviewer.bridge import server_params
from reviewer.mcp_server import make_server, ranges

pytestmark = pytest.mark.anyio

APP = "class Greeter:\n    def hello(self):\n        return 'hi'\n\n\ndef untouched():\n    return 1\n"


@pytest.fixture
def repo(tmp_path):
    """tmp/repo: one commit, then line 3 (inside Greeter.hello) edited. tmp/secret.txt sits OUTSIDE it."""
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)

    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=root, check=True, capture_output=True)

    git("init", "-q")
    (root / "pkg" / "app.py").write_text(APP)
    git("add", ".")
    git("commit", "-qm", "init")
    (root / "pkg" / "app.py").write_text(APP.replace("'hi'", "'hello'"))
    (tmp_path / "secret.txt").write_text("TOP SECRET")
    return root


@pytest.fixture
async def client(repo):
    async with Client(make_server(repo)) as c:  # in-memory transport: same protocol, no process
        yield c


async def test_lists_all_three_primitives(client):
    tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {"git_diff", "changed_functions"}
    assert tools["git_diff"].input_schema["properties"]["base"] == {"default": "HEAD", "title": "Base", "type": "string"}
    assert tools["git_diff"].annotations.read_only_hint is True
    assert [t.uri_template for t in (await client.list_resource_templates()).resource_templates] == ["repo://file/{+path}"]
    assert [p.name for p in (await client.list_prompts()).prompts] == ["review_diff"]


async def test_git_diff(client):
    r = await client.call_tool("git_diff", {"base": "HEAD"})
    assert not r.is_error
    assert "+        return 'hello'" in r.content[0].text


async def test_changed_functions_maps_lines_to_the_innermost_function(client):
    r = await client.call_tool("changed_functions", {"base": "HEAD", "include_source": True})
    [fn] = r.structured_content["functions"]
    assert (fn["file"], fn["name"], fn["start"], fn["end"], fn["changed"]) == ("pkg/app.py", "Greeter.hello", 2, 3, "3")
    assert "return 'hello'" in fn["source"]
    assert len(r.content) == 1  # one text block (a list return would be one block per item)


@pytest.mark.parametrize(
    ("base", "error"),
    [("--output=/tmp/pwned", "not an option"), ("no-such-commit", "bad revision"), (5, "valid string")],
)
async def test_bad_arguments_are_results_not_exceptions(client, base, error):
    r = await client.call_tool("git_diff", {"base": base})  # no try/except: the model sees the error and can retry
    assert r.is_error
    assert error in r.content[0].text


async def test_resource_reads_nested_paths(client):
    r = await client.read_resource("repo://file/pkg/app.py")  # needs {+path}: plain {path} stops at "/"
    assert "class Greeter" in r.contents[0].text


@pytest.mark.parametrize("uri", ["repo://file/../secret.txt", "repo://file/leak.txt"])
async def test_resource_cannot_escape_the_repo(client, repo, uri):
    (repo / "leak.txt").symlink_to(repo.parent / "secret.txt")  # "leak.txt" looks innocent; resolve() exposes it
    with pytest.raises(Exception) as e:
        await client.read_resource(uri)
    assert "TOP SECRET" not in str(e.value)


async def test_prompt_renders(client):
    p = await client.get_prompt("review_diff", {"base": "HEAD~2"})
    assert "since HEAD~2" in p.messages[0].content.text


async def test_stdio_transport_end_to_end(repo):
    """The real thing a host does: spawn the process, talk JSON-RPC over its stdin/stdout.
    Fails if anything in the server prints to stdout."""
    async with Client(server_params(repo)) as c:
        r = await c.call_tool("changed_functions", {"base": "HEAD"})
    assert [f["name"] for f in r.structured_content["functions"]] == ["Greeter.hello"]


def test_ranges():
    assert ranges([3]) == "3"
    assert ranges([84, 85, 86, 90, 92, 93]) == "84-86,90,92-93"
    assert json.dumps(ranges([])) == '""'
