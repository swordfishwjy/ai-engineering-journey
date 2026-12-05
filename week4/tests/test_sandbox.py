"""Real Docker, no LLM. Skipped when Docker isn't running. ~1 s per container."""

import asyncio
import shutil
import subprocess

import pytest

from reviewer.sandbox import PROBE, _exec, ensure_image, run_in_sandbox

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(
        not shutil.which("docker") or subprocess.run(["docker", "info"], capture_output=True, check=False).returncode,
        reason="Docker is not running",
    ),
]


@pytest.fixture(scope="module")
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module")
async def image():
    await ensure_image()


async def test_probe_everything_blocked(image, tmp_path):
    (tmp_path / "probe.py").write_text(PROBE)
    r = await run_in_sandbox(tmp_path, ["python", "probe.py"])
    assert r.ok
    assert "ESCAPED" not in r.output
    assert r.output.count("blocked") == 4
    assert "uid=0 " not in r.output


async def test_writable_mount_is_opt_in(image, tmp_path):
    r = await run_in_sandbox(tmp_path, ["python", "-c", "open('/work/out.txt', 'w').write('hi')"], writable=True)
    assert r.ok
    assert (tmp_path / "out.txt").read_text() == "hi"


async def test_exit_code_and_output_tail(image, tmp_path):
    r = await run_in_sandbox(tmp_path, ["python", "-c", "print('x' * 10_000); raise SystemExit('boom')"])
    assert (r.exit_code, r.ok) == (1, False)
    assert r.output.rstrip().endswith("boom")
    assert len(r.output) <= 4000  # only the tail goes back to the LLM


async def test_timeout_kills_the_container(image, tmp_path):
    r = await run_in_sandbox(tmp_path, ["python", "-c", "while True: pass"], timeout=2)
    assert r.timed_out
    await asyncio.sleep(0.5)  # `--rm` cleanup is asynchronous
    _, left = await _exec("docker", "ps", "-aq", "--filter", "name=sbx-")
    assert left.split() == []


async def test_fork_bomb_is_contained(image, tmp_path):
    bomb = "import os\nwhile True:\n    try: os.fork()\n    except OSError: pass\n"
    (tmp_path / "bomb.py").write_text(bomb)
    r = await run_in_sandbox(tmp_path, ["python", "bomb.py"], timeout=3)
    assert r.timed_out  # --pids-limit caps it; the timeout + docker kill ends it; the host stays fine
