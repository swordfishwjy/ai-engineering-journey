"""Ex2a: run untrusted code (LLM-written, or the PR under review) in a locked-down container.

    uv run python -m reviewer.sandbox      # $0: try to escape, see each attempt blocked

Two phases (never mix them):
    1. setup   network ON,  trusted inputs only    ensure_image(): pytest baked into an image
    2. run     network OFF, untrusted code         run_in_sandbox(): one throwaway container per call

    host ── docker run ──→ ┌ container (shares the host/VM KERNEL: not a hard security boundary) ┐
                           │ no network · read-only / · /work = your dir (ro by default)         │
                           │ non-root · no capabilities · 512 MB · 1 CPU · 256 pids · timeout    │
                           └──────────────────────────────────────────────────────────────────────┘
"""

import asyncio
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

IMAGE = "reviewer-sandbox:py3.13"
DOCKERFILE_DIR = Path(__file__).parents[2] / "sandbox"
OUTPUT_TAIL = 4000  # chars: the output goes back into an LLM prompt; the end of a traceback is the signal


@dataclass
class Run:
    exit_code: int
    output: str  # stdout+stderr, TAIL only
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


async def _exec(*args: str) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    out, _ = await proc.communicate()
    return proc.returncode, out.decode(errors="replace")


async def ensure_image() -> None:
    """Phase 1. Docker's layer cache makes this ~instant after the first build."""
    code, _ = await _exec("docker", "image", "inspect", IMAGE)
    if code:
        code, out = await _exec("docker", "build", "-q", "-t", IMAGE, str(DOCKERFILE_DIR))
        if code:
            raise RuntimeError(f"docker build failed:\n{out[-2000:]}")


async def run_in_sandbox(
    workdir: Path, cmd: list[str], *, timeout: float = 60.0, writable: bool = False, image: str = IMAGE
) -> Run:
    """Phase 2. `writable=False` mounts /work read-only: the code under test can't rewrite the tests
    (or anything else) to make itself pass."""
    name = f"sbx-{uuid.uuid4().hex[:8]}"
    args = [
        "docker", "run", "--rm", "--name", name,
        "--network", "none",  # no exfiltration, no downloads
        "--read-only", "--tmpfs", "/tmp:size=64m",  # root fs read-only; only /tmp is scratch
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--user", f"{os.getuid()}:{os.getgid()}",  # non-root; on Linux, files in /work stay yours
        "--memory", "512m", "--cpus", "1", "--pids-limit", "256",  # no fork bomb, no OOM of the Docker VM
        "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONUNBUFFERED=1", "-e", "HOME=/tmp",
        "-v", f"{workdir.resolve()}:/work:{'rw' if writable else 'ro'}", "-w", "/work",
        # Merge stderr into stdout INSIDE the container: docker forwards them as two streams, so merging
        # on the host can put a traceback before the prints that preceded it (a real flaky test here).
        image, "sh", "-c", 'exec "$@" 2>&1', "sh", *cmd,
    ]  # fmt: skip
    proc = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout)
    except TimeoutError:
        # Killing the `docker` CLI process does NOT stop the container. Kill the container by name.
        await _exec("docker", "kill", name)
        await proc.wait()
        return Run(-1, f"timed out after {timeout}s", timed_out=True)
    return Run(proc.returncode, out.decode(errors="replace")[-OUTPUT_TAIL:])


async def pytest_in_sandbox(workdir: Path, timeout: float = 60.0) -> Run:
    # -p no:cacheprovider: /work is read-only, so pytest must not try to write .pytest_cache
    return await run_in_sandbox(
        workdir, ["python", "-m", "pytest", "-q", "--tb=short", "--no-header", "-p", "no:cacheprovider"], timeout=timeout
    )


PROBE = """
import os, socket
def attempt(what, fn):
    try: fn(); print(f"ESCAPED  {what}")
    except Exception as e: print(f"blocked  {what}: {type(e).__name__}")
attempt("network: connect to pypi.org:443", lambda: socket.create_connection(("pypi.org", 443), timeout=3))
attempt("write the root filesystem /etc/x", lambda: open("/etc/x", "w"))
attempt("write the mounted repo /work/x", lambda: open("/work/x", "w"))
attempt("read the host's ~/.ssh", lambda: os.listdir(os.path.expanduser("~/.ssh")))
print(f"uid={os.getuid()} (0 would be root); /tmp writable={os.access('/tmp', os.W_OK)}")
"""


async def probe() -> None:
    await ensure_image()
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "probe.py").write_text(PROBE)
        print((await run_in_sandbox(Path(d), ["python", "probe.py"])).output)
        r = await run_in_sandbox(Path(d), ["python", "-c", "while True: pass"], timeout=3)
        print(f"infinite loop, timeout=3 → {r}")
        _, left = await _exec("docker", "ps", "-aq", "--filter", "name=sbx-")
        print(f"sandbox containers left running: {len(left.split())}")


if __name__ == "__main__":
    asyncio.run(probe())
