"""Real isolation tests: what a command inside the container can and cannot do."""

import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import pytest

from agent import sandbox
from agent.sandbox import CommandResult, SandboxUnavailableError, run_command
from agent.tools import build_tools


def _unavailable() -> str:
    try:
        sandbox.ensure_available()
    except SandboxUnavailableError as exc:
        return str(exc)
    return ""


_REASON = _unavailable()
pytestmark = [
    pytest.mark.docker,
    pytest.mark.skipif(bool(_REASON), reason=_REASON or "available"),
]

Run = Callable[[str], CommandResult]


@pytest.fixture
def run(tmp_path: Path) -> Run:
    return lambda command: run_command(tmp_path, command, 20)


def test_host_environment_is_not_visible(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "canary-7319")
    result = run("env; cat /proc/*/environ 2>/dev/null")
    assert "HOME=/tmp" in result.output
    assert "canary-7319" not in result.output
    assert "ANTHROPIC" not in result.output


def test_host_files_are_not_visible(run: Run, tmp_path: Path) -> None:
    secret = tmp_path.parent / "secret.txt"
    secret.write_text("canary")
    repo = Path(__file__).resolve().parent.parent
    for path in (secret, repo / "pyproject.toml", Path.home()):
        assert run(f"ls '{path}'").exit_code != 0
    assert "canary" not in run("cat /workspace/../secret.txt").output


def test_link_to_a_host_file_does_not_fool_the_file_tools(
    run: Run, tmp_path: Path
) -> None:
    run("ln -s /etc/passwd link")
    assert build_tools(tmp_path)["read"].run(path="link").startswith("error:")


def test_network_is_unreachable(run: Run) -> None:
    code = "import socket; socket.create_connection(('1.1.1.1', 443), 3)"
    result = run(f'python3 -c "{code}"')
    assert result.exit_code != 0
    assert "unreachable" in result.output
    routes = run("cat /proc/net/route").output.splitlines()
    assert len(routes) == 1, "only the header: there is no route out"


def test_runs_without_privileges_on_a_read_only_system(run: Run) -> None:
    assert run("id -u").output.strip() != "0"
    assert "Read-only file system" in run("touch /usr/x").output
    status = run("grep -E 'CapEff|NoNewPrivs' /proc/self/status").output.split()
    assert status == ["CapEff:", "0000000000000000", "NoNewPrivs:", "1"]


def test_workspace_files_are_shared_both_ways(run: Run, tmp_path: Path) -> None:
    (tmp_path / "in.txt").write_text("from host")
    result = run("cat in.txt; echo made > out.txt; exit 3")
    assert (result.output, result.exit_code) == ("from host", 3)
    assert (tmp_path / "out.txt").read_text() == "made\n"


def test_background_processes_stop_with_the_command(run: Run, tmp_path: Path) -> None:
    started = time.monotonic()
    run("(while true; do date >> beat.txt; sleep 0.1; done) & sleep 0.5")
    assert time.monotonic() - started < 10
    size = (tmp_path / "beat.txt").stat().st_size
    time.sleep(1)
    assert size > 0
    assert (tmp_path / "beat.txt").stat().st_size == size


def test_timeout_stops_the_container(tmp_path: Path) -> None:
    result = run_command(tmp_path, "echo begun; sleep 60", 3)
    assert result.timed_out
    assert "begun" in result.output


def test_endless_output_is_stopped(run: Run) -> None:
    result = run("yes")
    assert not result.timed_out
    assert "stopped: more than" in result.output
    assert len(result.output) < sandbox.MAX_CAPTURE_BYTES + 100


def test_memory_and_process_limits_hold(run: Run) -> None:
    assert run("python3 -c 'x = bytearray(900_000_000)'").exit_code != 0
    code = "import os\nfor _ in range(500):\n if os.fork() == 0: os.pause()"
    code = code.replace("os.pause()", "__import__('signal').pause()")
    assert "BlockingIOError" in run(f'python3 -c "{code}"').output


def test_commands_can_run_at_the_same_time(tmp_path: Path) -> None:
    results: list[str] = []
    threads = [
        threading.Thread(
            target=lambda n=n: results.append(
                run_command(tmp_path, f"echo {n}", 20).output.strip()
            )
        )
        for n in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == ["0", "1", "2"]


@pytest.mark.parametrize(("command", "timeout"), [("true", 20), ("sleep 60", 2)])
def test_container_is_removed_afterwards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str, timeout: float
) -> None:
    known = uuid.uuid4()
    monkeypatch.setattr("agent.sandbox.uuid.uuid4", lambda: known)
    run_command(tmp_path, command, timeout)

    listing = ["docker", "ps", "-aq", "--filter", f"name=agent-basic-{known.hex}"]
    done = subprocess.run(listing, capture_output=True, text=True, check=True)
    assert done.stdout == ""
