"""Real isolation tests: what a command inside the container can and cannot do."""

import json
import signal
import subprocess
import sys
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
    assert "output cut at" in result.output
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


def test_container_stops_even_if_the_agent_is_killed(tmp_path: Path) -> None:
    code = (
        "import sys; from pathlib import Path; from agent.sandbox import run_command; "
        "run_command(Path(sys.argv[1]), sys.argv[2], 3)"
    )
    beat = "while true; do date >> beat.txt; sleep 0.1; done"
    agent = subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path), beat],
        cwd=Path(__file__).resolve().parent.parent,
    )
    while not (tmp_path / "beat.txt").exists():
        assert agent.poll() is None
        time.sleep(0.05)
    agent.send_signal(signal.SIGKILL)
    agent.wait()

    time.sleep(5)
    size = (tmp_path / "beat.txt").stat().st_size
    time.sleep(1)
    assert (tmp_path / "beat.txt").stat().st_size == size


def test_time_limit_covers_the_command_not_docker(tmp_path: Path) -> None:
    result = run_command(tmp_path, "sleep 1.8; echo done", 2)
    assert (result.output, result.exit_code, result.timed_out) == ("done\n", 0, False)


def test_command_cannot_pass_for_a_docker_failure(run: Run) -> None:
    result = run("echo docker: hi; exit 125")
    assert (result.output, result.exit_code) == ("docker: hi\n", 125)


def test_errors_and_output_keep_their_order(run: Run) -> None:
    assert run("echo a; echo b >&2; echo c").output == "a\nb\nc\n"


def test_docker_proxy_settings_are_not_visible(
    run: Run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "config"
    config.mkdir()
    proxy = "http://user:canary-5521@proxy.invalid:3128"
    kinds = ("httpProxy", "httpsProxy", "ftpProxy", "noProxy", "allProxy")
    settings = {"proxies": {"default": dict.fromkeys(kinds, proxy)}}
    (config / "config.json").write_text(json.dumps(settings))
    monkeypatch.setenv("DOCKER_CONFIG", str(config))
    assert "canary-5521" not in run("env").output


def test_filling_the_workspace_stops_the_command(
    run: Run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandbox, "MAX_WORKSPACE_BYTES", 5_000_000, raising=False)
    fill = "for i in 1 2 3; do head -c 3000000 /dev/zero > f$i; done; sleep 15"
    result = run(fill)
    assert "workspace is full" in result.output
    assert not result.timed_out
    assert run("rm f1 f2 f3; echo freed").output == "freed\n"
    assert list(tmp_path.iterdir()) == []


def test_hiding_files_in_a_locked_folder_does_not_avoid_the_limit(run: Run) -> None:
    result = run("mkdir d && echo x > d/f && chmod 000 d && sleep 15")
    assert "cannot be measured" in result.output
    assert run("cat d/f").output == "x\n"


def test_bash_tool_runs_in_the_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "canary-7319")
    output = build_tools(tmp_path)["bash"].run(
        command="pwd; env; [[ a == a ]] && echo ok"
    )
    assert output.startswith("/workspace\n")
    assert output.endswith("ok\n")
    assert "canary-7319" not in output
