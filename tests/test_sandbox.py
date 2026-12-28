"""Sandbox tests that need no Docker: how it is called, and refusing to run."""

import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

import main
import server
from agent import loop, sandbox, service, tools
from agent.events import Event, RunEnd, ToolEnd
from agent.sandbox import SandboxUnavailableError
from agent.tools import MAX_FILE_BYTES, build_tools
from evals import run_level1


def _docker_says(monkeypatch: pytest.MonkeyPatch, *codes: int) -> list[tuple[str, ...]]:
    """Script the exit codes of Docker management commands."""
    calls: list[tuple[str, ...]] = []
    remaining = list(codes)

    def docker(*args: str) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(args, remaining.pop(0), "", "")

    monkeypatch.setattr(sandbox, "_docker", docker)
    return calls


def test_container_gets_only_the_workspace_and_no_privileges(tmp_path: Path) -> None:
    call = sandbox.docker_command(tmp_path, "echo hi", "n", 30)
    options, command = call[: call.index(sandbox.IMAGE)], call[-2:]

    assert command == ["30", "echo hi"]
    mounts = [o for o in options if o.startswith(("--mount", "--volume", "-v"))]
    assert mounts == [
        f"--mount=type=bind,source={tmp_path.resolve()},target=/workspace"
    ]
    env = [o for o in options if o.startswith(("--env", "-e"))]
    assert "--env=HOME=/tmp" in env
    assert all(o.endswith(("HOME=/tmp", "_PROXY=", "_proxy=")) for o in env)
    assert f"--user={os.getuid()}:{os.getgid()}" in options
    assert {
        "--rm",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--memory=512m",
        "--cpus=1",
        "--tmpfs=/tmp:size=64m",
        "--ulimit=fsize=100000000",
        "--pids-limit=128",
        "--pull=never",
    } <= set(options)


def test_available_when_docker_and_the_image_are_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _docker_says(monkeypatch, 0, 0)
    sandbox.ensure_available()


@pytest.mark.parametrize(
    ("codes", "message"), [((1,), "not running"), ((0, 1), "docker pull")]
)
def test_unavailable_says_how_to_fix_it(
    monkeypatch: pytest.MonkeyPatch, codes: tuple[int, ...], message: str
) -> None:
    _docker_says(monkeypatch, *codes)
    with pytest.raises(SandboxUnavailableError, match=message):
        sandbox.ensure_available()


def test_missing_docker_program_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(SandboxUnavailableError, match="not installed"):
        sandbox.ensure_available()


@pytest.fixture
def no_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the sandbox unavailable, and any model call a test failure."""

    def unavailable() -> None:
        raise SandboxUnavailableError("Docker is not running.")

    def model(**_kwargs: Any) -> Any:
        pytest.fail("the model was called without a sandbox")

    monkeypatch.setattr(service, "ensure_available", unavailable)
    monkeypatch.setattr(loop, "completion", model)


@pytest.mark.usefixtures("no_docker")
def test_no_sandbox_means_no_run_over_http(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(server, "SESSIONS_DIR", tmp_path)
    with TestClient(server.app, base_url="http://localhost") as client:
        response = client.post("/chat", json={"prompt": "x"})
        text = client.post("/chat/stream", json={"prompt": "x"}).text
    assert (response.status_code, response.json()["detail"]) == (
        503,
        "Docker is not running.",
    )
    assert "event: error" in text
    assert "Docker is not running." in text


@pytest.mark.usefixtures("no_docker")
def test_no_sandbox_means_no_run_from_the_command_line(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("sys.argv", ["main.py", "x"])
    with pytest.raises(SystemExit) as caught:
        main.main()
    assert caught.value.code == 1
    assert "Docker is not running." in caplog.text


def test_named_pipe_cannot_block_the_file_tools(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "pipe")
    tools = build_tools(tmp_path)
    assert "not a regular file" in tools["read"].run(path="pipe")
    assert "not a regular file" in tools["write"].run(path="pipe", content="x")
    assert "not a regular file" in tools["edit"].run(path="pipe", old="a", new="b")


def test_file_tools_accept_the_path_commands_see(tmp_path: Path) -> None:
    tools = build_tools(tmp_path)
    tools["write"].run(path="/workspace/a.txt", content="hi")
    assert (tmp_path / "a.txt").read_text() == "hi"
    assert tools["read"].run(path="/workspace/../etc/passwd").startswith("error:")


def _fake_docker(monkeypatch: pytest.MonkeyPatch, folder: Path, script: str) -> None:
    """Put a stand-in ``docker`` program first on the PATH."""
    folder.mkdir()
    program = folder / "docker"
    program.write_text(f"#!/bin/sh\n{script}\n")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}:{os.environ['PATH']}")


def test_docker_that_stops_responding_cannot_hang_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script = '[ "$1" = run ] && exec sleep 20; exit 1'
    _fake_docker(monkeypatch, tmp_path / "bin", script)
    monkeypatch.setattr(sandbox, "_DOCKER_GRACE_S", 0.5, raising=False)

    started = time.monotonic()
    with pytest.raises(SandboxUnavailableError, match="stopped responding"):
        sandbox.run_command(tmp_path, "true", 0.5)
    assert time.monotonic() - started < 10


def test_docker_failure_after_output_is_not_command_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script = "echo partial; echo 'daemon went away' >&2; exit 125"
    _fake_docker(monkeypatch, tmp_path / "bin", script)
    with pytest.raises(SandboxUnavailableError, match="could not run"):
        sandbox.run_command(tmp_path, "true", 5)


@pytest.mark.parametrize("name", ["read", "edit"])
def test_huge_file_is_refused_before_it_is_loaded(tmp_path: Path, name: str) -> None:
    with (tmp_path / "big").open("wb") as file:
        file.truncate(MAX_FILE_BYTES + 1)
    args = {"path": "big"} if name == "read" else {"path": "big", "old": "a", "new": ""}
    assert "too large" in build_tools(tmp_path)[name].run(**args)


def test_docker_that_does_not_answer_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_docker(monkeypatch, tmp_path / "bin", "exec sleep 20")
    monkeypatch.setattr(sandbox, "_DOCKER_TIMEOUT_S", 0.3)
    with pytest.raises(SandboxUnavailableError, match="not responding"):
        sandbox.ensure_available()


def test_evals_do_not_start_without_a_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable() -> None:
        raise SandboxUnavailableError("Docker is not running.")

    def load() -> Any:
        pytest.fail("the evals started without a sandbox")

    monkeypatch.setattr(run_level1, "ensure_available", unavailable)
    monkeypatch.setattr(run_level1, "load_dataset", load)
    with pytest.raises(SandboxUnavailableError):
        run_level1.main()


def test_losing_the_sandbox_ends_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def lost(*_args: Any) -> Any:
        raise SandboxUnavailableError("Docker stopped responding.")

    def completion(**_kwargs: Any) -> Any:
        function = SimpleNamespace(name="bash", arguments='{"command": "ls"}')
        message = SimpleNamespace(
            content=None,
            tool_calls=[SimpleNamespace(id="c1", function=function)],
            model_dump=lambda: {"role": "assistant", "content": None},
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    monkeypatch.setattr(tools, "run_command", lost)
    monkeypatch.setattr(loop, "completion", completion)
    events: list[Event] = []
    with pytest.raises(SandboxUnavailableError):
        loop.run_agent("x", tools=build_tools(tmp_path), on_event=events.append)

    assert [e.is_error for e in events if isinstance(e, ToolEnd)] == [True]
    assert [e.stop_reason for e in events if isinstance(e, RunEnd)] == ["error"]


def test_timeout_message_keeps_what_was_printed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result = sandbox.CommandResult("half done", 137, timed_out=True)
    monkeypatch.setattr(tools, "run_command", lambda *_args: result)
    output = build_tools(tmp_path)["bash"].run(command="x")
    assert output == "error: command timed out after 30s\nhalf done"
