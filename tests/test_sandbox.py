"""Sandbox tests that need no Docker: how it is called, and refusing to run."""

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import main
import server
from agent import loop, sandbox, service
from agent.sandbox import SandboxUnavailableError
from agent.tools import build_tools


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
    call = sandbox.docker_command(tmp_path, "echo hi", "n")
    options, command = call[: call.index(sandbox.IMAGE)], call[-3:]

    assert command == ["sh", "-c", "echo hi"]
    mounts = [o for o in options if o.startswith(("--mount", "--volume", "-v"))]
    assert mounts == [
        f"--mount=type=bind,source={tmp_path.resolve()},target=/workspace"
    ]
    assert [o for o in options if o.startswith(("--env", "-e"))] == ["--env=HOME=/tmp"]
    assert f"--user={os.getuid()}:{os.getgid()}" in options
    assert {
        "--rm",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--memory=512m",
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
    client = TestClient(server.app, base_url="http://localhost")

    response = client.post("/chat", json={"prompt": "x"})
    assert (response.status_code, response.json()["detail"]) == (
        503,
        "Docker is not running.",
    )
    text = client.post("/chat/stream", json={"prompt": "x"}).text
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
