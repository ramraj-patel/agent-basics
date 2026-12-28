"""Test configuration: set MODEL, and run commands locally unless marked docker."""

import os
import subprocess
from pathlib import Path

import pytest

os.environ.setdefault("MODEL", "vertex_ai/gemini-2.5-flash")

from agent import sandbox, service, tools  # noqa: E402


def _run_locally(root: Path, command: str, timeout: float) -> sandbox.CommandResult:
    """Stand in for the container, so tests need no Docker."""
    try:
        done = subprocess.run(
            command,
            shell=True,
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return sandbox.CommandResult("", 137, timed_out=True)
    return sandbox.CommandResult(done.stdout, done.returncode)


@pytest.fixture(autouse=True)
def _fake_sandbox(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if request.node.get_closest_marker("docker") is None:
        monkeypatch.setattr(tools, "run_command", _run_locally)
        monkeypatch.setattr(service, "ensure_available", lambda: None)
