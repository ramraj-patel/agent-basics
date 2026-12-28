"""Command sandbox: run each shell command in its own locked-down container.

The container sees only the run's workspace. It gets no host environment
variables, no network and no extra privileges, and it is removed when the command
ends, which also stops anything the command left running. There is no fallback to
the host: without Docker, commands do not run.
"""

import logging
import os
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

IMAGE = "python:3.11-slim"
WORKDIR = "/workspace"
MAX_CAPTURE_BYTES = 1_000_000
_DOCKER_TIMEOUT_S = 20
_KILL_RETRY_S = 0.2
# Exit code of ``docker run`` when Docker itself failed, not the command.
_DOCKER_FAILED = 125

_LIMITS = (
    "--network=none",
    "--read-only",
    "--tmpfs=/tmp:size=64m",
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges",
    "--memory=512m",
    "--memory-swap=512m",
    "--cpus=1",
    "--pids-limit=128",
    "--ulimit=fsize=100000000",
)


class SandboxUnavailableError(Exception):
    """The sandbox cannot run commands; the message is safe to show to a user."""


@dataclass(frozen=True)
class CommandResult:
    """What a command printed (stdout and stderr together) and how it ended."""

    output: str
    exit_code: int
    timed_out: bool = False


def _docker(*args: str) -> subprocess.CompletedProcess[str]:
    """Run a short Docker management command."""
    try:
        return subprocess.run(
            ["docker", *args],
            capture_output=True,
            text=True,
            timeout=_DOCKER_TIMEOUT_S,
        )
    except FileNotFoundError as exc:
        raise SandboxUnavailableError(
            "Docker is not installed. The agent runs commands only in a container."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise SandboxUnavailableError("Docker is not responding.") from exc


def ensure_available() -> None:
    """Raise :class:`SandboxUnavailableError` unless commands can be sandboxed."""
    if _docker("version", "--format", "{{.Server.Version}}").returncode != 0:
        raise SandboxUnavailableError(
            "Docker is not running. Start it and try again: the agent runs commands "
            "only in a container."
        )
    if _docker("image", "inspect", IMAGE).returncode != 0:
        raise SandboxUnavailableError(
            f"The sandbox image is missing. Run: docker pull {IMAGE}"
        )


def docker_command(root: Path, command: str, name: str) -> list[str]:
    """Build the ``docker run`` call for one command."""
    return [
        "docker",
        "run",
        "--rm",
        "--init",
        "--pull=never",
        f"--name={name}",
        *_LIMITS,
        f"--user={os.getuid()}:{os.getgid()}",
        "--env=HOME=/tmp",
        f"--mount=type=bind,source={root.resolve()},target={WORKDIR}",
        f"--workdir={WORKDIR}",
        IMAGE,
        "sh",
        "-c",
        command,
    ]


def run_command(root: Path, command: str, timeout: float) -> CommandResult:
    """Run ``command`` in a new container with ``root`` as its only host folder.

    The container is killed when the timeout passes or the output grows past
    ``MAX_CAPTURE_BYTES``, so neither can exhaust the host.
    """
    name = f"agent-basic-{uuid.uuid4().hex}"
    timed_out = threading.Event()

    def stop() -> None:
        timed_out.set()
        # Retry: the container may not exist yet if Docker is slow to start it.
        while process.poll() is None:
            _kill(name)
            time.sleep(_KILL_RETRY_S)

    with subprocess.Popen(
        docker_command(root, command, name),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as process:
        timer = threading.Timer(timeout, stop)
        timer.start()
        try:
            assert process.stdout is not None
            data = process.stdout.read(MAX_CAPTURE_BYTES + 1)
            if len(data) > MAX_CAPTURE_BYTES:
                _kill(name)
                while process.stdout.read(65_536):
                    pass  # discard what was printed before the kill took effect
            exit_code = process.wait()
        finally:
            timer.cancel()
            if process.poll() is None:
                _kill(name)

    output = data[:MAX_CAPTURE_BYTES].decode(errors="replace")
    if len(data) > MAX_CAPTURE_BYTES:
        output += f"\n[stopped: more than {MAX_CAPTURE_BYTES} bytes of output]"
    if exit_code == _DOCKER_FAILED and output.startswith("docker:"):
        logger.error("[TOOL_RESPONSE] sandbox failed: %s", output)
        raise SandboxUnavailableError("The sandbox could not start the command.")
    return CommandResult(output, exit_code, timed_out.is_set())


def _kill(name: str) -> None:
    """Kill a container and everything in it; it may already be gone."""
    try:
        _docker("kill", name)
    except SandboxUnavailableError as exc:
        logger.warning("[TOOL_RESPONSE] could not stop container %s: %s", name, exc)
