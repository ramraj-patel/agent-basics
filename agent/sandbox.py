"""Command sandbox: run each shell command in its own locked-down container.

The container sees only the run's workspace. It gets no host environment
variables, no network and no extra privileges, and it is removed when the command
ends, which also stops anything the command left running. There is no fallback to
the host: without Docker, commands do not run.

Learning path: Stage 9 (docs/LEARNING_PATH.md).
"""

import logging
import os
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from agent.workspace import unlock_folders

logger = logging.getLogger(__name__)

IMAGE = "python:3.11-slim"
WORKDIR = "/workspace"
MAX_CAPTURE_BYTES = 1_000_000
MAX_WORKSPACE_BYTES = 500_000_000
_DOCKER_TIMEOUT_S = 20
# Extra time for Docker to start and remove a container around the command.
_DOCKER_GRACE_S = 15.0
_CHECK_EVERY_S = 0.5
# Exit code of ``docker run`` when Docker itself failed, not the command.
_DOCKER_FAILED = 125
_KILLED = 137

# Runs inside the container, so the time limit holds even if the agent dies. The
# command's stderr joins its stdout here, leaving Docker's stderr for Docker.
_RUN_WITH_LIMIT = 'exec timeout -s KILL "$0" bash -c "$1" 2>&1'

# Docker copies proxy settings from its config, passwords included, unless overridden.
_NO_PROXY_SETTINGS = tuple(
    f"--env={name}="
    for kind in ("HTTP", "HTTPS", "FTP", "NO", "ALL")
    for name in (f"{kind}_PROXY", f"{kind.lower()}_proxy")
)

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


def docker_command(root: Path, command: str, name: str, timeout: float) -> list[str]:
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
        *_NO_PROXY_SETTINGS,
        f"--mount=type=bind,source={root.resolve()},target={WORKDIR}",
        f"--workdir={WORKDIR}",
        IMAGE,
        "sh",
        "-c",
        _RUN_WITH_LIMIT,
        str(timeout),
        command,
    ]


def run_command(root: Path, command: str, timeout: float) -> CommandResult:
    """Run ``command`` in a new container with ``root`` as its only host folder.

    The command is stopped when it runs past ``timeout``, prints more than
    ``MAX_CAPTURE_BYTES`` or grows the workspace past ``MAX_WORKSPACE_BYTES``.
    """
    unlock_folders(root)
    name = f"agent-basic-{uuid.uuid4().hex}"
    started = time.monotonic()
    with (
        tempfile.TemporaryFile() as docker_errors,
        subprocess.Popen(
            docker_command(root, command, name, timeout),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=docker_errors,
        ) as process,
    ):
        watcher = _Watcher(process, name, root, started + timeout + _DOCKER_GRACE_S)
        watcher.start()
        try:
            data = _read_output(process, name)
            exit_code = process.wait()
        except BaseException:
            process.kill()
            _remove(name)
            raise
        finally:
            watcher.finish()
        elapsed = time.monotonic() - started
        docker_errors.seek(0)
        errors = docker_errors.read().decode(errors="replace").strip()

    if watcher.is_docker_stuck:
        _remove(name)
        raise SandboxUnavailableError("Docker stopped responding.")
    if exit_code == _DOCKER_FAILED and errors:
        logger.error("[TOOL_RESPONSE] sandbox failed: %s", errors)
        raise SandboxUnavailableError("The sandbox could not run the command.")

    output = data[:MAX_CAPTURE_BYTES].decode(errors="replace")
    if len(data) > MAX_CAPTURE_BYTES:
        output += (
            f"\n[output cut at {MAX_CAPTURE_BYTES} bytes; the command may have been "
            "stopped before it finished]"
        )
    if watcher.stop_reason:
        output += f"\n[stopped: {watcher.stop_reason}]"
    timed_out = exit_code == _KILLED and elapsed >= timeout and not watcher.stop_reason
    return CommandResult(output, exit_code, timed_out)


def _read_output(process: subprocess.Popen[bytes], name: str) -> bytes:
    """Read what the command prints; past the limit, stop it and drop the rest."""
    assert process.stdout is not None
    data: bytes = process.stdout.read(MAX_CAPTURE_BYTES + 1)
    if len(data) > MAX_CAPTURE_BYTES:
        _remove(name)
        while process.stdout.read(65_536):
            pass
    return data


class _Watcher(threading.Thread):
    """Stops a command that fills the disk, and gives up on a stuck Docker."""

    def __init__(
        self,
        process: subprocess.Popen[bytes],
        name: str,
        root: Path,
        deadline: float,
    ) -> None:
        super().__init__(daemon=True)
        self._process = process
        self._name = name
        self._root = root
        self._deadline = deadline
        # A workspace that is already full must still allow a command to clean it up.
        self._limit = max(MAX_WORKSPACE_BYTES, _folder_bytes(root))
        self._finished = threading.Event()
        self.is_docker_stuck = False
        self.stop_reason = ""

    def finish(self) -> None:
        """Stop watching."""
        self._finished.set()
        self.join()

    def run(self) -> None:
        """Check at intervals until the command ends."""
        while not self._finished.wait(_CHECK_EVERY_S):
            if time.monotonic() > self._deadline:
                self.is_docker_stuck = True
                self._process.kill()
                return
            self.stop_reason = self.stop_reason or self._disk_problem()
            if self.stop_reason:
                _remove(self._name)

    def _disk_problem(self) -> str:
        try:
            if _folder_bytes(self._root) > self._limit:
                return f"the workspace is full (limit {self._limit} bytes)"
        except PermissionError:
            return "a folder in the workspace is locked, so it cannot be measured"
        return ""


def _folder_bytes(root: Path) -> int:
    """Return the disk space used under ``root``, not following links."""
    total = 0
    pending = [root]
    while pending:
        try:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(Path(entry.path))
                    total += entry.stat(follow_symlinks=False).st_blocks * 512
        except (FileNotFoundError, NotADirectoryError):
            continue  # changed by the command while being measured
    return total


def _remove(name: str) -> None:
    """Stop and remove a container and everything in it; it may already be gone."""
    try:
        _docker("rm", "--force", name)
    except SandboxUnavailableError as exc:
        logger.warning("[TOOL_RESPONSE] could not remove container %s: %s", name, exc)
