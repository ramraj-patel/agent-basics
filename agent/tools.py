"""Tools the agent can call: get_time plus workspace-bound bash/read/write/edit.

Learning path: Stage 1 (docs/LEARNING_PATH.md).
"""

import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel

from agent.safety import (
    BlockedCommandError,
    SafetyError,
    assert_safe_command,
    resolve_safe_path,
)
from agent.sandbox import WORKDIR, run_command

DEFAULT_BASH_TIMEOUT = 30
MAX_OUTPUT_CHARS = 30_000
MAX_FILE_BYTES = 10_000_000


_CUT_NOTICE = re.compile(
    r"\n\[\.\.\. (?P<count>\d{1,12}) characters omitted; request a smaller part "
    r"\.\.\.\]\n"
)


def cap_output(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Cut long tool output from the middle, stating how much was removed.

    If the part removed holds the notice of an earlier cut, its count is included.
    """
    if len(text) <= limit:
        return text
    half = limit // 2
    removed = text[half:-half]
    omitted = len(removed)
    for earlier in _CUT_NOTICE.finditer(removed):
        omitted += int(earlier["count"]) - len(earlier[0])
    notice = f"[... {omitted} characters omitted; request a smaller part ...]"
    return f"{text[:half]}\n{notice}\n{text[-half:]}"


class Tool:
    """A named callable the model can invoke with JSON arguments."""

    def __init__(
        self,
        name: str,
        description: str,
        args_model: type[BaseModel],
        func: Callable[..., str],
    ) -> None:
        self.name = name
        self.description = description
        self.args_model = args_model
        self.func = func

    @property
    def schema(self) -> dict[str, Any]:
        """OpenAI-style function-tool schema built from the pydantic args model."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }

    def run(self, **kwargs: Any) -> str:
        """Validate arguments against the args model, then execute the tool."""
        validated = self.args_model(**kwargs)
        return self.func(**validated.model_dump())


class GetTimeArgs(BaseModel):
    """No arguments; the tool returns the current UTC time."""


def _get_time() -> str:
    """Return the current UTC date and time as a human-readable string."""
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


get_time = Tool(
    name="get_time",
    description="Return the current date and time in UTC.",
    args_model=GetTimeArgs,
    func=_get_time,
)


def default_tools() -> dict[str, Tool]:
    """Return the minimal registry (get_time only, no workspace required)."""
    return {get_time.name: get_time}


class BashArgs(BaseModel):
    """A shell command to run inside the workspace."""

    command: str


class ReadArgs(BaseModel):
    """Path (relative to the workspace) of the file to read."""

    path: str


class WriteArgs(BaseModel):
    """Path (relative to the workspace) and the content to write."""

    path: str
    content: str


class EditArgs(BaseModel):
    """Replace the first occurrence of ``old`` with ``new`` in the file at ``path``."""

    path: str
    old: str
    new: str


def _make_bash(root: Path, timeout: int = DEFAULT_BASH_TIMEOUT) -> Callable[..., str]:
    def _bash(command: str) -> str:
        try:
            assert_safe_command(command)
        except BlockedCommandError as exc:
            return f"error: {exc}"
        result = run_command(root, command, timeout)
        if result.timed_out:
            return (
                f"error: command timed out after {timeout}s\n{result.output}".rstrip()
            )
        if not result.output:
            return f"(exit {result.exit_code}, no output)"
        if result.exit_code != 0:
            return f"{result.output.rstrip()}\n(exit {result.exit_code})"
        return result.output

    return _bash


def _resolve_file(root: Path, path: str) -> Path:
    """Resolve a tool's path to a regular (or new) file inside the workspace.

    Commands see the workspace as ``WORKDIR``, so that prefix is accepted. Anything
    but a regular file is refused: reading a named pipe would block forever.
    """
    if PurePosixPath(path).is_relative_to(WORKDIR):
        path = str(PurePosixPath(path).relative_to(WORKDIR))
    target = resolve_safe_path(root, path)
    if target.exists() and not target.is_file():
        raise SafetyError(f"{path!r} is not a regular file")
    return target


def _load_text(root: Path, path: str) -> str:
    """Read a workspace file, refusing one too large to hold in memory."""
    target = _resolve_file(root, path)
    if target.stat().st_size > MAX_FILE_BYTES:
        raise SafetyError(f"{path!r} is too large; use bash to work on part of it")
    return target.read_text()


def _make_read(root: Path) -> Callable[..., str]:
    def _read(path: str) -> str:
        try:
            return _load_text(root, path)
        except (SafetyError, OSError) as exc:
            return f"error: {exc}"

    return _read


def _make_write(root: Path) -> Callable[..., str]:
    def _write(path: str, content: str) -> str:
        try:
            target = _resolve_file(root, path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        except (SafetyError, OSError) as exc:
            return f"error: {exc}"
        return f"wrote {len(content)} bytes to {path}"

    return _write


def _make_edit(root: Path) -> Callable[..., str]:
    def _edit(path: str, old: str, new: str) -> str:
        try:
            target = _resolve_file(root, path)
            original = _load_text(root, path)
            if old not in original:
                return f"error: {old!r} not found in {path}"
            target.write_text(original.replace(old, new, 1))
        except (SafetyError, OSError) as exc:
            return f"error: {exc}"
        return f"edited {path}"

    return _edit


def build_tools(
    root: Path, bash_timeout: int = DEFAULT_BASH_TIMEOUT
) -> dict[str, Tool]:
    """Return the full tool registry bound to a workspace ``root``."""
    tools = [
        get_time,
        Tool(
            "bash",
            "Run a shell command in the workspace. It runs in a container with no "
            "network, and nothing it starts keeps running afterwards.",
            BashArgs,
            _make_bash(root, bash_timeout),
        ),
        Tool(
            "read",
            "Read a text file from the workspace.",
            ReadArgs,
            _make_read(root),
        ),
        Tool(
            "write",
            "Write a text file into the workspace (creates parent dirs).",
            WriteArgs,
            _make_write(root),
        ),
        Tool(
            "edit",
            "Replace the first occurrence of old with new in a workspace file.",
            EditArgs,
            _make_edit(root),
        ),
    ]
    return {tool.name: tool for tool in tools}
