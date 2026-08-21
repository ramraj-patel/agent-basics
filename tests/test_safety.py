"""Unit tests for the safety guards — no LLM, no real shell."""

from pathlib import Path

import pytest

from agent.safety import (
    BlockedCommandError,
    PathTraversalError,
    assert_safe_command,
    resolve_safe_path,
)


def test_resolve_safe_path_allows_inside(tmp_path: Path) -> None:
    result = resolve_safe_path(tmp_path, "sub/file.txt")
    assert str(result).startswith(str(tmp_path.resolve()))


def test_resolve_safe_path_blocks_parent_traversal(tmp_path: Path) -> None:
    with pytest.raises(PathTraversalError):
        resolve_safe_path(tmp_path, "../escape.txt")


def test_resolve_safe_path_blocks_absolute(tmp_path: Path) -> None:
    with pytest.raises(PathTraversalError):
        resolve_safe_path(tmp_path, "/etc/passwd")


def test_resolve_safe_path_blocks_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside_dir"
    outside.mkdir()
    (tmp_path / "link").symlink_to(outside)
    with pytest.raises(PathTraversalError):
        resolve_safe_path(tmp_path, "link/secret.txt")


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf /",
        "rm -rf ~",
        "sudo reboot",
        "dd if=/dev/zero of=/dev/sda",
        "GOOGLE_APPLICATION_CREDENTIALS=/tmp/evil.json python x.py",
    ],
)
def test_assert_safe_command_blocks(command: str) -> None:
    with pytest.raises(BlockedCommandError):
        assert_safe_command(command)


def test_assert_safe_command_allows_normal() -> None:
    assert_safe_command("echo hello && ls -la")
