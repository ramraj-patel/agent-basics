"""Safety guards for filesystem and shell access — pure, unit-testable helpers.

Learning path: Stage 2 (docs/LEARNING_PATH.md).
"""

import re
from pathlib import Path


class SafetyError(Exception):
    """Base class for safety-guard violations."""


class PathTraversalError(SafetyError):
    """Raised when a requested path escapes the workspace root."""


class BlockedCommandError(SafetyError):
    """Raised when a shell command matches a dangerous pattern."""


def resolve_safe_path(root: Path, user_path: str) -> Path:
    """Resolve ``user_path`` under ``root`` and confirm it stays inside it.

    ``..`` components and symlinks are resolved before the containment check, so
    neither can be used to escape the workspace root.
    """
    root_resolved = root.resolve()
    candidate = (root_resolved / user_path).resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise PathTraversalError(
            f"path {user_path!r} escapes the workspace root {root_resolved}"
        )
    return candidate


_DANGEROUS_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"rm\s+-[rf]{1,2}\s+(/|~|\*)",
        r":\(\)\s*\{",
        r"\bmkfs\b",
        r"\bdd\b\s+if=",
        r">\s*/dev/sd",
        r"\b(shutdown|reboot|halt|poweroff)\b",
        r"\bsudo\b",
        r"\b(GOOGLE_APPLICATION_CREDENTIALS|AWS_SECRET_ACCESS_KEY|AWS_ACCESS_KEY_ID"
        r"|OPENAI_API_KEY|ANTHROPIC_API_KEY)\s*=",
    )
)


def assert_safe_command(command: str) -> None:
    """Raise :class:`BlockedCommandError` if ``command`` looks destructive."""
    for pattern in _DANGEROUS_PATTERNS:
        if pattern.search(command):
            raise BlockedCommandError(f"blocked dangerous command: {command!r}")
