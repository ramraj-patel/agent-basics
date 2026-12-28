"""Layered system-prompt composer: assemble the prompt from independent parts.

Order mirrors the reference agent's composeSystemPrompt (AGENT_GUIDE.md 2.3): base
rules + skill index + environment + workspace state + earlier tool results +
conversation summary.
Composing from parts lets each layer be toggled and tested on its own.

Learning path: Stage 4 (docs/LEARNING_PATH.md).
"""

from datetime import UTC, datetime
from pathlib import Path

from agent.loop import DEFAULT_SYSTEM
from agent.skills import SKILLS_DIR, system_prompt_with_skills
from config import MODEL


def _workspace_listing(workspace_root: Path) -> str:
    """Return a sorted bullet list of files under the workspace, or '(empty)'."""
    files = sorted(
        str(path.relative_to(workspace_root))
        for path in workspace_root.rglob("*")
        if path.is_file()
    )
    if not files:
        return "(empty)"
    return "\n".join(f"- {name}" for name in files)


def compose_system_prompt(
    base: str = DEFAULT_SYSTEM,
    skills_dir: Path = SKILLS_DIR,
    workspace_root: Path | None = None,
    summary: str = "",
    earlier_results: str = "",
    now: datetime | None = None,
) -> str:
    """Compose the full system prompt from layered parts.

    The base rules and skill index come from ``system_prompt_with_skills``; the
    environment, workspace listing (when a root is given), index of earlier tool
    results and conversation summary (when non-empty) are appended as their own
    sections.
    """
    now = now or datetime.now(UTC)
    sections = [
        system_prompt_with_skills(base, skills_dir),
        (
            "## Environment\n"
            f"- model: {MODEL}\n"
            f"- current time (UTC): {now.strftime('%Y-%m-%d %H:%M:%S')}"
        ),
    ]
    if workspace_root is not None:
        sections.append(f"## Workspace files\n{_workspace_listing(workspace_root)}")
    if earlier_results:
        sections.append(f"## Earlier tool results\n{earlier_results}")
    if summary:
        sections.append(f"## Conversation so far (summary)\n{summary}")
    return "\n\n".join(sections)
