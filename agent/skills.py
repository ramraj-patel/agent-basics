"""Skills = progressive disclosure: a one-line index + a read_skill loader.

The base prompt stays small; the agent reads the relevant ``SKILL.md`` on demand
instead of every guide being stuffed into context (AGENT_GUIDE.md 2.2).

Learning path: Stage 3 (docs/LEARNING_PATH.md).
"""

from pathlib import Path

from pydantic import BaseModel

from agent.safety import SafetyError, resolve_safe_path
from agent.tools import Tool

SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"

SKILL_INSTRUCTION = (
    "You have access to skills — short guides for specific tasks. Before acting "
    "on a task that matches one of the skills below, you MUST first call the "
    "read_skill tool with that skill's name and follow its steps. Do not guess "
    "the procedure. Available skills:\n{index}"
)


def _skill_summary(skill_md: Path) -> str:
    """Return the first non-heading, non-empty line of a SKILL.md as its summary."""
    for line in skill_md.read_text().splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return stripped
    return "(no description)"


def get_skill_index(skills_dir: Path = SKILLS_DIR) -> str:
    """Build the one-line-per-skill index injected into the system prompt.

    Each line is ``- <name>: <summary>``, sorted by name. Returns an empty string
    when no skills are present.
    """
    if not skills_dir.is_dir():
        return ""
    lines = [
        f"- {skill_md.parent.name}: {_skill_summary(skill_md)}"
        for skill_md in sorted(skills_dir.glob("*/SKILL.md"))
    ]
    return "\n".join(lines)


def read_skill(name: str, skills_dir: Path = SKILLS_DIR) -> str:
    """Return the full text of ``skills/<name>/SKILL.md`` or an error string.

    The name is resolved through the workspace path guard, so ``..`` or absolute
    names cannot escape ``skills_dir``.
    """
    try:
        skill_md = resolve_safe_path(skills_dir, f"{name}/SKILL.md")
    except SafetyError as exc:
        return f"error: {exc}"
    if not skill_md.is_file():
        return f"error: unknown skill {name!r}"
    return skill_md.read_text()


class ReadSkillArgs(BaseModel):
    """Name of the skill whose SKILL.md guide should be read."""

    name: str


def build_skill_tool(skills_dir: Path = SKILLS_DIR) -> Tool:
    """Return the ``read_skill`` tool bound to ``skills_dir``."""

    def _read_skill(name: str) -> str:
        return read_skill(name, skills_dir)

    return Tool(
        name="read_skill",
        description="Read a skill's SKILL.md guide by name before acting on it.",
        args_model=ReadSkillArgs,
        func=_read_skill,
    )


def system_prompt_with_skills(base: str, skills_dir: Path = SKILLS_DIR) -> str:
    """Append the skill index and the mandatory read-before-acting rule to ``base``.

    A light injection only; full layered prompt composition arrives in Stage 4.
    Returns ``base`` unchanged when there are no skills.
    """
    index = get_skill_index(skills_dir)
    if not index:
        return base
    return f"{base}\n\n{SKILL_INSTRUCTION.format(index=index)}"
