"""Level 0 skill tests — deterministic, no LLM, no network."""

from pathlib import Path
from typing import Any

import pytest

from agent import loop, skills


def _make_skills(root: Path, name: str, summary: str) -> Path:
    """Create a minimal skills/<name>/SKILL.md under root and return the skills dir."""
    skills_dir = root / "skills"
    skill_md = skills_dir / name / "SKILL.md"
    skill_md.parent.mkdir(parents=True, exist_ok=True)
    skill_md.write_text(f"# {name}\n\n{summary}\n\n## Steps\n1. do it\n")
    return skills_dir


def test_skill_index_lists_installed_skills() -> None:
    index = skills.get_skill_index()
    assert "word-count" in index
    assert "json-format" in index
    for line in index.splitlines():
        assert line.startswith("- ")


def test_skill_index_empty_when_no_skills(tmp_path: Path) -> None:
    assert skills.get_skill_index(tmp_path / "missing") == ""


def test_skill_index_uses_first_non_heading_line(tmp_path: Path) -> None:
    skills_dir = _make_skills(tmp_path, "demo", "One-line summary here.")
    assert skills.get_skill_index(skills_dir) == "- demo: One-line summary here."


def test_read_skill_returns_content() -> None:
    content = skills.read_skill("word-count")
    assert "# Word count" in content
    assert "wc" in content


def test_read_skill_unknown_returns_error() -> None:
    assert skills.read_skill("does-not-exist").startswith("error: unknown skill")


def test_read_skill_blocks_traversal() -> None:
    result = skills.read_skill("../config")
    assert result.startswith("error:")


def test_system_prompt_injects_index_and_mandatory_rule() -> None:
    prompt = skills.system_prompt_with_skills("BASE RULES")
    assert prompt.startswith("BASE RULES")
    assert "MUST" in prompt
    assert "read_skill" in prompt
    assert "word-count" in prompt


def test_system_prompt_unchanged_without_skills(tmp_path: Path) -> None:
    assert skills.system_prompt_with_skills("BASE", tmp_path / "none") == "BASE"


def test_skill_tool_reads_correct_skill(tmp_path: Path) -> None:
    skills_dir = _make_skills(tmp_path, "greet", "Say hello.")
    tool = skills.build_skill_tool(skills_dir)
    assert tool.name == "read_skill"
    assert "Say hello." in tool.run(name="greet")


class _FakeFunction:
    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    def __init__(self, name: str, arguments: str) -> None:
        self.id = "call-1"
        self.function = _FakeFunction(name, arguments)


class _FakeMessage:
    def __init__(
        self, content: str | None = None, tool_calls: list[_FakeToolCall] | None = None
    ) -> None:
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self) -> dict[str, Any]:
        return {"role": "assistant", "content": self.content}


class _FakeResponse:
    def __init__(self, message: _FakeMessage) -> None:
        self.choices = [type("Choice", (), {"message": message})()]


def test_agent_reads_selected_skill_before_answering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the skill tool wired, the loop runs read_skill and records the choice."""
    responses = iter(
        [
            _FakeResponse(
                _FakeMessage(
                    tool_calls=[_FakeToolCall("read_skill", '{"name": "word-count"}')]
                )
            ),
            _FakeResponse(_FakeMessage(content="Here is the word count.")),
        ]
    )
    monkeypatch.setattr(loop, "completion", lambda *a, **k: next(responses))

    tools = {"read_skill": skills.build_skill_tool()}
    trace: list[dict[str, Any]] = []
    result = loop.run_agent("count words in report.txt", tools=tools, trace=trace)

    assert result == "Here is the word count."
    assert [(call["tool"], call["args"]) for call in trace] == [
        ("read_skill", {"name": "word-count"})
    ]
