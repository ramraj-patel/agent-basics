"""Level 0 prompt-composition tests — deterministic, no LLM, no network."""

from datetime import UTC, datetime
from pathlib import Path

from agent.prompts import compose_system_prompt


def test_compose_includes_skills_and_environment() -> None:
    now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    prompt = compose_system_prompt(now=now)
    assert "read_skill" in prompt
    assert "word-count" in prompt
    assert "## Environment" in prompt
    assert "model:" in prompt
    assert "current time (UTC): 2026-01-02 03:04:05" in prompt


def test_compose_lists_workspace_files(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("y")
    prompt = compose_system_prompt(workspace_root=tmp_path)
    assert "## Workspace files" in prompt
    assert "- a.txt" in prompt
    assert "- sub/b.txt" in prompt


def test_compose_empty_workspace_shows_empty(tmp_path: Path) -> None:
    prompt = compose_system_prompt(workspace_root=tmp_path)
    assert "## Workspace files\n(empty)" in prompt


def test_compose_includes_summary_when_present() -> None:
    prompt = compose_system_prompt(summary="we discussed X")
    assert "## Conversation so far (summary)" in prompt
    assert "we discussed X" in prompt


def test_compose_omits_summary_when_empty() -> None:
    assert "Conversation so far" not in compose_system_prompt()
