"""Service-orchestration tests: run_prompt drives the loop + persists a session.

Level 0 — the loop's ``completion`` is stubbed, so no network or real model is
touched; every run is deterministic.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from agent import loop, memory, service


class _FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content
        self.tool_calls: list[Any] | None = None

    def model_dump(self) -> dict[str, Any]:
        return {"role": "assistant", "content": self.content}


class _FakeUsage:
    def __init__(self, prompt: int, completion: int, total: int) -> None:
        self.prompt_tokens = prompt
        self.completion_tokens = completion
        self.total_tokens = total


class _FakeChoice:
    def __init__(self, message: _FakeMessage) -> None:
        self.message = message


class _FakeResponse:
    def __init__(self, message: _FakeMessage, usage: _FakeUsage) -> None:
        self.choices = [_FakeChoice(message)]
        self.usage = usage


def _final_completion(content: str, usage: tuple[int, int, int]) -> Any:
    """Build a fake completion() that answers immediately (no tool calls)."""

    def fake_completion(*_args: Any, **_kwargs: Any) -> _FakeResponse:
        return _FakeResponse(_FakeMessage(content), _FakeUsage(*usage))

    return fake_completion


def test_run_prompt_returns_answer_and_usage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(loop, "completion", _final_completion("hi there", (4, 6, 10)))

    answer, usage = service.run_prompt("hello", "s-answer", sessions_dir=tmp_path)

    assert answer == "hi there"
    assert (usage.prompt, usage.completion, usage.total) == (4, 6, 10)


def test_run_prompt_persists_session_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(loop, "completion", _final_completion("done", (1, 1, 2)))

    service.run_prompt("hello", "s-persist", sessions_dir=tmp_path)

    saved = json.loads((tmp_path / "s-persist.json").read_text())
    assert saved["session_id"] == "s-persist"
    assert saved["turns"] == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "done"},
    ]


def test_run_prompt_forwards_events_to_caller(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(loop, "completion", _final_completion("ok", (1, 1, 2)))
    seen: list[str] = []

    service.run_prompt(
        "hello",
        "s-events",
        on_event=lambda event: seen.append(type(event).__name__),
        sessions_dir=tmp_path,
    )

    assert seen[0] == "RunStart"
    assert seen[-1] == "RunEnd"


def test_list_sessions_reflects_persisted_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(loop, "completion", _final_completion("ok", (1, 1, 2)))

    service.run_prompt("hello", "s-list", sessions_dir=tmp_path)
    rows = memory.list_sessions(tmp_path)

    assert len(rows) == 1
    assert rows[0]["session_id"] == "s-list"
    assert rows[0]["turn_count"] == 2
    assert rows[0]["summary_present"] is False


def test_new_session_id_is_prefixed_and_unique() -> None:
    first = service.new_session_id()
    second = service.new_session_id()

    assert first.startswith("web-")
    assert first != second
