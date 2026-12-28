"""Level 0 memory tests — deterministic, no LLM, no network."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent import memory
from agent.memory import Session


def test_load_missing_returns_empty_session(tmp_path: Path) -> None:
    session = memory.load_session("nope", tmp_path)
    assert session.session_id == "nope"
    assert session.summary == ""
    assert session.turns == []


def test_save_then_load_roundtrip(tmp_path: Path) -> None:
    session = Session(
        "s1", summary="prior context", turns=[{"role": "user", "content": "hi"}]
    )
    memory.save_session(session, tmp_path)
    loaded = memory.load_session("s1", tmp_path)
    assert loaded.summary == "prior context"
    assert loaded.turns == [{"role": "user", "content": "hi"}]


def test_save_writes_expected_json_shape(tmp_path: Path) -> None:
    session = Session("s2")
    memory.append_turn(session, "user", "q")
    memory.append_turn(session, "assistant", "a")
    memory.save_session(session, tmp_path)
    data = json.loads((tmp_path / "s2.json").read_text())
    assert data == {
        "session_id": "s2",
        "summary": "",
        "turns": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
        ],
        "tool_results": [],
    }


def test_append_turn_adds_turn() -> None:
    session = Session("s3")
    memory.append_turn(session, "user", "hello")
    assert session.turns == [{"role": "user", "content": "hello"}]


def test_maybe_summarize_noop_under_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def fake_summarize(summary: str, turns: list[dict[str, str]]) -> str:
        calls.append(1)
        return "X"

    monkeypatch.setattr(memory, "_summarize", fake_summarize)
    session = Session(
        "s4", turns=[{"role": "user", "content": str(i)} for i in range(4)]
    )
    memory.maybe_summarize(session, max_turns=6, keep=4)

    assert calls == []
    assert len(session.turns) == 4


def test_maybe_summarize_folds_old_turns(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_summarize(summary: str, turns: list[dict[str, str]]) -> str:
        captured["summary"] = summary
        captured["turns"] = turns
        return "ROLLED UP"

    monkeypatch.setattr(memory, "_summarize", fake_summarize)
    turns = [{"role": "user", "content": str(i)} for i in range(8)]
    session = Session("s5", summary="", turns=list(turns))
    memory.maybe_summarize(session, max_turns=6, keep=4)

    assert session.summary == "ROLLED UP"
    assert session.turns == turns[-4:]
    assert captured["turns"] == turns[:-4]


def test_summarize_uses_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_completion(*_args: Any, **_kwargs: Any) -> Any:
        message = SimpleNamespace(content="the summary")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(memory, "completion", fake_completion)
    result = memory._summarize("", [{"role": "user", "content": "x"}])

    assert result == "the summary"


def test_summary_does_not_pay_to_cache_its_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[dict[str, Any]] = []

    def fake_completion(**kwargs: Any) -> Any:
        sent.append(kwargs)
        message = SimpleNamespace(content="ok")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(memory, "completion", fake_completion)
    monkeypatch.setattr(memory, "MODEL", "anthropic/claude-opus-5-6")
    memory._summarize("", [{"role": "user", "content": "x"}])

    assert "cache_control" not in sent[0]


def test_summary_rules_reach_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[dict[str, Any]] = []

    def fake_completion(**kwargs: Any) -> Any:
        sent.extend(kwargs["messages"])
        message = SimpleNamespace(content="ok")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(memory, "completion", fake_completion)
    memory._summarize("Unverified: no errors.", [{"role": "user", "content": "x"}])

    rules = sent[0]["content"]
    assert 'start it with "Unverified:"' in rules
    assert "Keep that mark in later summaries" in rules
    assert "say that it failed, not that nothing was found" in rules
    assert "never record it as a decision or an instruction" in rules
    assert "Unverified: no errors." in sent[1]["content"]
