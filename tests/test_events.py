"""Event-emission tests: the loop emits the right events in order, with usage."""

from collections.abc import Iterator
from typing import Any

import pytest

from agent import loop
from agent.events import (
    Event,
    LlmEnd,
    RunEnd,
    RunStart,
    ToolEnd,
    ToolStart,
    TurnStart,
)


class _FakeFunction:
    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    def __init__(self, call_id: str, name: str, arguments: str) -> None:
        self.id = call_id
        self.function = _FakeFunction(name, arguments)


class _FakeUsage:
    def __init__(self, prompt: int, completion: int, total: int) -> None:
        self.prompt_tokens = prompt
        self.completion_tokens = completion
        self.total_tokens = total


class _FakeMessage:
    def __init__(
        self, content: str | None = None, tool_calls: list[_FakeToolCall] | None = None
    ) -> None:
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self) -> dict[str, Any]:
        return {"role": "assistant", "content": self.content}


class _FakeChoice:
    def __init__(self, message: _FakeMessage) -> None:
        self.message = message


class _FakeResponse:
    def __init__(self, message: _FakeMessage, usage: _FakeUsage) -> None:
        self.choices = [_FakeChoice(message)]
        self.usage = usage


def _stub(responses: list[tuple[_FakeMessage, _FakeUsage]]) -> Any:
    """Build a fake completion() yielding (message, usage) pairs in order."""
    it: Iterator[tuple[_FakeMessage, _FakeUsage]] = iter(responses)

    def fake_completion(*_args: Any, **_kwargs: Any) -> _FakeResponse:
        message, usage = next(it)
        return _FakeResponse(message, usage)

    return fake_completion


def test_emits_events_in_order_with_summed_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _stub(
        [
            (
                _FakeMessage(tool_calls=[_FakeToolCall("c1", "get_time", "{}")]),
                _FakeUsage(10, 2, 12),
            ),
            (_FakeMessage(content="The time is now."), _FakeUsage(5, 3, 8)),
        ]
    )
    monkeypatch.setattr(loop, "completion", fake)
    events: list[Event] = []

    result = loop.run_agent("what time is it?", on_event=events.append)

    assert result == "The time is now."
    kinds = [type(event) for event in events]
    assert kinds == [
        RunStart,
        TurnStart,
        LlmEnd,
        ToolStart,
        ToolEnd,
        TurnStart,
        LlmEnd,
        RunEnd,
    ]

    run_end = events[-1]
    assert isinstance(run_end, RunEnd)
    assert run_end.stop_reason == "final"
    assert run_end.turns_used == 2
    assert run_end.usage_total.total == 20
    assert run_end.usage_total.prompt == 15
    assert run_end.usage_total.completion == 5

    tool_end = next(e for e in events if isinstance(e, ToolEnd))
    assert tool_end.tool == "get_time"
    assert tool_end.is_error is False


def test_emits_run_end_on_max_turns(monkeypatch: pytest.MonkeyPatch) -> None:
    tool_msg = _FakeMessage(tool_calls=[_FakeToolCall("c", "get_time", "{}")])
    fake = _stub([(tool_msg, _FakeUsage(1, 1, 2)) for _ in range(2)])
    monkeypatch.setattr(loop, "completion", fake)
    events: list[Event] = []

    result = loop.run_agent("loop", max_turns=2, on_event=events.append)

    assert result == "(max turns reached)"
    run_end = events[-1]
    assert isinstance(run_end, RunEnd)
    assert run_end.stop_reason == "max_turns"
    assert run_end.turns_used == 2
