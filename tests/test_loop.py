"""Loop control-flow tests using a stubbed completion() — no real LLM calls."""

import copy
import itertools
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from litellm.types.utils import Usage as LiteLLMUsage

from agent import loop


class _FakeFunction:
    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    def __init__(self, call_id: str, name: str, arguments: str) -> None:
        self.id = call_id
        self.function = _FakeFunction(name, arguments)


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
    def __init__(self, message: _FakeMessage) -> None:
        self.choices = [_FakeChoice(message)]


def _stub(responses: list[_FakeMessage]) -> Any:
    """Build a fake completion() that yields the given messages in order."""
    it: Iterator[_FakeMessage] = iter(responses)
    calls = {"count": 0}

    def fake_completion(*_args: Any, **_kwargs: Any) -> _FakeResponse:
        calls["count"] += 1
        return _FakeResponse(next(it))

    fake_completion.calls = calls  # type: ignore[attr-defined]
    return fake_completion


def test_returns_text_when_no_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _stub([_FakeMessage(content="hello there")])
    monkeypatch.setattr(loop, "completion", fake)

    result = loop.run_agent("hi")

    assert result == "hello there"
    assert fake.calls["count"] == 1


def test_runs_tool_then_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _stub(
        [
            _FakeMessage(tool_calls=[_FakeToolCall("c1", "get_time", "{}")]),
            _FakeMessage(content="The time is now."),
        ]
    )
    monkeypatch.setattr(loop, "completion", fake)

    result = loop.run_agent("what time is it?")

    assert result == "The time is now."
    assert fake.calls["count"] == 2


def test_enforces_max_turns(monkeypatch: pytest.MonkeyPatch) -> None:
    tool_call = _FakeMessage(tool_calls=[_FakeToolCall("c", "get_time", "{}")])
    fake = _stub([tool_call for _ in range(3)])
    monkeypatch.setattr(loop, "completion", fake)

    result = loop.run_agent("loop forever", max_turns=3)

    assert result == "(max turns reached)"
    assert fake.calls["count"] == 3


def test_history_is_prepended_before_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_completion(*_args: Any, **kwargs: Any) -> _FakeResponse:
        captured["messages"] = kwargs["messages"]
        return _FakeResponse(_FakeMessage(content="ok"))

    monkeypatch.setattr(loop, "completion", fake_completion)
    history = [
        {"role": "user", "content": "my name is Sam"},
        {"role": "assistant", "content": "Hi Sam"},
    ]

    result = loop.run_agent("what is my name?", history=history)

    assert result == "ok"
    contents = [message.get("content") for message in captured["messages"]]
    assert "my name is Sam" in contents
    assert "Hi Sam" in contents
    assert captured["messages"][-1] == {"role": "user", "content": "what is my name?"}


@pytest.mark.parametrize(
    ("details", "cached"),
    [(None, 0), ({"cached_tokens": None}, 0), ({"cached_tokens": 80}, 80)],
)
def test_cached_prompt_tokens_are_read_from_the_response(
    details: dict[str, Any] | None, cached: int
) -> None:
    """Uses LiteLLM's own type, which is the same for every provider."""
    usage = LiteLLMUsage(
        prompt_tokens=100,
        completion_tokens=5,
        total_tokens=105,
        prompt_tokens_details=details,
    )
    result = loop._usage_from_response(SimpleNamespace(usage=usage))
    assert (result.prompt, result.cached) == (100, cached)


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("anthropic/claude-opus-5-6", {"type": "ephemeral"}),
        ("openai/gpt-4.1", None),
        ("vertex_ai/gemini-2.5-flash", None),
    ],
)
def test_only_anthropic_is_asked_to_cache_the_prompt(
    monkeypatch: pytest.MonkeyPatch, model: str, expected: dict[str, str] | None
) -> None:
    sent: list[dict[str, Any]] = []

    def completion(**kwargs: Any) -> Any:
        sent.append(kwargs)
        message = SimpleNamespace(content="ok", tool_calls=None, model_dump=dict)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    monkeypatch.setattr(loop, "completion", completion)
    monkeypatch.setattr(loop, "MODEL", model)
    loop.run_agent("hi")
    assert sent[0].get("cache_control") == expected
    assert ("cache_control" in sent[0]) == (expected is not None)


def test_later_turns_only_add_to_the_cached_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cache is reused only if everything sent before is sent again unchanged."""
    sent: list[dict[str, Any]] = []

    def completion(**kwargs: Any) -> Any:
        sent.append(copy.deepcopy(kwargs))
        function = SimpleNamespace(name="get_time", arguments="{}")
        calls = [SimpleNamespace(id=f"c{len(sent)}", function=function)]
        message = SimpleNamespace(
            content="ok",
            tool_calls=calls if len(sent) < 3 else None,
            model_dump=lambda: {"role": "assistant", "content": "ok"},
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    monkeypatch.setattr(loop, "completion", completion)
    monkeypatch.setattr(loop, "MODEL", "anthropic/claude-opus-5-6")
    loop.run_agent("hi", max_turns=3)

    assert len(sent) == 3
    assert all(call["cache_control"] == {"type": "ephemeral"} for call in sent)
    for earlier, later in itertools.pairwise(sent):
        assert later["tools"] == earlier["tools"]
        assert later["messages"][: len(earlier["messages"])] == earlier["messages"]
