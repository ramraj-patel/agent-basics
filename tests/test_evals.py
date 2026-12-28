"""Level 1 eval tests: the judge sees evidence, and invented values fail a case."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent import loop
from agent.tools import build_tools
from evals import run_level1

_CASE: dict[str, Any] = {
    "input": {"query": "How many words are in report.txt?"},
    "output": {"expected_skill": "word-count", "expected_behavior": "Run wc."},
}


def _verdict(**scores: float) -> dict[str, Any]:
    return {
        name: {"score": scores.get(name, 1.0), "rationale": ""}
        for name in run_level1.EVALUATORS
    }


def _judge_payload(
    monkeypatch: pytest.MonkeyPatch, case: dict[str, Any], trace: list[dict[str, Any]]
) -> dict[str, Any]:
    """Run ``judge_case`` against a stub and return what the judge was sent."""
    sent: list[dict[str, Any]] = []

    def judge(**kwargs: Any) -> Any:
        sent.append(json.loads(kwargs["messages"][1]["content"]))
        message = SimpleNamespace(content=json.dumps(_verdict()))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(run_level1, "completion", judge)
    run_level1.judge_case(case, trace, "9 words")
    return sent[0]


def _script(monkeypatch: pytest.MonkeyPatch, *steps: Any) -> list[dict[str, Any]]:
    """Script the agent's model: a ``(tool, args)`` call or a final text per step."""
    requests: list[dict[str, Any]] = []
    remaining = list(steps)

    def model(**kwargs: Any) -> Any:
        requests.append({**kwargs, "messages": list(kwargs["messages"])})
        step = remaining.pop(0)
        calls = None
        if isinstance(step, tuple):
            function = SimpleNamespace(name=step[0], arguments=step[1])
            calls = [SimpleNamespace(id="c1", function=function)]
        message = SimpleNamespace(
            content=step if calls is None else None,
            tool_calls=calls,
            model_dump=lambda: {"role": "assistant", "content": None},
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(loop, "completion", model)
    return requests


def test_trace_records_what_each_tool_returned(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "a.txt").write_text("hello")
    _script(
        monkeypatch, ("read", '{"path": "a.txt"}'), ("read", '{"path": "b"}'), "done"
    )
    trace: list[dict[str, Any]] = []

    loop.run_agent("x", tools=build_tools(tmp_path), trace=trace)

    assert trace[0]["output"] == "hello"
    assert trace[1]["output"].startswith("error:")


def test_judge_receives_tool_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    trace = [{"turn": 0, "tool": "bash", "args": {}, "output": "9 report.txt"}]
    payload = _judge_payload(monkeypatch, _CASE, trace)
    assert payload["actual_tool_calls"][0]["output"] == "9 report.txt"


def test_judge_knows_which_files_the_agent_was_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The system prompt lists workspace files, so the answer may mention them."""
    case = {**_CASE, "files": {"report.txt": "text"}}
    assert _judge_payload(monkeypatch, case, [])["workspace_files"] == ["report.txt"]


def test_long_evidence_is_cut_with_a_notice(monkeypatch: pytest.MonkeyPatch) -> None:
    output = "x" * (run_level1.MAX_EVIDENCE_CHARS + 500)
    trace = [{"turn": 0, "tool": "bash", "args": {}, "output": output}]

    payload = _judge_payload(monkeypatch, _CASE, trace)

    shown = payload["actual_tool_calls"][0]["output"]
    assert "500 characters omitted" in shown
    assert len(shown) < run_level1.MAX_EVIDENCE_CHARS + 200
    assert trace[0]["output"] == output


def test_case_history_reaches_the_agent_and_the_judge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = [
        {"role": "user", "content": "Any errors?"},
        {"role": "assistant", "content": "No errors."},
    ]
    case = {**_CASE, "history": history}
    requests = _script(monkeypatch, "done")

    run_level1.run_case(case)

    assert requests[0]["messages"][1:3] == history
    assert _judge_payload(monkeypatch, case, [])["earlier_conversation"] == history


@pytest.mark.parametrize(
    ("scores", "passed"),
    [
        ({}, True),
        ({"tool_selection": 0.5}, True),
        ({"faithfulness": 0.0}, False),
        ({"tool_selection": 0.0, "correctness": 0.5}, False),
    ],
)
def test_an_invented_value_fails_even_when_the_mean_passes(
    scores: dict[str, float], passed: bool
) -> None:
    assert run_level1.is_pass(_verdict(**scores)) is passed


def test_dataset_covers_failure_cases() -> None:
    cases = run_level1.load_dataset()
    kinds = {case["metadata"]["eval_type"] for case in cases}
    assert {"empty-result", "failed-tool", "wrong-earlier-answer"} <= kinds
    assert all(case["output"]["expected_behavior"] for case in cases)
