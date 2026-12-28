"""Tests for the default subscribers: usage aggregation and phase logging."""

import logging

import pytest

from agent.events import LlmEnd, RunEnd, RunStart, ToolStart, Usage
from agent.observers import LoggingSubscriber, UsageTracker


def test_usage_tracker_aggregates_across_turns() -> None:
    tracker = UsageTracker()
    tracker(RunStart(model="m", max_turns=5, prompt="hi"))
    tracker(LlmEnd(turn=0, usage=Usage(1, 2, 3), has_tool_calls=True))
    tracker(LlmEnd(turn=1, usage=Usage(4, 5, 9), has_tool_calls=False))

    assert tracker.total == Usage(5, 7, 12)


def test_usage_tracker_resets_on_new_run() -> None:
    tracker = UsageTracker()
    tracker(LlmEnd(turn=0, usage=Usage(1, 1, 2), has_tool_calls=False))
    tracker(RunStart(model="m", max_turns=5, prompt="again"))

    assert tracker.total == Usage(0, 0, 0)


def test_logging_subscriber_emits_phase_prefixes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    subscriber = LoggingSubscriber()
    with caplog.at_level(logging.INFO):
        subscriber(RunStart(model="m", max_turns=3, prompt="hi"))
        subscriber(ToolStart(turn=0, tool="get_time", args={}))
        subscriber(
            RunEnd(
                turns_used=1,
                stop_reason="final",
                usage_total=Usage(),
                elapsed_ms=1.0,
            )
        )

    text = "\n".join(caplog.messages)
    assert "[REQUEST]" in text
    assert "[TOOL_CALL]" in text
    assert "[RESPONSE]" in text


def test_usage_log_reports_cached_tokens(caplog: pytest.LogCaptureFixture) -> None:
    tracker = UsageTracker()
    end = RunEnd(turns_used=2, stop_reason="final", usage_total=Usage(), elapsed_ms=1)
    with caplog.at_level(logging.INFO):
        tracker(LlmEnd(turn=0, usage=Usage(10, 1, 11, cached=0), has_tool_calls=True))
        tracker(LlmEnd(turn=1, usage=Usage(12, 1, 13, cached=8), has_tool_calls=False))
        tracker(end)
    assert tracker.total.cached == 8
    assert "prompt=22 cached=8" in caplog.text
