"""Tracing tests: no-op when disabled; correct span tree when enabled.

Uses an in-memory span exporter so no live Phoenix (or network) is required.
"""

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import set_span_in_context

from agent.events import (
    LlmEnd,
    RunEnd,
    RunStart,
    ToolEnd,
    ToolStart,
    TurnStart,
    Usage,
)
from agent.tracing import SpanTracer, build_tracer


def test_build_tracer_disabled_returns_none() -> None:
    assert (
        build_tracer(enabled=False, endpoint="http://localhost:6006/v1/traces") is None
    )


def test_span_tracer_builds_expected_span_tree() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = SpanTracer(provider.get_tracer("test"), set_span_in_context)

    for event in [
        RunStart(model="m", max_turns=5, prompt="hi"),
        TurnStart(turn=0),
        LlmEnd(turn=0, usage=Usage(10, 2, 12), has_tool_calls=True),
        ToolStart(turn=0, tool="get_time", args={}),
        ToolEnd(turn=0, tool="get_time", is_error=False, elapsed_ms=1.0),
        TurnStart(turn=1),
        LlmEnd(turn=1, usage=Usage(5, 3, 8, cached=4), has_tool_calls=False),
        RunEnd(
            turns_used=2,
            stop_reason="final",
            usage_total=Usage(15, 5, 20),
            elapsed_ms=9.0,
        ),
    ]:
        tracer(event)

    spans = exporter.get_finished_spans()
    names = {span.name for span in spans}
    assert {"agent.run", "agent.turn.0", "agent.turn.1", "llm.generate"} <= names
    assert "tool.get_time" in names

    run_span = next(span for span in spans if span.name == "agent.run")
    assert run_span.attributes is not None
    assert run_span.attributes["agent.stop_reason"] == "final"
    assert run_span.attributes["agent.usage.total_tokens"] == 20

    prefix = "llm.token_count."
    llm_spans = [span.attributes or {} for span in spans if span.name == "llm.generate"]
    assert [span[f"{prefix}prompt"] for span in llm_spans] == [10, 5]
    cached = [span[f"{prefix}prompt_details.cache_read"] for span in llm_spans]
    assert cached == [0, 4]
