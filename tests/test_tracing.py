"""Tracing tests: no-op when disabled; correct span tree when enabled.

Uses an in-memory span exporter so no live Phoenix (or network) is required.
"""

import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import set_span_in_context

import server
from agent import loop, service, tracing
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


@pytest.fixture
def exporters(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[InMemorySpanExporter]]:
    """Record every exporter the code creates, in place of the network one."""
    created: list[InMemorySpanExporter] = []

    def create(endpoint: str) -> InMemorySpanExporter:
        created.append(InMemorySpanExporter())
        return created[-1]

    module = "opentelemetry.exporter.otlp.proto.http.trace_exporter"
    monkeypatch.setattr(f"{module}.OTLPSpanExporter", create)
    yield created
    tracing.shutdown_tracing()


def test_concurrent_runs_share_one_exporter(
    exporters: list[InMemorySpanExporter],
) -> None:
    with ThreadPoolExecutor(20) as pool:
        tracers = list(pool.map(lambda _: build_tracer(True, "http://x"), range(100)))

    assert len(exporters) == 1
    assert len({id(tracer) for tracer in tracers}) == 100, "span state is per run"


def test_tracing_can_start_again_after_shutdown(
    exporters: list[InMemorySpanExporter],
) -> None:
    build_tracer(True, "http://x")
    tracing.shutdown_tracing()
    tracing.shutdown_tracing()
    build_tracer(True, "http://x")
    assert len(exporters) == 2


def test_server_sends_every_span_before_it_stops(
    exporters: list[InMemorySpanExporter],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def answer(**_kwargs: Any) -> Any:
        message = SimpleNamespace(content="ok", tool_calls=None, model_dump=dict)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    monkeypatch.setattr(loop, "completion", answer)
    monkeypatch.setattr(server, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(service, "TRACING_ENABLED", True)
    with TestClient(server.app, base_url="http://localhost") as client:
        for _ in range(3):
            assert client.post("/chat", json={"prompt": "hi"}).status_code == 200

    assert len(exporters) == 1
    names = [span.name for span in exporters[0].get_finished_spans()]
    assert names.count("agent.run") == 3


def test_run_that_outlives_the_server_keeps_its_trace(
    exporters: list[InMemorySpanExporter],
) -> None:
    with TestClient(server.app, base_url="http://localhost"):
        tracer = build_tracer(True, "http://x")
        assert tracer is not None
        tracer(RunStart(model="m", max_turns=1, prompt="hi"))
    tracer(RunEnd(1, "final", Usage(), 1.0))

    tracing.shutdown_tracing()
    assert [s.name for s in exporters[0].get_finished_spans()] == ["agent.run"]


def test_flush_does_not_wait_forever_for_a_slow_collector(
    exporters: list[InMemorySpanExporter], monkeypatch: pytest.MonkeyPatch
) -> None:
    tracer = build_tracer(True, "http://x")
    assert tracer is not None
    monkeypatch.setattr(exporters[0], "export", lambda _spans: time.sleep(2))
    tracer(RunStart(model="m", max_turns=1, prompt="hi"))
    tracer(RunEnd(1, "final", Usage(), 1.0))

    started = time.monotonic()
    tracing.flush_tracing(timeout=0.2)
    assert time.monotonic() - started < 1


def test_process_sends_its_spans_when_it_exits() -> None:
    code = """
from opentelemetry.exporter.otlp.proto.http import trace_exporter
from opentelemetry.sdk.trace.export import ConsoleSpanExporter
trace_exporter.OTLPSpanExporter = lambda endpoint: ConsoleSpanExporter()
from agent.events import RunEnd, RunStart, Usage
from agent.tracing import build_tracer
tracer = build_tracer(True, "http://x")
tracer(RunStart(model="m", max_turns=1, prompt="hi"))
tracer(RunEnd(1, "final", Usage(), 1.0))
"""
    root = Path(__file__).resolve().parent.parent
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True
    )
    assert '"name": "agent.run"' in done.stdout, done.stderr


def test_overlapping_runs_keep_separate_traces(
    exporters: list[InMemorySpanExporter],
) -> None:
    tracers = [build_tracer(True, "http://x") for _ in range(2)]
    for event in [
        RunStart(model="m", max_turns=1, prompt="hi"),
        TurnStart(turn=0),
        RunEnd(1, "final", Usage(), 1.0),
    ]:
        for tracer in tracers:
            assert tracer is not None
            tracer(event)

    tracing.shutdown_tracing()
    traces: dict[int, list[str]] = {}
    for span in exporters[0].get_finished_spans():
        assert span.context is not None
        traces.setdefault(span.context.trace_id, []).append(span.name)
    expected = ["agent.run", "agent.turn.0", "llm.generate"]
    assert [sorted(names) for names in traces.values()] == [expected, expected]
