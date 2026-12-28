"""Tracing tests: no-op when disabled; correct span tree when enabled.

Uses an in-memory span exporter so no live Phoenix (or network) is required.
"""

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
