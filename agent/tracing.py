"""Opt-in OpenTelemetry tracing subscriber that exports a span tree to Phoenix.

Tracing is enabled only when ``TRACING_ENABLED`` is set. When disabled,
``build_tracer`` returns ``None`` and no OpenTelemetry code runs, so the agent
has zero tracing overhead and never requires Phoenix to be running. When
enabled, spans are exported with a *batch* processor, so a down Phoenix simply
drops spans without affecting the run.

The provider, with its exporter and background thread, is shared by every run in
the process. Each run gets its own ``SpanTracer``, which holds that run's open spans.

The span tree mirrors the loop::

    agent.run                     (root: model, turns, tokens, elapsed_ms)
      └── agent.turn.N            (per turn)
            ├── llm.generate      (token counts)
            └── tool.<name>       (args summary, is_error, elapsed_ms)

Learning path: Stage 5 (docs/LEARNING_PATH.md).
"""

import atexit
import logging
import threading
from collections.abc import Callable
from typing import Any

from agent.events import (
    Event,
    EventCallback,
    LlmEnd,
    RunEnd,
    RunStart,
    ToolEnd,
    ToolStart,
    TurnStart,
)

logger = logging.getLogger(__name__)

SERVICE_NAME = "agent-basic"

_FLUSH_TIMEOUT_S = 5.0

_provider_lock = threading.Lock()
_provider: Any | None = None


class SpanTracer:
    """Translate lifecycle events into a nested OpenTelemetry span tree.

    Tool calls run sequentially in the loop (each finishes before the next
    starts), so at most one turn span, one llm span, and one tool span are open
    at a time; that lets us track open spans with simple attributes rather than
    a keyed map.
    """

    def __init__(self, tracer: Any, set_span_in_context: Callable[..., Any]) -> None:
        self._tracer = tracer
        self._link = set_span_in_context
        self._run: Any | None = None
        self._turn: Any | None = None
        self._llm: Any | None = None
        self._tool: Any | None = None

    def __call__(self, event: Event) -> None:
        """Open or close spans in response to a lifecycle event."""
        if isinstance(event, RunStart):
            self._run = self._tracer.start_span("agent.run")
            self._run.set_attribute("agent.model", event.model)
            self._run.set_attribute("agent.max_turns", event.max_turns)
        elif isinstance(event, TurnStart):
            self._close_turn()
            run_ctx = self._link(self._run) if self._run is not None else None
            self._turn = self._tracer.start_span(
                f"agent.turn.{event.turn}", context=run_ctx
            )
            self._llm = self._tracer.start_span(
                "llm.generate", context=self._link(self._turn)
            )
        elif isinstance(event, LlmEnd):
            if self._llm is not None:
                self._llm.set_attribute("llm.token_count.prompt", event.usage.prompt)
                self._llm.set_attribute(
                    "llm.token_count.completion", event.usage.completion
                )
                self._llm.set_attribute("llm.token_count.total", event.usage.total)
                self._llm.set_attribute(
                    "llm.token_count.prompt_details.cache_read", event.usage.cached
                )
                self._llm.set_attribute("llm.has_tool_calls", event.has_tool_calls)
                self._llm.end()
                self._llm = None
        elif isinstance(event, ToolStart):
            turn_ctx = self._link(self._turn) if self._turn is not None else None
            self._tool = self._tracer.start_span(f"tool.{event.tool}", context=turn_ctx)
            self._tool.set_attribute("tool.name", event.tool)
            self._tool.set_attribute("tool.args", str(event.args)[:200])
        elif isinstance(event, ToolEnd):
            if self._tool is not None:
                self._tool.set_attribute("tool.is_error", event.is_error)
                self._tool.set_attribute("tool.elapsed_ms", event.elapsed_ms)
                self._tool.end()
                self._tool = None
        elif isinstance(event, RunEnd):
            self._close_turn()
            if self._run is not None:
                self._run.set_attribute("agent.turns_used", event.turns_used)
                self._run.set_attribute("agent.stop_reason", event.stop_reason)
                self._run.set_attribute(
                    "agent.usage.total_tokens", event.usage_total.total
                )
                self._run.set_attribute("agent.elapsed_ms", event.elapsed_ms)
                self._run.end()
                self._run = None

    def _close_turn(self) -> None:
        """End any still-open llm and turn spans (defensive; usually already closed)."""
        if self._llm is not None:
            self._llm.end()
            self._llm = None
        if self._turn is not None:
            self._turn.end()
            self._turn = None


def _shared_provider(endpoint: str) -> Any:
    """Return the process-wide tracer provider, creating it on first use."""
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    global _provider
    with _provider_lock:
        if _provider is None:
            resource = Resource.create({"service.name": SERVICE_NAME})
            # shutdown_tracing closes it, so it needs no exit hook of its own.
            provider = TracerProvider(resource=resource, shutdown_on_exit=False)
            exporter = OTLPSpanExporter(endpoint=endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
            logger.info("[TRACING] enabled endpoint=%s", endpoint)
            _provider = provider
        return _provider


def flush_tracing(timeout: float = _FLUSH_TIMEOUT_S) -> None:
    """Send buffered spans, waiting at most ``timeout`` seconds; runs may go on.

    Uses its own thread because ``force_flush`` does not honor a timeout.
    """
    with _provider_lock:
        provider = _provider
    if provider is not None:
        flush = threading.Thread(target=provider.force_flush, daemon=True)
        flush.start()
        flush.join(timeout)


def shutdown_tracing() -> None:
    """Send any buffered spans and close the shared provider, if there is one."""
    global _provider
    with _provider_lock:
        provider, _provider = _provider, None
    if provider is not None:
        provider.shutdown()


# Runs after worker threads finish, so it also catches runs that outlive the server.
# A process ended by SIGTERM skips it, which is why the server flushes when it stops.
atexit.register(shutdown_tracing)


def build_tracer(enabled: bool, endpoint: str) -> EventCallback | None:
    """Build one run's tracing subscriber, or ``None`` when tracing is disabled.

    Imports OpenTelemetry lazily so the module stays importable (and cheap) when
    tracing is off or the packages are missing.
    """
    if not enabled:
        return None
    try:
        from opentelemetry.trace import set_span_in_context

        provider = _shared_provider(endpoint)
    except ImportError:
        logger.warning("[TRACING] enabled but OpenTelemetry is not installed; skipping")
        return None
    return SpanTracer(provider.get_tracer(SERVICE_NAME), set_span_in_context)
