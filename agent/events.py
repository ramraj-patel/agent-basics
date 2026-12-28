"""Lifecycle events emitted by the agent loop, plus a subscriber dispatcher.

The loop calls a single ``on_event`` callback at defined points; subscribers
(logging, usage tracking, tracing) consume these events. ``fan_out`` composes
several subscribers into one callback and isolates each from the others so a
broken subscriber can never break an agent run.

Learning path: Stage 5 (docs/LEARNING_PATH.md).
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Usage:
    """Token counts for one LLM call, or a sum across calls.

    ``cached`` is the part of ``prompt`` the provider read from its prompt cache.
    """

    prompt: int = 0
    completion: int = 0
    total: int = 0
    cached: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        """Add two usages field-wise so callers can accumulate a run total."""
        return Usage(
            prompt=self.prompt + other.prompt,
            completion=self.completion + other.completion,
            total=self.total + other.total,
            cached=self.cached + other.cached,
        )


@dataclass(frozen=True)
class Event:
    """Base class for all lifecycle events."""


@dataclass(frozen=True)
class RunStart(Event):
    """A run is beginning."""

    model: str
    max_turns: int
    prompt: str


@dataclass(frozen=True)
class TurnStart(Event):
    """A loop turn is beginning (an LLM call is about to be made)."""

    turn: int


@dataclass(frozen=True)
class LlmEnd(Event):
    """The LLM call for a turn returned."""

    turn: int
    usage: Usage
    has_tool_calls: bool


@dataclass(frozen=True)
class ToolStart(Event):
    """A tool is about to run."""

    turn: int
    tool: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolEnd(Event):
    """A tool finished running."""

    turn: int
    tool: str
    is_error: bool
    elapsed_ms: float


@dataclass(frozen=True)
class RunEnd(Event):
    """The run finished, normally, by hitting ``max_turns``, or on an error."""

    turns_used: int
    stop_reason: str
    usage_total: Usage
    elapsed_ms: float


EventCallback = Callable[[Event], None]


def fan_out(callbacks: Sequence[EventCallback]) -> EventCallback:
    """Combine subscribers into one callback, isolating each subscriber's errors.

    A subscriber that raises is logged and skipped; observability must never
    take down an otherwise healthy run.
    """

    def _dispatch(event: Event) -> None:
        for callback in callbacks:
            try:
                callback(event)
            except Exception:
                logger.exception("event subscriber failed for %s", type(event).__name__)

    return _dispatch


_EVENT_WIRE_NAMES: dict[type[Event], str] = {
    RunStart: "run_start",
    TurnStart: "turn_start",
    LlmEnd: "llm_end",
    ToolStart: "tool_start",
    ToolEnd: "tool_end",
    RunEnd: "run_end",
}


def event_name(event: Event) -> str:
    """Return the snake_case wire name for an event (the SSE ``event:`` line)."""
    try:
        return _EVENT_WIRE_NAMES[type(event)]
    except KeyError:
        raise ValueError(
            f"no wire name for event type {type(event).__name__}"
        ) from None


def event_to_data(event: Event) -> dict[str, Any]:
    """Serialize an event's fields to a JSON-ready dict (nested ``Usage`` included)."""
    return asdict(event)
