"""The agent loop: call the model, run any tools it requests, repeat until done."""

import json
import time
from typing import Any

from litellm import completion

from agent.events import (
    Event,
    EventCallback,
    LlmEnd,
    RunEnd,
    RunStart,
    ToolEnd,
    ToolStart,
    TurnStart,
    Usage,
)
from agent.tools import Tool, default_tools
from config import MODEL

DEFAULT_SYSTEM = "You are a helpful assistant. Use the provided tools when they help."
DEFAULT_MAX_TURNS = 10


def _ignore(_event: Event) -> None:
    """No-op event sink used when no ``on_event`` callback is provided."""


def _elapsed_ms(start: float) -> float:
    """Milliseconds elapsed since ``start`` (a ``time.perf_counter()`` value)."""
    return (time.perf_counter() - start) * 1000


def _usage_from_response(response: Any) -> Usage:
    """Extract token usage from a completion response, tolerating its absence."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return Usage()
    return Usage(
        prompt=int(getattr(usage, "prompt_tokens", 0) or 0),
        completion=int(getattr(usage, "completion_tokens", 0) or 0),
        total=int(getattr(usage, "total_tokens", 0) or 0),
    )


def _run_tool(
    registry: dict[str, Tool],
    name: str,
    args: dict[str, Any],
    turn: int,
    emit: EventCallback,
) -> str:
    """Run one tool, emitting ToolStart/ToolEnd and timing the call."""
    start = time.perf_counter()
    emit(ToolStart(turn=turn, tool=name, args=args))
    try:
        result = registry[name].run(**args)
    except Exception:
        emit(
            ToolEnd(turn=turn, tool=name, is_error=True, elapsed_ms=_elapsed_ms(start))
        )
        raise
    emit(
        ToolEnd(
            turn=turn,
            tool=name,
            is_error=result.startswith("error:"),
            elapsed_ms=_elapsed_ms(start),
        )
    )
    return result


def run_agent(
    prompt: str,
    tools: dict[str, Tool] | None = None,
    system: str = DEFAULT_SYSTEM,
    max_turns: int = DEFAULT_MAX_TURNS,
    trace: list[dict[str, Any]] | None = None,
    history: list[dict[str, Any]] | None = None,
    on_event: EventCallback | None = None,
) -> str:
    """Run the agent loop for one prompt and return the final text reply.

    The loop stops when the model returns a message with no tool calls, or when
    ``max_turns`` is reached (the safety backstop against infinite loops). When a
    ``trace`` list is passed, each tool call is appended to it as
    ``{"turn", "tool", "args"}`` so callers (e.g. evals) can inspect the
    trajectory. ``history`` holds prior conversation turns to replay before the
    new prompt (multi-turn memory). ``on_event`` receives lifecycle events for
    logging, usage tracking, and tracing; the loop itself stays free of those
    concerns.
    """
    registry = default_tools() if tools is None else tools
    emit: EventCallback = on_event or _ignore
    messages: list[dict[str, Any]] = [
        *(history or []),
        {"role": "user", "content": prompt},
    ]
    run_start = time.perf_counter()
    usage_total = Usage()
    emit(RunStart(model=MODEL, max_turns=max_turns, prompt=prompt))

    for turn in range(max_turns):
        emit(TurnStart(turn=turn))
        response = completion(
            model=MODEL,
            messages=[{"role": "system", "content": system}, *messages],
            tools=[tool.schema for tool in registry.values()],
        )
        message = response.choices[0].message
        messages.append(message.model_dump())
        usage = _usage_from_response(response)
        usage_total = usage_total + usage
        emit(LlmEnd(turn=turn, usage=usage, has_tool_calls=bool(message.tool_calls)))

        if not message.tool_calls:
            emit(
                RunEnd(
                    turns_used=turn + 1,
                    stop_reason="final",
                    usage_total=usage_total,
                    elapsed_ms=_elapsed_ms(run_start),
                )
            )
            return message.content or ""

        for call in message.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments or "{}")
            if trace is not None:
                trace.append({"turn": turn, "tool": name, "args": args})
            result = _run_tool(registry, name, args, turn, emit)
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": result}
            )

    emit(
        RunEnd(
            turns_used=max_turns,
            stop_reason="max_turns",
            usage_total=usage_total,
            elapsed_ms=_elapsed_ms(run_start),
        )
    )
    return "(max turns reached)"
