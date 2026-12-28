"""The agent loop: call the model, run any tools it requests, repeat until done.

Learning path: Stage 1 (docs/LEARNING_PATH.md).
"""

import json
import logging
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
from agent.providers import call_model
from agent.sandbox import SandboxUnavailableError
from agent.tools import Tool, cap_output, default_tools
from config import MODEL

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM = "You are a helpful assistant. Use the provided tools when they help."
DEFAULT_MAX_TURNS = 10
LAST_TURN_WARNING = (
    "This is your last turn. Answer now with the results you already have, say what "
    "is unfinished, and do not call any more tools."
)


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
    details = getattr(usage, "prompt_tokens_details", None)
    return Usage(
        prompt=int(getattr(usage, "prompt_tokens", 0) or 0),
        completion=int(getattr(usage, "completion_tokens", 0) or 0),
        total=int(getattr(usage, "total_tokens", 0) or 0),
        cached=int(getattr(details, "cached_tokens", 0) or 0),
    )


def _parse_args(raw: str | None) -> dict[str, Any]:
    """Decode a tool call's JSON arguments, which must form an object."""
    args = json.loads(raw or "{}")
    if not isinstance(args, dict):
        raise ValueError(f"expected a JSON object, got {type(args).__name__}")
    return args


def _replayable(message: dict[str, Any]) -> dict[str, Any]:
    """Return an assistant message whose tool-call arguments are all valid JSON.

    LiteLLM re-parses past arguments when it converts history for a provider, so
    replaying malformed ones would crash every later turn.
    """
    calls = []
    for call in message.get("tool_calls") or []:
        try:
            _parse_args(call["function"]["arguments"])
        except ValueError:
            call = {**call, "function": {**call["function"], "arguments": "{}"}}
        calls.append(call)
    return {**message, "tool_calls": calls} if calls else message


def _cache_request(model: str) -> dict[str, Any]:
    """Ask Anthropic to cache the prompt, so later turns re-read it cheaply.

    Anthropic caches only on request. Summaries and the eval judge do not ask:
    each is a single call, so nothing would read the cache back.
    """
    if model.startswith("anthropic/"):
        return {"cache_control": {"type": "ephemeral"}}
    return {}


def _execute(registry: dict[str, Tool], name: str, raw_args: str | None) -> str:
    """Run a tool, turning any failure into an ``error:`` result for the model.

    Losing the sandbox is the exception: the model cannot fix it, so it ends the run.
    """
    if name not in registry:
        return f"error: unknown tool {name!r}; available: {', '.join(registry)}"
    try:
        args = _parse_args(raw_args)
    except ValueError as exc:
        return f"error: invalid arguments for {name}: {exc}"
    try:
        return cap_output(registry[name].run(**args))
    except SandboxUnavailableError:
        raise
    except Exception as exc:
        # The tool boundary: the model can often fix its call, so no tool
        # other failure may end the run.
        logger.warning("[TOOL_RESPONSE] tool=%s raised", name, exc_info=True)
        return f"error: {type(exc).__name__}: {exc}"


def _run_tool(
    registry: dict[str, Tool],
    name: str,
    raw_args: str | None,
    turn: int,
    emit: EventCallback,
    trace: list[dict[str, Any]] | None,
) -> str:
    """Run one tool call, recording it and emitting ToolStart/ToolEnd."""
    try:
        args = _parse_args(raw_args)
    except ValueError:
        args = {}
    start = time.perf_counter()
    emit(ToolStart(turn=turn, tool=name, args=args))
    try:
        result = _execute(registry, name, raw_args)
    except SandboxUnavailableError:
        emit(
            ToolEnd(turn=turn, tool=name, is_error=True, elapsed_ms=_elapsed_ms(start))
        )
        raise
    if trace is not None:
        trace.append({"turn": turn, "tool": name, "args": args, "output": result})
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
    ``max_turns`` is reached (the safety backstop against infinite loops); the
    model is warned before its last turn (if it has more than one) so it can answer
    with what it has. When a
    ``trace`` list is passed, each tool call is appended to it as
    ``{"turn", "tool", "args", "output"}`` so callers (e.g. evals) can inspect the
    trajectory. ``history`` holds prior conversation turns to replay before the
    new prompt (multi-turn memory). ``on_event`` receives lifecycle events for
    logging, usage tracking, and tracing; the loop itself stays free of those
    concerns.

    Tool failures are returned to the model as ``error:`` results. A model call
    that cannot be recovered raises ``ProviderError``, and losing the sandbox raises
    ``SandboxUnavailableError``. ``RunEnd`` is emitted on
    every exit, with ``stop_reason`` ``final``, ``max_turns`` or ``error``.
    """
    registry = default_tools() if tools is None else tools
    emit: EventCallback = on_event or _ignore
    messages: list[dict[str, Any]] = [
        *(history or []),
        {"role": "user", "content": prompt},
    ]
    run_start = time.perf_counter()
    usage_total = Usage()
    turns_used = 0
    stop_reason = "error"
    emit(RunStart(model=MODEL, max_turns=max_turns, prompt=prompt))

    try:
        for turn in range(max_turns):
            turns_used = turn + 1
            emit(TurnStart(turn=turn))
            if turn > 0 and turns_used == max_turns:
                messages.append({"role": "user", "content": LAST_TURN_WARNING})
            response = call_model(
                completion,
                model=MODEL,
                messages=[{"role": "system", "content": system}, *messages],
                tools=[tool.schema for tool in registry.values()],
                **_cache_request(MODEL),
            )
            message = response.choices[0].message
            messages.append(_replayable(message.model_dump()))
            usage = _usage_from_response(response)
            usage_total = usage_total + usage
            emit(
                LlmEnd(turn=turn, usage=usage, has_tool_calls=bool(message.tool_calls))
            )

            if not message.tool_calls:
                stop_reason = "final"
                return message.content or ""

            for call in message.tool_calls:
                result = _run_tool(
                    registry,
                    call.function.name,
                    call.function.arguments,
                    turn,
                    emit,
                    trace,
                )
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": result}
                )

        stop_reason = "max_turns"
        return "(max turns reached)"
    finally:
        emit(
            RunEnd(
                turns_used=turns_used,
                stop_reason=stop_reason,
                usage_total=usage_total,
                elapsed_ms=_elapsed_ms(run_start),
            )
        )
