"""The agent loop: call the model, run any tools it requests, repeat until done."""

import json
import logging
from typing import Any

from litellm import completion

from agent.tools import Tool, default_tools
from config import MODEL

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM = "You are a helpful assistant. Use the provided tools when they help."
DEFAULT_MAX_TURNS = 10


def run_agent(
    prompt: str,
    tools: dict[str, Tool] | None = None,
    system: str = DEFAULT_SYSTEM,
    max_turns: int = DEFAULT_MAX_TURNS,
    trace: list[dict[str, Any]] | None = None,
    history: list[dict[str, Any]] | None = None,
) -> str:
    """Run the agent loop for one prompt and return the final text reply.

    The loop stops when the model returns a message with no tool calls, or when
    ``max_turns`` is reached (the safety backstop against infinite loops). When a
    ``trace`` list is passed, each tool call is appended to it as
    ``{"turn", "tool", "args"}`` so callers (e.g. evals) can inspect the
    trajectory. ``history`` holds prior conversation turns to replay before the
    new prompt (multi-turn memory).
    """
    registry = default_tools() if tools is None else tools
    messages: list[dict[str, Any]] = [
        *(history or []),
        {"role": "user", "content": prompt},
    ]
    logger.info("[REQUEST] prompt=%r max_turns=%d", prompt, max_turns)

    for turn in range(max_turns):
        logger.info("[THINKING] turn=%d", turn)
        response = completion(
            model=MODEL,
            messages=[{"role": "system", "content": system}, *messages],
            tools=[tool.schema for tool in registry.values()],
        )
        message = response.choices[0].message
        messages.append(message.model_dump())

        if not message.tool_calls:
            logger.info("[RESPONSE] turn=%d final", turn)
            return message.content or ""

        for call in message.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments or "{}")
            logger.info("[TOOL_CALL] turn=%d tool=%s args=%s", turn, name, args)
            if trace is not None:
                trace.append({"turn": turn, "tool": name, "args": args})
            result = registry[name].run(**args)
            logger.info("[TOOL_RESPONSE] turn=%d tool=%s", turn, name)
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": result}
            )

    logger.info("[RESPONSE] max turns reached")
    return "(max turns reached)"
