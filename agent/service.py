"""Shared orchestration for the HTTP endpoints: run one prompt with session memory.

Factors the body of [main.py](../main.py) so the blocking ``POST /chat`` and the
streaming ``POST /chat/stream`` share exactly one run path. Adds a session-id
generator for fresh web sessions and a per-session lock so concurrent requests
against the same ``.sessions/<id>.json`` cannot interleave their writes. Unlike
the CLI, ``run_prompt`` returns ``(answer, usage)`` instead of logging the answer.
"""

import random
import string
import threading
import time
from pathlib import Path

from agent.events import Event, EventCallback, RunEnd, Usage, fan_out
from agent.loop import run_agent
from agent.memory import (
    SESSIONS_DIR,
    append_turn,
    load_session,
    maybe_summarize,
    save_session,
)
from agent.observers import LoggingSubscriber, UsageTracker
from agent.prompts import compose_system_prompt
from agent.skills import build_skill_tool
from agent.tools import build_tools
from agent.tracing import build_tracer
from agent.workspace import Workspace
from config import PHOENIX_OTLP_ENDPOINT, TRACING_ENABLED

_BASE36 = string.digits + string.ascii_lowercase

_session_locks_guard = threading.Lock()
_session_locks: dict[str, threading.Lock] = {}


def _base36(value: int) -> str:
    """Encode a non-negative integer as a base36 (``0-9a-z``) string."""
    if value == 0:
        return "0"
    digits: list[str] = []
    while value:
        value, remainder = divmod(value, 36)
        digits.append(_BASE36[remainder])
    return "".join(reversed(digits))


def new_session_id() -> str:
    """Generate a fresh web session id like ``web-<base36 ms>-<rand>``."""
    timestamp = _base36(int(time.time() * 1000))
    suffix = "".join(random.choices(_BASE36, k=4))
    return f"web-{timestamp}-{suffix}"


def _session_lock(session_id: str) -> threading.Lock:
    """Return the process-wide lock for a session id, creating it on first use."""
    with _session_locks_guard:
        lock = _session_locks.get(session_id)
        if lock is None:
            lock = threading.Lock()
            _session_locks[session_id] = lock
        return lock


class _UsageCollector:
    """Capture the run's total token usage from the terminal ``RunEnd`` event."""

    def __init__(self) -> None:
        self.total = Usage()

    def __call__(self, event: Event) -> None:
        """Record the summed usage once the run finishes."""
        if isinstance(event, RunEnd):
            self.total = event.usage_total


def run_prompt(
    prompt: str,
    session_id: str,
    on_event: EventCallback | None = None,
    sessions_dir: Path = SESSIONS_DIR,
) -> tuple[str, Usage]:
    """Run one prompt through the agent with session memory; return (answer, usage).

    Mirrors [main.py](../main.py) (load the session, compose the prompt inside an
    ephemeral workspace, run the loop, persist the turns) but is reusable by both
    HTTP endpoints. The caller's ``on_event`` is fanned out alongside the default
    logging / usage / opt-in tracing subscribers so a streaming client sees the
    same lifecycle events; a tiny inline collector captures the run's total token
    usage. A per-session lock serializes writes to the session file.
    """
    with _session_lock(session_id):
        session = load_session(session_id, sessions_dir)
        collector = _UsageCollector()
        subscribers: list[EventCallback] = [
            LoggingSubscriber(),
            UsageTracker(),
            collector,
        ]
        tracer = build_tracer(enabled=TRACING_ENABLED, endpoint=PHOENIX_OTLP_ENDPOINT)
        if tracer is not None:
            subscribers.append(tracer)
        if on_event is not None:
            subscribers.append(on_event)
        emit = fan_out(subscribers)

        skill_tool = build_skill_tool()
        with Workspace.create() as workspace:
            tools = build_tools(workspace.root)
            tools[skill_tool.name] = skill_tool
            system = compose_system_prompt(
                workspace_root=workspace.root, summary=session.summary
            )
            answer = run_agent(
                prompt,
                tools=tools,
                system=system,
                history=list(session.turns),
                on_event=emit,
            )

        append_turn(session, "user", prompt)
        append_turn(session, "assistant", answer)
        maybe_summarize(session)
        save_session(session, sessions_dir)
        return answer, collector.total
