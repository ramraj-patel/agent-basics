"""Shared orchestration: run one prompt with session memory.

The CLI, the blocking ``POST /chat`` and the streaming ``POST /chat/stream`` share
exactly one run path. Adds a session-id
generator for fresh web sessions and a per-session lock so concurrent requests
against the same ``.sessions/<id>.json`` cannot interleave their writes.

Learning path: Stage 6 (docs/LEARNING_PATH.md).
"""

import random
import string
import threading
import time
from pathlib import Path
from typing import Any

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
from agent.results import archive_results, results_index, write_results
from agent.sandbox import ensure_available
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


class _OutcomeCollector:
    """Capture the run's usage and stop reason from the terminal ``RunEnd`` event."""

    def __init__(self) -> None:
        self.total = Usage()
        self.stop_reason = ""

    def __call__(self, event: Event) -> None:
        """Record the outcome once the run finishes."""
        if isinstance(event, RunEnd):
            self.total = event.usage_total
            self.stop_reason = event.stop_reason


def run_prompt(
    prompt: str,
    session_id: str,
    on_event: EventCallback | None = None,
    sessions_dir: Path = SESSIONS_DIR,
) -> tuple[str, Usage]:
    """Run one prompt through the agent with session memory; return (answer, usage).

    Loads the session, composes the prompt inside an ephemeral workspace, runs the
    loop, and persists the turns and tool results. Only a finished answer is saved:
    a run that hits its turn limit leaves the session unchanged.

    The caller's ``on_event`` is fanned out alongside the default logging / usage /
    opt-in tracing subscribers so a streaming client sees the same lifecycle events.
    A per-session lock serializes writes to the session file.

    Raises ``SandboxUnavailableError`` before any model call when commands cannot be
    run in a container.
    """
    ensure_available()
    with _session_lock(session_id):
        session = load_session(session_id, sessions_dir)
        collector = _OutcomeCollector()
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
        trace: list[dict[str, Any]] = []
        with Workspace.create() as workspace:
            tools = build_tools(workspace.root)
            tools[skill_tool.name] = skill_tool
            write_results(session, workspace.root)
            system = compose_system_prompt(
                workspace_root=workspace.root,
                summary=session.summary,
                earlier_results=results_index(session),
            )
            answer = run_agent(
                prompt,
                tools=tools,
                system=system,
                trace=trace,
                history=list(session.turns),
                on_event=emit,
            )

        if collector.stop_reason == "final":
            append_turn(session, "user", prompt)
            append_turn(session, "assistant", answer)
            archive_results(session, prompt, trace)
            maybe_summarize(session)
            save_session(session, sessions_dir)
        return answer, collector.total
