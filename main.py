"""CLI entry: run one prompt through the agent loop with persistent session memory."""

import argparse
import logging
import sys

from agent.events import EventCallback, fan_out
from agent.loop import run_agent
from agent.memory import append_turn, load_session, maybe_summarize, save_session
from agent.observers import LoggingSubscriber, UsageTracker
from agent.prompts import compose_system_prompt
from agent.skills import build_skill_tool
from agent.tools import build_tools
from agent.tracing import build_tracer
from agent.workspace import Workspace
from config import PHOENIX_OTLP_ENDPOINT, TRACING_ENABLED

logger = logging.getLogger(__name__)


def main() -> None:
    """Run one prompt in a workspace, threading a persistent session through it."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    parser = argparse.ArgumentParser(description="Run one prompt through the agent.")
    parser.add_argument("prompt", help="the user prompt to run")
    parser.add_argument(
        "--session",
        default="default",
        help="session name for persistent memory (default: 'default')",
    )
    args = parser.parse_args()

    session = load_session(args.session)
    subscribers: list[EventCallback] = [LoggingSubscriber(), UsageTracker()]
    tracer = build_tracer(enabled=TRACING_ENABLED, endpoint=PHOENIX_OTLP_ENDPOINT)
    if tracer is not None:
        subscribers.append(tracer)
    on_event = fan_out(subscribers)

    skill_tool = build_skill_tool()
    with Workspace.create() as workspace:
        tools = build_tools(workspace.root)
        tools[skill_tool.name] = skill_tool
        system = compose_system_prompt(
            workspace_root=workspace.root, summary=session.summary
        )
        answer = run_agent(
            args.prompt,
            tools=tools,
            system=system,
            history=list(session.turns),
            on_event=on_event,
        )

    append_turn(session, "user", args.prompt)
    append_turn(session, "assistant", answer)
    maybe_summarize(session)
    save_session(session)
    logger.info("%s", answer)


if __name__ == "__main__":
    main()
