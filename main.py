"""CLI entry: run one prompt through the agent loop in a workspace, log the reply."""

import logging
import sys

from agent.loop import DEFAULT_SYSTEM, run_agent
from agent.skills import build_skill_tool, system_prompt_with_skills
from agent.tools import build_tools
from agent.workspace import Workspace

logger = logging.getLogger(__name__)


def main() -> None:
    """Parse the CLI prompt, run the agent in an ephemeral workspace, log the reply."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    if len(sys.argv) < 2:
        logger.error('usage: python main.py "your prompt"')
        raise SystemExit(1)

    skill_tool = build_skill_tool()
    system = system_prompt_with_skills(DEFAULT_SYSTEM)
    with Workspace.create() as workspace:
        tools = build_tools(workspace.root)
        tools[skill_tool.name] = skill_tool
        answer = run_agent(sys.argv[1], tools=tools, system=system)
    logger.info("%s", answer)


if __name__ == "__main__":
    main()
