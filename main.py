"""CLI entry: run one prompt through the agent loop and log the reply."""

import logging
import sys

from agent.loop import run_agent

logger = logging.getLogger(__name__)


def main() -> None:
    """Parse the CLI prompt, run the agent loop, and log the reply."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    if len(sys.argv) < 2:
        logger.error('usage: python main.py "your prompt"')
        raise SystemExit(1)

    logger.info("%s", run_agent(sys.argv[1]))


if __name__ == "__main__":
    main()
