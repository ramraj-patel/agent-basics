"""CLI entry: run one prompt through the agent loop and print the reply."""

import logging
import sys

from agent.loop import run_agent


def main() -> None:
    """Parse the CLI prompt, run the agent loop, and print the reply."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    if len(sys.argv) < 2:
        print('usage: python main.py "your prompt"', file=sys.stderr)
        raise SystemExit(1)

    print(run_agent(sys.argv[1]))


if __name__ == "__main__":
    main()
