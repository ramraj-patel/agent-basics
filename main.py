"""CLI entry: run one prompt through the agent loop with persistent session memory.

Learning path: Stage 0 (docs/LEARNING_PATH.md).
"""

import argparse
import logging
import sys

from agent.memory import InvalidSessionIdError
from agent.providers import ProviderError
from agent.sandbox import SandboxUnavailableError
from agent.service import run_prompt

logger = logging.getLogger(__name__)


def main() -> None:
    """Run one prompt, threading a persistent session through it."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    parser = argparse.ArgumentParser(description="Run one prompt through the agent.")
    parser.add_argument("prompt", help="the user prompt to run")
    parser.add_argument(
        "--session",
        default="default",
        help="session name for persistent memory (default: 'default')",
    )
    args = parser.parse_args()

    try:
        answer, _usage = run_prompt(args.prompt, args.session)
    except InvalidSessionIdError as exc:
        parser.error(str(exc))
    except (ProviderError, SandboxUnavailableError) as exc:
        logger.error("[RESPONSE] %s", exc)
        sys.exit(1)
    logger.info("%s", answer)


if __name__ == "__main__":
    main()
