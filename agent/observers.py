"""Default event subscribers: phase-prefixed logging and token-usage tracking.

Learning path: Stage 5 (docs/LEARNING_PATH.md).
"""

import logging

from agent.events import (
    Event,
    LlmEnd,
    RunEnd,
    RunStart,
    ToolEnd,
    ToolStart,
    TurnStart,
    Usage,
)

logger = logging.getLogger(__name__)


class LoggingSubscriber:
    """Log the run as a phase-prefixed timeline (see docs/GUIDELINES.md section 5)."""

    def __call__(self, event: Event) -> None:
        """Emit one log line per lifecycle event, keyed by its phase prefix."""
        if isinstance(event, RunStart):
            logger.info(
                "[REQUEST] prompt=%r max_turns=%d", event.prompt, event.max_turns
            )
        elif isinstance(event, TurnStart):
            logger.info("[THINKING] turn=%d", event.turn)
        elif isinstance(event, ToolStart):
            logger.info(
                "[TOOL_CALL] turn=%d tool=%s args=%s",
                event.turn,
                event.tool,
                event.args,
            )
        elif isinstance(event, ToolEnd):
            logger.info(
                "[TOOL_RESPONSE] turn=%d tool=%s is_error=%s elapsed_ms=%.1f",
                event.turn,
                event.tool,
                event.is_error,
                event.elapsed_ms,
            )
        elif isinstance(event, RunEnd):
            logger.info(
                "[RESPONSE] turns_used=%d stop_reason=%s elapsed_ms=%.1f",
                event.turns_used,
                event.stop_reason,
                event.elapsed_ms,
            )


class UsageTracker:
    """Accumulate per-call token usage and log the run total on completion."""

    def __init__(self) -> None:
        self.total = Usage()

    def __call__(self, event: Event) -> None:
        """Reset on RunStart, accumulate on LlmEnd, log the total on RunEnd."""
        if isinstance(event, RunStart):
            self.total = Usage()
        elif isinstance(event, LlmEnd):
            self.total = self.total + event.usage
        elif isinstance(event, RunEnd):
            logger.info(
                "[USAGE] prompt=%d cached=%d completion=%d total=%d",
                self.total.prompt,
                self.total.cached,
                self.total.completion,
                self.total.total,
            )
