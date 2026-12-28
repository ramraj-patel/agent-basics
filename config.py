"""Load environment configuration and expose runtime settings.

Learning path: Stage 10 (docs/LEARNING_PATH.md).
"""

import os

from dotenv import load_dotenv

load_dotenv()

_MODEL = os.environ.get("MODEL")
if not _MODEL:
    raise RuntimeError(
        "MODEL is not set. Copy .env.example to .env and set MODEL "
        "(e.g. vertex_ai/gemini-2.5-flash)."
    )
MODEL: str = _MODEL


def _positive_int(name: str, default: int) -> int:
    """Read a setting that must be a whole number of at least 1."""
    raw = os.environ.get(name) or str(default)
    if not raw.isdecimal() or int(raw) < 1:
        raise RuntimeError(f"{name} must be a whole number of at least 1, not {raw!r}.")
    return int(raw)


# Runs the server allows at once. Each can use a sandbox of 1 CPU and 512 MB.
MAX_CONCURRENT_RUNS = _positive_int("MAX_CONCURRENT_RUNS", 4)

TRACING_ENABLED = os.environ.get("TRACING_ENABLED", "").lower() in (
    "1",
    "true",
    "yes",
    "on",
)
PHOENIX_OTLP_ENDPOINT = os.environ.get(
    "PHOENIX_OTLP_ENDPOINT", "http://localhost:6006/v1/traces"
)
