"""Load environment configuration and expose runtime settings."""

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

TRACING_ENABLED = os.environ.get("TRACING_ENABLED", "").lower() in (
    "1",
    "true",
    "yes",
    "on",
)
PHOENIX_OTLP_ENDPOINT = os.environ.get(
    "PHOENIX_OTLP_ENDPOINT", "http://localhost:6006/v1/traces"
)
