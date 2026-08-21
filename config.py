"""Load environment configuration and expose runtime settings."""

import os

from dotenv import load_dotenv

load_dotenv()

MODEL = os.environ.get("MODEL")
if not MODEL:
    raise RuntimeError(
        "MODEL is not set. Copy .env.example to .env and set MODEL "
        "(e.g. vertex_ai/gemini-2.5-flash)."
    )
