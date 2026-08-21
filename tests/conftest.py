"""Test configuration: ensure MODEL is set before importing agent modules."""

import os

os.environ.setdefault("MODEL", "vertex_ai/gemini-2.5-flash")
