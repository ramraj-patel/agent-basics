"""Unit tests for tools — run without any LLM."""

from agent.tools import default_tools, get_time


def test_get_time_returns_utc_string() -> None:
    result = get_time.run()
    assert result.endswith("UTC")
    assert len(result) > len("UTC")


def test_get_time_schema_shape() -> None:
    schema = get_time.schema
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "get_time"
    assert schema["function"]["parameters"]["type"] == "object"


def test_default_tools_registry() -> None:
    registry = default_tools()
    assert set(registry) == {"get_time"}
