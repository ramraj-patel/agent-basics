"""Unit tests for tools — run without any LLM."""

from pathlib import Path

from agent.tools import build_tools, default_tools, get_time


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


def test_build_tools_registry(tmp_path: Path) -> None:
    tools = build_tools(tmp_path)
    assert set(tools) == {"get_time", "bash", "read", "write", "edit"}


def test_write_then_read_roundtrip(tmp_path: Path) -> None:
    tools = build_tools(tmp_path)
    tools["write"].run(path="notes/hello.txt", content="hi there")
    assert tools["read"].run(path="notes/hello.txt") == "hi there"


def test_edit_replaces_first_occurrence(tmp_path: Path) -> None:
    tools = build_tools(tmp_path)
    tools["write"].run(path="f.txt", content="foo foo")
    tools["edit"].run(path="f.txt", old="foo", new="bar")
    assert tools["read"].run(path="f.txt") == "bar foo"


def test_read_missing_file_returns_error(tmp_path: Path) -> None:
    tools = build_tools(tmp_path)
    assert tools["read"].run(path="nope.txt").startswith("error:")


def test_traversal_via_tool_returns_error(tmp_path: Path) -> None:
    tools = build_tools(tmp_path)
    result = tools["write"].run(path="../escape.txt", content="x")
    assert result.startswith("error:")
    assert not (tmp_path.parent / "escape.txt").exists()


def test_bash_runs_in_workspace(tmp_path: Path) -> None:
    tools = build_tools(tmp_path)
    tools["write"].run(path="a.txt", content="data")
    assert "a.txt" in tools["bash"].run(command="ls")


def test_bash_blocks_dangerous_command(tmp_path: Path) -> None:
    tools = build_tools(tmp_path)
    assert tools["bash"].run(command="rm -rf /").startswith("error:")


def test_bash_times_out(tmp_path: Path) -> None:
    tools = build_tools(tmp_path, bash_timeout=1)
    assert tools["bash"].run(command="sleep 3").startswith("error: command timed out")
