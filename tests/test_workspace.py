"""Unit tests for the ephemeral workspace."""

from agent.workspace import Workspace


def test_create_makes_directory() -> None:
    ws = Workspace.create()
    try:
        assert ws.root.is_dir()
    finally:
        ws.destroy()


def test_destroy_removes_directory() -> None:
    ws = Workspace.create()
    ws.destroy()
    assert not ws.root.exists()


def test_context_manager_cleans_up() -> None:
    with Workspace.create() as ws:
        root = ws.root
        assert root.is_dir()
    assert not root.exists()
