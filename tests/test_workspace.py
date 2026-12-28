"""Unit tests for the ephemeral workspace."""

from pathlib import Path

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


def test_destroy_removes_locked_folders_but_leaves_linked_ones(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o500)
    ws = Workspace.create()
    locked = ws.root / "a" / "b"
    locked.mkdir(parents=True)
    (locked / "f").write_text("x")
    (ws.root / "link").symlink_to(outside)
    locked.chmod(0)
    locked.parent.chmod(0)

    ws.destroy()
    assert not ws.root.exists()
    assert outside.stat().st_mode & 0o777 == 0o500
