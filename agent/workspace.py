"""Ephemeral per-run scratch directory for the agent's file tools.

Learning path: Stage 2 (docs/LEARNING_PATH.md).
"""

import logging
import os
import shutil
import tempfile
from pathlib import Path
from types import TracebackType

logger = logging.getLogger(__name__)


def unlock_folders(root: Path) -> None:
    """Give the owner access to every folder under ``root``, not following links.

    Only safe while no command is running: one could swap a folder for a link.
    """
    root.chmod(0o700)
    for parent, folders, _files in os.walk(root):
        for folder in folders:
            path = Path(parent, folder)
            if not path.is_symlink():
                path.chmod(0o700)


class Workspace:
    """A temporary directory the agent may read and write within, then discard."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @classmethod
    def create(cls) -> "Workspace":
        """Create a fresh temporary workspace directory."""
        return cls(Path(tempfile.mkdtemp(prefix="agent-ws-")))

    def destroy(self) -> None:
        """Remove the workspace directory and everything inside it."""
        if self.root.exists():
            unlock_folders(self.root)
        shutil.rmtree(self.root, ignore_errors=True)
        if self.root.exists():
            logger.warning("[RESPONSE] could not remove workspace %s", self.root)

    def __enter__(self) -> "Workspace":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.destroy()
