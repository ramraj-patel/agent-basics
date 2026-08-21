"""Ephemeral per-run scratch directory for the agent's file tools."""

import shutil
import tempfile
from pathlib import Path
from types import TracebackType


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
        shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self) -> "Workspace":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.destroy()
