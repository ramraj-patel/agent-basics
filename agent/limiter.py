"""Limit how many runs are active, and allow one run per session at a time.

A run holds its slot until it really ends. A client that disconnects does not stop
its run, so freeing the slot then would let more runs start than the limit allows.

Learning path: Stage 10 (docs/LEARNING_PATH.md).
"""

import asyncio
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

T = TypeVar("T")

logger = logging.getLogger(__name__)


class SessionBusyError(Exception):
    """The session already has a run; the message is safe to show to a user."""


class ServerBusyError(Exception):
    """Every slot stayed in use; the message is safe to show to a user."""


class RunLimiter:
    """Start blocking runs on a thread pool sized to the limit.

    Belongs to one event loop. Its state changes only there, so it needs no lock.
    """

    def __init__(self, limit: int, slot_wait_s: float) -> None:
        self._slots = asyncio.Semaphore(limit)
        self._slot_wait_s = slot_wait_s
        self._pool = ThreadPoolExecutor(limit, thread_name_prefix="agent-run")
        self._sessions: set[str] = set()
        self._runs: set[asyncio.Future[Any]] = set()

    async def start(self, session_id: str, run: Callable[[], T]) -> asyncio.Future[T]:
        """Start ``run``, or raise if its session or the server is busy.

        The session is claimed first, so a second message to it never takes a slot.
        Cancelling the returned future does not stop the run or free its slot.
        """
        # Names that differ only by case share one file on macOS.
        session_id = session_id.casefold()
        if session_id in self._sessions:
            raise SessionBusyError("This session is already running a message.")
        self._sessions.add(session_id)
        try:
            await asyncio.wait_for(self._slots.acquire(), self._slot_wait_s)
        except TimeoutError:
            self._sessions.discard(session_id)
            raise ServerBusyError("The server is busy. Try again shortly.") from None
        except asyncio.CancelledError:
            self._sessions.discard(session_id)
            raise

        def release(ended: asyncio.Future[T]) -> None:
            self._runs.discard(ended)
            self._sessions.discard(session_id)
            self._slots.release()

        try:
            active = asyncio.get_running_loop().run_in_executor(self._pool, run)
        except RuntimeError:  # no thread could be started
            self._sessions.discard(session_id)
            self._slots.release()
            raise
        self._runs.add(active)
        active.add_done_callback(release)
        return asyncio.shield(active)

    async def drain(self, timeout: float) -> None:
        """Wait for active runs to end, up to ``timeout`` seconds."""
        if self._runs:
            await asyncio.wait(self._runs, timeout=timeout)
        if self._runs:
            logger.warning(
                "[RESPONSE] stopping: %d run(s) still active", len(self._runs)
            )
        self._pool.shutdown(wait=False)
