"""Run limit tests: refusing work cleanly, and never losing a slot."""

import asyncio
import logging
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import server
from agent.events import Usage
from agent.limiter import RunLimiter, ServerBusyError, SessionBusyError


class _Runs:
    """Stand in for ``run_prompt``: each run lasts until ``finish`` is set."""

    def __init__(self) -> None:
        self.finish = threading.Event()
        self.started = threading.Semaphore(0)
        self.completed: list[str] = []

    def __call__(self, prompt: str, session_id: str, *_: Any) -> tuple[str, Usage]:
        self.started.release()
        if prompt == "fail":
            raise RuntimeError("boom")
        assert self.finish.wait(10)
        self.completed.append(session_id)
        return "ok", Usage()


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Runs]:
    fake = _Runs()
    monkeypatch.setattr(server, "run_prompt", fake)
    monkeypatch.setattr(server, "MAX_CONCURRENT_RUNS", 2)
    monkeypatch.setattr(server, "SLOT_WAIT_S", 0.2)
    yield fake
    fake.finish.set()


def _post(client: TestClient, session: str, path: str = "/chat") -> Any:
    return client.post(path, json={"prompt": "x", "session_id": session})


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_run_past_the_limit_is_refused_until_a_slot_is_free(
    runs: _Runs, path: str
) -> None:
    with (
        TestClient(server.app, base_url="http://localhost") as client,
        ThreadPoolExecutor() as pool,
    ):
        active = [pool.submit(_post, client, name) for name in ("a", "b")]
        for _ in active:
            assert runs.started.acquire(timeout=5)

        refused = _post(client, "c", path)
        assert refused.status_code == 503
        assert int(refused.headers["Retry-After"]) > 0
        assert "busy" in refused.json()["detail"]

        runs.finish.set()
        assert [run.result().status_code for run in active] == [200, 200]
        assert _post(client, "c", path).status_code == 200


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_second_message_to_a_busy_session_is_refused_at_once(
    runs: _Runs, path: str
) -> None:
    with (
        TestClient(server.app, base_url="http://localhost") as client,
        ThreadPoolExecutor() as pool,
    ):
        first = pool.submit(_post, client, "a")
        assert runs.started.acquire(timeout=5)

        refused = _post(client, "a", path)
        assert refused.status_code == 409
        assert "already running" in refused.json()["detail"]

        runs.finish.set()
        assert first.result().status_code == 200
        assert _post(client, "a", path).status_code == 200


def test_failed_runs_give_their_slots_back(runs: _Runs) -> None:
    runs.finish.set()
    with TestClient(
        server.app, base_url="http://localhost", raise_server_exceptions=False
    ) as client:
        for _ in range(3):
            body = {"prompt": "fail", "session_id": "a"}
            assert client.post("/chat", json=body).status_code == 500
        assert _post(client, "a").status_code == 200


def test_server_waits_for_a_run_nobody_is_reading(
    runs: _Runs, monkeypatch: pytest.MonkeyPatch
) -> None:
    flushed_after: list[list[str]] = []
    monkeypatch.setattr(
        server, "flush_tracing", lambda: flushed_after.append(list(runs.completed))
    )
    with TestClient(server.app, base_url="http://localhost") as client:
        limiter = server.app.state.limiter
        assert client.portal is not None
        client.portal.call(limiter.start, "a", lambda: runs("x", "a"))
        threading.Timer(0.3, runs.finish.set).start()
    assert flushed_after == [["a"]], "traces are sent after the last run ends"


def _limiter_test(test: Callable[[RunLimiter], Any], wait: float = 0.1) -> None:
    async def main() -> None:
        await test(RunLimiter(limit=1, slot_wait_s=wait))

    asyncio.run(main())


def test_abandoned_run_keeps_its_slot_until_it_ends() -> None:
    finish = threading.Event()

    async def test(limiter: RunLimiter) -> None:
        run = await limiter.start("a", lambda: finish.wait(10))
        run.cancel()
        await asyncio.sleep(0)
        with pytest.raises(SessionBusyError):
            await limiter.start("a", lambda: None)
        with pytest.raises(ServerBusyError):
            await limiter.start("b", lambda: None)

        finish.set()
        assert await (await limiter.start("b", lambda: "ok")) == "ok"
        assert await (await limiter.start("a", lambda: "ok")) == "ok"

    _limiter_test(test, wait=2)


def test_giving_up_while_waiting_frees_the_session() -> None:
    finish = threading.Event()

    async def test(limiter: RunLimiter) -> None:
        run = await limiter.start("a", lambda: finish.wait(10))
        waiting = asyncio.create_task(limiter.start("b", lambda: None))
        await asyncio.sleep(0.01)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        finish.set()
        await run
        assert await (await limiter.start("b", lambda: "ok")) == "ok"

    _limiter_test(test, wait=5)


def test_shutdown_stops_waiting_at_its_deadline() -> None:
    finish = threading.Event()

    async def test(limiter: RunLimiter) -> None:
        await limiter.start("a", lambda: finish.wait(10))
        started = time.monotonic()
        await limiter.drain(timeout=0.2)
        assert time.monotonic() - started < 2
        finish.set()

    _limiter_test(test)


def _load_limit(value: str) -> subprocess.CompletedProcess[str]:
    """Import config in a new process with ``value`` as the setting."""
    return subprocess.run(
        [sys.executable, "-c", "import config; print(config.MAX_CONCURRENT_RUNS)"],
        cwd=Path(__file__).resolve().parent.parent,
        env={"MODEL": "m", "MAX_CONCURRENT_RUNS": value},
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(("value", "limit"), [("3", "3"), ("", "4")])
def test_limit_setting_is_used(value: str, limit: str) -> None:
    assert _load_limit(value).stdout.strip() == limit


@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_bad_limit_setting_is_explained(value: str) -> None:
    assert "MAX_CONCURRENT_RUNS must be a whole number" in _load_limit(value).stderr


def test_names_that_share_a_session_file_share_one_run() -> None:
    finish = threading.Event()

    async def test(limiter: RunLimiter) -> None:
        run = await limiter.start("Demo", lambda: finish.wait(10))
        with pytest.raises(SessionBusyError):
            await limiter.start("demo", lambda: None)
        finish.set()
        await run
        assert await (await limiter.start("demo", lambda: "ok")) == "ok"

    _limiter_test(test, wait=2)


def test_run_that_cannot_start_gives_everything_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def test(limiter: RunLimiter) -> None:
        def no_threads(*_: Any) -> Any:
            raise RuntimeError("can't start new thread")

        with monkeypatch.context() as patch:
            patch.setattr(limiter._pool, "submit", no_threads)
            with pytest.raises(RuntimeError):
                await limiter.start("a", lambda: None)
        assert await (await limiter.start("a", lambda: "ok")) == "ok"

    _limiter_test(test)


def test_shutdown_reports_runs_it_left_behind(caplog: pytest.LogCaptureFixture) -> None:
    finish = threading.Event()

    async def test(limiter: RunLimiter) -> None:
        await limiter.start("a", lambda: finish.wait(10))
        await limiter.drain(timeout=0.1)
        finish.set()

    with caplog.at_level(logging.WARNING):
        _limiter_test(test)
    assert "1 run(s) still active" in caplog.text


def test_server_stops_within_the_documented_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    options: dict[str, Any] = {}
    monkeypatch.setattr("server.uvicorn.run", lambda _app, **kw: options.update(kw))
    server.main()
    assert options["timeout_graceful_shutdown"] + server.SHUTDOWN_WAIT_S <= 10
    assert server.SLOT_WAIT_S <= 5, "a refused request is told soon"
