"""HTTP endpoint tests using FastAPI's TestClient — model stubbed, no network."""

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

import server
from agent import loop


class _FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content
        self.tool_calls: list[Any] | None = None

    def model_dump(self) -> dict[str, Any]:
        return {"role": "assistant", "content": self.content}


class _FakeUsage:
    def __init__(self, prompt: int, completion: int, total: int) -> None:
        self.prompt_tokens = prompt
        self.completion_tokens = completion
        self.total_tokens = total
        self.prompt_tokens_details = SimpleNamespace(cached_tokens=1)


class _FakeChoice:
    def __init__(self, message: _FakeMessage) -> None:
        self.message = message


class _FakeResponse:
    def __init__(self, message: _FakeMessage, usage: _FakeUsage) -> None:
        self.choices = [_FakeChoice(message)]
        self.usage = usage


def _always_final(*_args: Any, **_kwargs: Any) -> _FakeResponse:
    """A deterministic completion() that answers 'ok' with fixed token usage."""
    return _FakeResponse(_FakeMessage("ok"), _FakeUsage(2, 3, 5))


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[TestClient]:
    monkeypatch.setattr(loop, "completion", _always_final)
    monkeypatch.setattr(server, "SESSIONS_DIR", tmp_path)
    with TestClient(server.app, base_url="http://localhost") as test_client:
        yield test_client


def test_chat_returns_answer_and_usage(client: TestClient) -> None:
    response = client.post("/chat", json={"prompt": "hi", "session_id": "srv-chat"})

    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == "srv-chat"
    assert body["answer"] == "ok"
    assert body["usage"] == {
        "prompt": 2,
        "completion": 3,
        "total": 5,
        "cached": 1,
    }


def test_chat_generates_session_id_when_absent(client: TestClient) -> None:
    body = client.post("/chat", json={"prompt": "hi"}).json()
    assert body["session_id"].startswith("web-")


def test_sessions_list_and_detail_shapes(client: TestClient) -> None:
    client.post("/chat", json={"prompt": "hi", "session_id": "srv-list"})

    rows = client.get("/sessions").json()
    assert any(row["session_id"] == "srv-list" for row in rows)
    row = next(row for row in rows if row["session_id"] == "srv-list")
    assert row["turn_count"] == 2
    assert row["summary_present"] is False

    detail = client.get("/sessions/srv-list").json()
    assert detail["session_id"] == "srv-list"
    assert detail["summary"] == ""
    assert detail["turns"] == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok"},
    ]


def test_chat_stream_ends_with_done_frame(client: TestClient) -> None:
    with client.stream(
        "POST", "/chat/stream", json={"prompt": "hi", "session_id": "srv-stream"}
    ) as response:
        assert response.status_code == 200
        text = "".join(response.iter_text())

    frames = [frame for frame in text.split("\n\n") if frame.strip()]
    assert frames[0].startswith("event: run_start")
    assert frames[-1].startswith("event: done")

    data_line = next(
        line for line in frames[-1].splitlines() if line.startswith("data:")
    )
    payload = json.loads(data_line[len("data:") :].strip())
    assert payload["session_id"] == "srv-stream"
    assert payload["answer"] == "ok"
    assert payload["usage"]["total"] == 5
    assert payload["usage"]["cached"] == 1
