"""Stage 7 reliability tests: runs survive bad tool calls and provider errors."""

import json
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from google.auth.exceptions import RefreshError
from litellm import completion
from litellm.exceptions import (
    APIConnectionError,
    AuthenticationError,
    BadRequestError,
    ContextWindowExceededError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)

import main
import server
from agent import loop, memory, providers, service
from agent.events import Event, RunEnd, ToolEnd
from agent.providers import ProviderError, ProviderErrorKind
from agent.tools import MAX_OUTPUT_CHARS, build_tools, cap_output


class _Message:
    """A stand-in for LiteLLM's message, including its ``model_dump`` shape."""

    def __init__(
        self, content: str | None = None, call: tuple[str, str] | None = None
    ) -> None:
        self.content = content
        self.tool_calls = None
        if call is not None:
            function = SimpleNamespace(name=call[0], arguments=call[1])
            self.tool_calls = [SimpleNamespace(id="c1", function=function)]

    def model_dump(self) -> dict[str, Any]:
        calls = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            }
            for call in self.tool_calls or []
        ]
        return {
            "role": "assistant",
            "content": self.content,
            "tool_calls": calls or None,
        }


class _Model:
    """A scripted ``completion()``: returns messages, raises exceptions."""

    def __init__(self, *script: _Message | Exception) -> None:
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return SimpleNamespace(choices=[SimpleNamespace(message=step)])


def _error(kind: type[Exception]) -> Exception:
    return kind("raw provider detail", model="m", llm_provider="p")  # type: ignore[call-arg]


@pytest.fixture(autouse=True)
def _no_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(providers, "RETRY_DELAY_S", 0)


# --- bad tool calls -------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("no_such_tool", "{}"),
        ("bash", '{"command": '),
        ("bash", '["ls"]'),
        ("read", "{}"),
        ("read", '{"path": "blob.bin"}'),
    ],
    ids=["unknown-tool", "malformed-json", "non-object", "missing-arg", "binary-read"],
)
def test_bad_tool_call_becomes_error_result_and_run_continues(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, arguments: str
) -> None:
    (tmp_path / "blob.bin").write_bytes(b"\xff\xfe\x00")
    model = _Model(_Message(call=(name, arguments)), _Message("recovered"))
    monkeypatch.setattr(loop, "completion", model)
    events: list[Event] = []

    answer = loop.run_agent("x", tools=build_tools(tmp_path), on_event=events.append)

    assert answer == "recovered"
    result = model.requests[1]["messages"][-1]
    assert result["role"] == "tool"
    assert result["content"].startswith("error:")
    assert [e.is_error for e in events if isinstance(e, ToolEnd)] == [True]


@pytest.mark.parametrize("arguments", ['{"command": ', '["ls"]'])
def test_replayed_tool_call_arguments_are_always_a_json_object(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, arguments: str
) -> None:
    """LiteLLM re-parses past arguments, so bad ones would crash the next call."""
    model = _Model(_Message(call=("bash", arguments)), _Message("ok"))
    monkeypatch.setattr(loop, "completion", model)

    loop.run_agent("x", tools=build_tools(tmp_path))

    replayed = model.requests[1]["messages"][-2]["tool_calls"][0]["function"]
    assert json.loads(replayed["arguments"]) == {}


# --- tool output ----------------------------------------------------------


def test_cap_output_leaves_short_text_alone() -> None:
    text = "a" * MAX_OUTPUT_CHARS
    assert cap_output(text) == text


def test_cap_output_keeps_both_ends_and_says_what_was_cut() -> None:
    text = "START" + "x" * (MAX_OUTPUT_CHARS * 2) + "END"

    capped = cap_output(text)

    assert capped.startswith("START")
    assert capped.endswith("END")
    assert f"{len(text) - MAX_OUTPUT_CHARS} characters omitted" in capped
    assert len(capped) < MAX_OUTPUT_CHARS + 200


def test_large_tool_output_is_capped_before_reaching_the_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "big.txt").write_text("x" * (MAX_OUTPUT_CHARS * 3))
    model = _Model(_Message(call=("read", '{"path": "big.txt"}')), _Message("ok"))
    monkeypatch.setattr(loop, "completion", model)

    loop.run_agent("x", tools=build_tools(tmp_path))

    content = model.requests[1]["messages"][-1]["content"]
    assert "characters omitted" in content
    assert len(content) < MAX_OUTPUT_CHARS + 200


def test_bash_reports_nonzero_exit_even_with_output(tmp_path: Path) -> None:
    result = build_tools(tmp_path)["bash"].run(command="echo partial; exit 3")
    assert "partial" in result
    assert "(exit 3)" in result


def test_bash_success_output_has_no_exit_note(tmp_path: Path) -> None:
    assert build_tools(tmp_path)["bash"].run(command="echo fine") == "fine\n"


# --- turn limit -----------------------------------------------------------


def test_model_is_warned_only_before_its_last_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = ("get_time", "{}")
    model = _Model(_Message(call=call), _Message(call=call), _Message("best effort"))
    monkeypatch.setattr(loop, "completion", model)

    answer = loop.run_agent("x", max_turns=3)

    assert answer == "best effort"
    warned = [
        {"role": "user", "content": loop.LAST_TURN_WARNING} in request["messages"]
        for request in model.requests
    ]
    assert warned == [False, False, True]


def test_exhausted_run_is_not_saved_as_an_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def always_calls_tool(**_kwargs: Any) -> Any:
        message = _Message(call=("get_time", "{}"))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(loop, "completion", always_calls_tool)

    service.run_prompt("x", "exhausted", sessions_dir=tmp_path)

    assert memory.load_session("exhausted", tmp_path).turns == []


# --- provider errors ------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (RateLimitError, ProviderErrorKind.RATE_LIMIT),
        (Timeout, ProviderErrorKind.TIMEOUT),
        (ServiceUnavailableError, ProviderErrorKind.SERVER_ERROR),
        (ContextWindowExceededError, ProviderErrorKind.CONTEXT_LENGTH),
        (AuthenticationError, ProviderErrorKind.AUTH),
        (BadRequestError, ProviderErrorKind.INVALID_REQUEST),
        (RuntimeError, ProviderErrorKind.UNKNOWN),
    ],
)
def test_classifies_provider_errors(
    error: type[Exception], kind: ProviderErrorKind
) -> None:
    exc = RuntimeError("x") if error is RuntimeError else _error(error)
    assert providers.classify(exc) is kind


def test_anthropic_low_credit_is_an_access_error() -> None:
    """Anthropic reports an empty credit balance as a 400 invalid request."""
    exc = BadRequestError(
        "AnthropicException - Your credit balance is too low to access the "
        "Anthropic API.",
        model="m",
        llm_provider="anthropic",
    )
    assert providers.classify(exc) is ProviderErrorKind.AUTH


def test_vertex_permission_denied_is_an_access_error() -> None:
    """LiteLLM reports Vertex 403s (e.g. a spend cap) as BadRequestError."""
    exc = BadRequestError(
        'Vertex_aiException - {"error": {"code": 403, "status": "PERMISSION_DENIED"}}',
        model="m",
        llm_provider="vertex_ai",
    )
    assert providers.classify(exc) is ProviderErrorKind.AUTH


@pytest.mark.parametrize("error", [RateLimitError, Timeout, ServiceUnavailableError])
def test_transient_error_is_retried_once(
    monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    model = _Model(_error(error), _Message("ok"))
    monkeypatch.setattr(loop, "completion", model)

    assert loop.run_agent("x") == "ok"
    assert len(model.requests) == 2
    assert model.requests[0]["timeout"] == providers.REQUEST_TIMEOUT_S


@pytest.mark.parametrize(
    ("script", "attempts"),
    [
        ([RateLimitError, RateLimitError], 2),
        ([AuthenticationError], 1),
        ([ContextWindowExceededError], 1),
    ],
)
def test_unrecovered_error_ends_run_with_run_end(
    monkeypatch: pytest.MonkeyPatch, script: list[type[Exception]], attempts: int
) -> None:
    model = _Model(*[_error(kind) for kind in script])
    monkeypatch.setattr(loop, "completion", model)
    events: list[Event] = []

    with pytest.raises(ProviderError) as caught:
        loop.run_agent("x", on_event=events.append)

    assert len(model.requests) == attempts
    assert "raw provider detail" not in str(caught.value)
    ends = [e for e in events if isinstance(e, RunEnd)]
    assert [e.stop_reason for e in ends] == ["error"]
    assert events[-1] is ends[0]


class _Provider:
    """A local HTTP provider that always fails, to exercise the real clients."""

    def __init__(self) -> None:
        self.status = 500
        self.hits = 0
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                provider.hits += 1
                self.rfile.read(int(self.headers["Content-Length"]))
                body = b'{"error": {"type": "some_error", "message": "nope"}}'
                self.send_response(provider.status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                """Keep test output quiet."""

        self.http = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"

    def call(self, model: str, **extra: Any) -> ProviderErrorKind:
        request = {"api_base": self.url, "api_key": "fake", **extra}
        with pytest.raises(ProviderError) as caught:
            providers.call_model(
                completion,
                model=model,
                messages=[{"role": "user", "content": "x"}],
                **request,
            )
        return caught.value.kind


@pytest.fixture
def provider() -> Iterator[_Provider]:
    fake = _Provider()
    thread = threading.Thread(target=fake.http.serve_forever, daemon=True)
    thread.start()
    yield fake
    fake.http.shutdown()
    fake.http.server_close()
    thread.join()


_REAL_CLIENTS = ["anthropic/claude-opus-5-6", "openai/gpt-4o"]


@pytest.mark.parametrize("model", _REAL_CLIENTS)
def test_server_error_sends_exactly_two_requests(
    provider: _Provider, model: str
) -> None:
    """The provider client must not add retries of its own."""
    assert provider.call(model) is ProviderErrorKind.SERVER_ERROR
    assert provider.hits == 2


@pytest.mark.parametrize("model", _REAL_CLIENTS)
def test_forbidden_is_an_access_error_and_not_retried(
    provider: _Provider, model: str
) -> None:
    provider.status = 403
    assert provider.call(model) is ProviderErrorKind.AUTH
    assert provider.hits == 1


def test_missing_vertex_credentials_is_an_access_error(
    provider: _Provider, tmp_path: Path
) -> None:
    kind = provider.call(
        "vertex_ai/gemini-2.5-flash",
        vertex_credentials=str(tmp_path / "missing.json"),
        vertex_project="p",
        vertex_location="us-central1",
    )
    assert kind is ProviderErrorKind.AUTH


def test_expired_google_login_is_an_access_error() -> None:
    exc = _error(APIConnectionError)
    exc.__context__ = RefreshError("expired")  # type: ignore[no-untyped-call]
    assert providers.classify(exc) is ProviderErrorKind.AUTH


def test_network_failure_is_transient_but_a_wrapped_bug_is_not() -> None:
    """LiteLLM uses APIConnectionError for any exception it cannot map."""
    network, bug = _error(APIConnectionError), _error(APIConnectionError)
    network.__context__ = httpx.ConnectError("refused")
    bug.__context__ = TypeError("bug")
    assert providers.classify(network) is ProviderErrorKind.SERVER_ERROR
    assert providers.classify(bug) is ProviderErrorKind.UNKNOWN


def test_failed_summary_does_not_lose_the_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    turns = [{"role": "user", "content": str(i)} for i in range(6)]
    memory.save_session(memory.Session("s", turns=turns), tmp_path)
    monkeypatch.setattr(loop, "completion", _Model(_Message("the answer")))
    monkeypatch.setattr(memory, "completion", _Model(_error(AuthenticationError)))

    answer, _usage = service.run_prompt("q", "s", sessions_dir=tmp_path)

    assert answer == "the answer"
    saved = memory.load_session("s", tmp_path)
    assert len(saved.turns) == 8
    assert saved.turns[-1]["content"] == "the answer"


# --- session ids and HTTP -------------------------------------------------


@pytest.mark.parametrize(
    "session_id", ["../x", "a/b", "/etc/x", "", ".hidden", "x\n", "a" * 101]
)
def test_unsafe_session_id_is_rejected(tmp_path: Path, session_id: str) -> None:
    with pytest.raises(memory.InvalidSessionIdError):
        memory.session_path(session_id, tmp_path)


@pytest.mark.parametrize("session_id", ["default", "web-mt37jpli-s6ef", "a_b.1"])
def test_normal_session_id_is_accepted(tmp_path: Path, session_id: str) -> None:
    assert memory.session_path(session_id, tmp_path).parent == tmp_path


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[TestClient]:
    monkeypatch.setattr(server, "SESSIONS_DIR", tmp_path / "sessions")
    with TestClient(server.app, base_url="http://localhost") as test_client:
        yield test_client


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_http_rejects_unsafe_session_id(
    client: TestClient, tmp_path: Path, path: str
) -> None:
    response = client.post(path, json={"prompt": "x", "session_id": "../escaped"})
    assert response.status_code == 422
    assert not (tmp_path / "escaped.json").exists()


def test_http_session_detail_rejects_unsafe_id(client: TestClient) -> None:
    assert client.get("/sessions/.hidden").status_code == 422


def test_http_reports_provider_failure(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loop, "completion", _Model(_error(AuthenticationError)))
    response = client.post("/chat", json={"prompt": "x"})
    assert response.status_code == 502
    assert "raw provider detail" not in response.text


def test_stream_reports_provider_failure_after_run_end(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loop, "completion", _Model(_error(AuthenticationError)))
    text = client.post("/chat/stream", json={"prompt": "x"}).text
    names = [line for line in text.splitlines() if line.startswith("event:")]
    assert names[-2:] == ["event: run_end", "event: error"]
    assert "raw provider detail" not in text


def test_http_rejects_a_foreign_host(client: TestClient) -> None:
    """Blocks DNS rebinding: a web page must not reach the local agent."""
    response = client.get("/sessions", headers={"Host": "evil.example:8020"})
    assert response.status_code == 400


def test_stream_hides_unexpected_error_detail(
    client: TestClient, tmp_path: Path
) -> None:
    (tmp_path / "sessions").mkdir()
    (tmp_path / "sessions" / "broken.json").write_text("{bad")
    body = {"prompt": "x", "session_id": "broken"}
    text = client.post("/chat/stream", json=body).text
    assert "event: error" in text
    assert "The run failed unexpectedly" in text
    assert "property name" not in text


def test_every_listed_session_can_be_opened(client: TestClient, tmp_path: Path) -> None:
    folder = tmp_path / "sessions"
    memory.save_session(memory.Session("good"), folder)
    old = json.dumps({"session_id": "my project", "summary": "", "turns": []})
    (folder / "my project.json").write_text(old)
    (folder / "renamed.json").write_text(old)

    ids = {row["session_id"] for row in client.get("/sessions").json()}

    assert ids == {"good", "renamed"}
    assert all(client.get(f"/sessions/{name}").status_code == 200 for name in ids)


# --- command line ---------------------------------------------------------


@pytest.mark.parametrize(
    ("session_id", "code"), [("../x", 2), ("cli", 1)], ids=["bad-session", "provider"]
)
def test_cli_exit_codes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, session_id: str, code: int
) -> None:
    def run(prompt: str, session: str) -> Any:
        return service.run_prompt(prompt, session, sessions_dir=tmp_path)

    monkeypatch.setattr(main, "run_prompt", run)
    monkeypatch.setattr(loop, "completion", _Model(_error(AuthenticationError)))
    monkeypatch.setattr(sys, "argv", ["main.py", "--session", session_id, "x"])
    with pytest.raises(SystemExit) as caught:
        main.main()
    assert caught.value.code == code
