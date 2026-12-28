"""HTTP entry (Stage 6): expose the agent over a blocking + a streaming endpoint.

A thin FastAPI wrapper that reuses the existing loop / events / memory / workspace
unchanged. ``POST /chat`` runs a prompt in a threadpool and returns the answer as
JSON; ``POST /chat/stream`` bridges the same blocking run to Server-Sent Events by
feeding the Stage 5 ``on_event`` callback through an ``asyncio.Queue`` and emitting
one ``event:``/``data:`` frame per lifecycle event, ended by ``done`` or ``error``
(mirrors the reference agent's ``src/routes/chat.ts``). Two read routes expose
persisted sessions, and the static page at ``/`` drives it all.
"""

import asyncio
import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi import Path as PathParam
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from agent.events import Event, event_name, event_to_data
from agent.memory import (
    SESSION_ID_PATTERN,
    SESSIONS_DIR,
    list_sessions,
    load_session,
)
from agent.providers import ProviderError
from agent.sandbox import SandboxUnavailableError
from agent.service import new_session_id, run_prompt
from agent.tracing import shutdown_tracing

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
PORT = 8020
WEB_DIR = Path(__file__).resolve().parent / "web"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Close shared resources when the server stops."""
    yield
    await asyncio.to_thread(shutdown_tracing)


app = FastAPI(title="agent-basic", version="0.6.0", lifespan=lifespan)
# The agent runs shell commands, so refuse requests a web page could send by
# pointing its own hostname at this machine (DNS rebinding).
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


class ChatRequest(BaseModel):
    """A chat request: the prompt plus an optional session to continue."""

    prompt: str
    session_id: Annotated[str, StringConstraints(pattern=SESSION_ID_PATTERN)] | None = (
        None
    )


def _usage_dict(usage: Any) -> dict[str, int]:
    """Flatten a ``Usage`` into ``{prompt, completion, total, cached}``."""
    return {
        "prompt": usage.prompt,
        "completion": usage.completion,
        "total": usage.total,
        "cached": usage.cached,
    }


def _sse_frame(name: str, data: dict[str, Any]) -> str:
    """Format one raw SSE frame: an ``event:`` line and a JSON ``data:`` line."""
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the single-page web client."""
    return FileResponse(WEB_DIR / "index.html")


@app.post("/chat")
async def chat(request: ChatRequest) -> dict[str, Any]:
    """Run a prompt to completion in a threadpool and return the answer + usage."""
    session_id = request.session_id or new_session_id()
    try:
        answer, usage = await asyncio.to_thread(
            run_prompt, request.prompt, session_id, None, SESSIONS_DIR
        )
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except SandboxUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "session_id": session_id,
        "answer": answer,
        "usage": _usage_dict(usage),
    }


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    """Stream a run as SSE: one frame per lifecycle event, then a terminal frame."""
    session_id = request.session_id or new_session_id()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    def on_event(event: Event) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, ("event", event))

    async def run() -> None:
        try:
            answer, usage = await asyncio.to_thread(
                run_prompt, request.prompt, session_id, on_event, SESSIONS_DIR
            )
            queue.put_nowait(
                (
                    "done",
                    {
                        "session_id": session_id,
                        "answer": answer,
                        "usage": _usage_dict(usage),
                    },
                )
            )
        except (ProviderError, SandboxUnavailableError) as exc:
            queue.put_nowait(("error", {"message": str(exc)}))
        except Exception:
            logger.exception("[RESPONSE] stream run failed session=%s", session_id)
            message = "The run failed unexpectedly. See the server log."
            queue.put_nowait(("error", {"message": message}))

    task = asyncio.create_task(run())

    async def generate() -> AsyncIterator[str]:
        try:
            while True:
                kind, payload = await queue.get()
                if kind == "event":
                    yield _sse_frame(event_name(payload), event_to_data(payload))
                else:
                    yield _sse_frame(kind, payload)
                    return
        finally:
            await task

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return StreamingResponse(
        generate(), media_type="text/event-stream", headers=headers
    )


@app.get("/sessions")
def sessions() -> list[dict[str, Any]]:
    """List persisted sessions (newest first)."""
    return list_sessions(SESSIONS_DIR)


@app.get("/sessions/{session_id}")
def session_detail(
    session_id: Annotated[str, PathParam(pattern=SESSION_ID_PATTERN)],
) -> dict[str, Any]:
    """Return one session's rolling summary and recent raw turns."""
    session = load_session(session_id, SESSIONS_DIR)
    return {
        "session_id": session.session_id,
        "summary": session.summary,
        "turns": session.turns,
    }


app.mount("/web", StaticFiles(directory=WEB_DIR), name="web")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    logger.info("[REQUEST] serving agent-basic on http://%s:%d", HOST, PORT)
    uvicorn.run("server:app", host=HOST, port=PORT)
