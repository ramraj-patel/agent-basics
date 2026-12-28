# Implementation Handoff — Start Here

This is the "start here" for the session that builds the code. It is self-contained: you should not need to read the original planning chat. Read [AGENT_GUIDE.md](AGENT_GUIDE.md) once for the *how*, [GUIDELINES.md](GUIDELINES.md) for *standards*, [EVALS.md](EVALS.md) for *quality*, then follow the steps here.

## Current state

- **Stages 0–9 are implemented.** **Stage 10** is under way: the shared tracer and the run limit are done; database sessions are next, when needed ([AGENT_POOL.md](AGENT_POOL.md) Section 6); the First steps below are kept as a record of the original setup.
- Decisions already made: **Python 3.11+**, **provider-agnostic via LiteLLM**, **PEP-based standards enforced by Ruff + mypy**, **Phoenix for tracing/evals**.

## First steps (exact)

1. **Init the project**
   ```bash
   cd agent-basic
   uv init --python 3.11
   ```
2. **Add dependencies**
   ```bash
   uv add litellm pydantic python-dotenv rich
   uv add --dev ruff mypy pytest
   ```
3. **Create `.env.example`** with provider placeholders (see [README.md](../README.md) → "Vertex AI setup"). Current default is Vertex AI:
   ```dotenv
   MODEL=vertex_ai/gemini-2.5-flash
   VERTEXAI_PROJECT=your-gcp-project-id
   VERTEXAI_LOCATION=us-east4
   GOOGLE_APPLICATION_CREDENTIALS=/absolute/path/to/service-account.json
   ```
   For local dev you can instead run `gcloud auth application-default login` and omit `GOOGLE_APPLICATION_CREDENTIALS`.
4. **Add tool config to `pyproject.toml`** (Ruff + mypy blocks from [GUIDELINES.md](GUIDELINES.md) §2).
5. **Create the module skeleton** from [AGENT_GUIDE.md](AGENT_GUIDE.md) §5 (empty files are fine; fill per stage).

## Build order with acceptance criteria

Do one stage per commit. A stage is "done" only when its acceptance check passes **and** the definition-of-done gate is green.

| Stage | Build | Acceptance criteria |
| --- | --- | --- |
| **0 — Bare call** | `main.py` + one `completion()` call | `python main.py "hi"` prints a model reply |
| **1 — Tool loop** | `agent/loop.py` + one tool (`get_time`) in `agent/tools.py` | Model calls the tool and answers; loop stops when there are no `tool_calls`; `max_turns` is enforced |
| **2 — Primitives + workspace** | `bash`/`read`/`write`/`edit`, `agent/workspace.py`, `agent/safety.py` | Agent writes then reads a file in the workspace; a path-traversal attempt is blocked (unit test) |
| **3 — Skills** | `agent/skills.py` + `skills/<name>/SKILL.md` + skill index in the prompt | Agent reads the correct `SKILL.md` before acting |
| **4 — Prompts + memory** | layered `agent/prompts.py`, `agent/memory.py` (history + summary) | A follow-up prompt correctly references the prior turn |
| **5 — Robustness + tracing** | guardrails, streaming events, usage tracking, OTel → Phoenix | Spans appear in Phoenix; per-run token usage is logged |
| **6 — HTTP + SSE server** | `server.py`, `agent/service.py`, `web/index.html` | `POST /chat/stream` streams lifecycle events and ends with a `done` frame |
| **7 — Reliability** | error results, output cap, last-turn warning, provider retry, `session_id` validation | Unit tests: an unknown tool, malformed JSON, a missing argument and a binary read each return `error:` and the run continues; `RunEnd` fires on every exit; oversized output is cut with a notice; `../x` is rejected as a session id |
| **8 — Evidence** | tool outputs in eval traces, archived tool results, failure eval cases | The judge receives tool outputs and fails an answer with an invented value; a follow-up can reopen an earlier tool result |
| **9 — Isolation** | container-backed `bash` | Inside `bash`: host environment variables, files outside the workspace and the network are all unreachable; no sandbox means no run |
| **10 — Scale** | shared resources, run limit, then DB / skills / RAG ([AGENT_POOL.md](AGENT_POOL.md)) | Past the limit, requests get 503 + `Retry-After`; concurrent sessions never see each other's data |

## Evals bring-up (see EVALS.md)

- Alongside Stage 1–2: **Level 0** pytest smoke tests (tool selected, terminates, under `max_turns`, guardrails hold).
- After Stage 3: **Level 1** LLM-as-judge on a small `{query, expected_skill, expected_behavior}` dataset.
- At Stage 5: **Level 2** Phoenix datasets + experiments for regression comparison.

## Definition of done (every stage)

```bash
ruff check . && ruff format --check . && mypy . && pytest -q
```
All green, then one small commit. Do not batch multiple stages into one commit.

## Pointers

- **How the loop works / staged detail:** [AGENT_GUIDE.md](AGENT_GUIDE.md)
- **Standards + safety (must-follow):** [GUIDELINES.md](GUIDELINES.md)
- **Quality measurement:** [EVALS.md](EVALS.md)
- **Reference implementation to mirror:** a production TypeScript agent — loop `src/agent/agent.ts`, tools `src/agent/tools.ts`, skills `src/agent/skills.ts`, prompt composition `src/agent/system-prompt.ts`, workspace `src/agent/workspace.ts`, tracing/evals `docs/tracing-and-evals-plan.md`.

## Open decisions for the builder (pick sensible defaults, note them)

- `MODEL` is set to Vertex AI (`vertex_ai/gemini-2.5-flash`) for now; confirm the GCP project, location, and auth method (service account vs `gcloud auth application-default login`) before Stage 0.
- Where to persist session history in Stage 4 (start with a local JSON/SQLite file; do not add a DB service).
- Whether Stage 5 runs Phoenix via Docker or `pip install arize-phoenix` (either is fine).
