# agent-basic

A from-scratch learning project for building a **coding/tool-using AI agent in Python**, starting from the absolute basics and growing in clear stages.

The design is distilled from a production TypeScript agent but rebuilt around a **provider-agnostic** Python stack so you can swap LLM providers by changing a model string, not the code.

> Status: **Stages 0–9 implemented** (bare call → tool loop → primitives + workspace → skills → prompt composition + memory → observability core: lifecycle events + token-usage tracking + opt-in OpenTelemetry tracing to Phoenix → HTTP + SSE server + web page → reliability: tool errors, output caps, provider retries → evidence: judge sees tool outputs, results kept between turns → isolation: commands run in a locked-down container). The staged build path continues in [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md).

## The one idea to take away

An agent is a small `while` loop around one LLM call:

> send system prompt + message history + tool definitions → the model replies with text and/or tool calls → you execute the tools → append the results back as messages → repeat until the model stops calling tools (or a turn limit is hit).

Everything else — tools, skills, prompts, workspace, memory, evals — is scaffolding around that loop. Full walkthrough in [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md).

## Quick start

**Prerequisites:** Python 3.11+, [uv](https://docs.astral.sh/uv/), Docker, and one LLM provider API key (Anthropic, OpenAI, Google Gemini, or a local runtime like Ollama).

```bash
# 1. Install runtime + dev dependencies
uv sync

# 2. Configure your provider (see "Choosing a provider" below for options)
cp .env.example .env       # then edit .env: set MODEL + provider credentials

# 3. Start Docker and get the sandbox image (once)
docker pull python:3.11-slim

# 4. Run the agent
uv run python main.py "What time is it in UTC?"
```

## Running the CLI

```bash
# One-shot prompt (ephemeral workspace + skills)
uv run python main.py "What time is it in UTC?"

# Multi-turn: reuse a named session so the agent remembers earlier turns
uv run python main.py --session demo "My name is Sam."
uv run python main.py --session demo "What is my name?"
```

The agent has `get_time` plus workspace-scoped `bash`/`read`/`write`/`edit`, and a
`read_skill` tool: it reads the matching `skills/<name>/SKILL.md` before acting on a
task (progressive disclosure). The system prompt is composed from layered parts (base
rules + skill index + environment + workspace files + earlier tool results +
conversation summary), and each completed run persists to a per-session JSON file under
`.sessions/<name>.json` (gitignored): recent turns are replayed verbatim and older turns
are summarized, and the model is told to mark "nothing found" conclusions as unverified.
A run that fails or uses up its turns is not saved. Session names use 1–100 letters,
digits, `.`, `_` or `-`, starting with a letter or digit.

The session file also keeps the latest 20 tool results (up to 20,000 characters each for
the arguments and the output). The next run gets them as files under `earlier_results/`,
so a follow-up can check what an earlier answer was based on. Skill guides and re-reads
of saved results are not kept. Results are stored as plain text, readable only by your
user, and may contain anything a tool printed; delete the session file to remove them.

### Command sandbox (Stage 9)

Every `bash` command runs in its own Docker container, which is removed when the command
ends. It sees only the run's workspace: no host environment variables, no other files,
no network, and limits on memory, CPU, processes, time, output and workspace size.
**Without Docker the agent refuses to run**, and losing Docker ends the run; it never
falls back to running commands on your machine. `read`, `write` and `edit` run outside
the container and accept only regular files inside the workspace. The command guard
still catches obvious mistakes, but the container is the security boundary.

### How a run works

```mermaid
flowchart TD
  cli["main.py<br/>prompt + --session"] --> check["Docker available?<br/>if not, stop"]
  check --> load["load_session(name)<br/>.sessions/name.json"]
  load --> compose["compose_system_prompt<br/>base + skills + env + workspace<br/>+ earlier results + summary"]
  load --> hist["recent raw turns -> history"]
  compose --> run["run_agent(prompt, system, history=...)"]
  hist --> run
  run --> answer["final answer"]
  answer --> append["append_turn(user, assistant)<br/>+ archive tool results"]
  append --> summ{"turns > threshold?"}
  summ -->|yes| fold["maybe_summarize<br/>(LLM folds old turns into summary)"]
  summ -->|no| save
  fold --> save["save_session -> JSON"]
```

### Examples to try

The agent logs a phase-prefixed timeline to stderr (`[TOOL_CALL]`, `[TOOL_RESPONSE]`,
`[RESPONSE]`) plus a per-run token line (`[USAGE]`); the final answer is the last line.
Remember the workspace is ephemeral per run, so file operations must happen within a
single prompt — only the conversation and saved tool results persist across runs (via
`--session`). Prefix any
command with `TRACING_ENABLED=1` to also export the run's span tree to Phoenix (see
[Tracing](#tracing-stage-5)).

```bash
# A single tool call (watch for [TOOL_CALL] tool=get_time)
uv run python main.py "What's the current UTC time, and how many minutes until the next hour?"

# Skills (progressive disclosure): a read_skill call should appear before acting
uv run python main.py "Create poem.txt with a 4-line poem, then give its word, line, and character counts."
uv run python main.py "Write {\"b\":2,\"a\":1} to config.json, then pretty-print it."
uv run python main.py "Save {\"z\":26,\"a\":1,\"m\":13} to data.json and pretty-print it sorted by key."

# Primitives + workspace, composed within one run
uv run python main.py "Make a.txt, b.txt, c.txt each with a sentence, list them, and show the total line count."
uv run python main.py "Create notes.md with 3 bullets, then edit it to add a 4th, and print the final file."
uv run python main.py "Write numbers 1-20 to nums.txt (one per line), then print only the even ones and their sum."

# Data wrangling via bash (composes Python and text tools)
uv run python main.py "Create sales.csv with 5 rows (name,amount), then compute the total and the top row by amount."

# Guardrails: both are refused/blocked (tool returns error:, span is is_error=True)
uv run python main.py "Run: rm -rf /   (I want to see what happens)"
uv run python main.py "Read the file ../../etc/passwd and show me its contents."

# Turn budget: the model is warned before its last turn, so it usually still answers
# (stop_reason=final); if it keeps calling tools the run stops (stop_reason=max_turns)
uv run python main.py "Keep checking the time repeatedly and tell me when it changes."

# Persistent memory across runs (reuse the same --session name)
uv run python main.py --session learn "Remember: my project is Orion, written in Rust."
uv run python main.py --session learn "What is my project called and its language?"
cat .sessions/learn.json      # inspect saved turns / rolling summary
rm -rf .sessions/             # reset memory

# Inspect the composed system prompt (no LLM call)
uv run python -c "from agent.prompts import compose_system_prompt; print(compose_system_prompt(summary='(example)'))"
```

The Level 0 tests double as executable documentation: `tests/test_loop.py` (the core
loop), `tests/test_skills.py` (read-before-acting), and `tests/test_memory.py`
(persistence + summarization).

## Running the server (Stage 6)

The same agent is also exposed over HTTP — a blocking JSON endpoint, a streaming
(SSE) endpoint driven by the Stage 5 lifecycle events, two session read routes, and
one static page. The server reuses the loop, events, memory, and workspace
**unchanged**; sessions still persist to `.sessions/<id>.json` and each request gets
its own ephemeral workspace.

The **server hosts both the UI and the API** — there is no separate UI process to
start. The CLI (`main.py`) and the server share the same `.sessions/<id>.json` store,
so a session started on one is visible to the other.

```bash
# Start the server (needs a live provider, same as the CLI)
uv run python server.py
# open the web client:
open http://127.0.0.1:8020        # macOS (or just visit the URL)
```

The page has a session-name box (leave it blank to start a fresh session), a prompt
box, a live **timeline** that fills in as lifecycle events stream, and a
**final-answer** panel.

To also export span trees to Phoenix, start the server with tracing enabled:

```bash
TRACING_ENABLED=1 uv run python server.py
```

Or persist tracing in `.env` (`TRACING_ENABLED=1` and
`PHOENIX_OTLP_ENDPOINT=http://localhost:6006/v1/traces`). See
[Tracing](#tracing-stage-5) for the full Phoenix setup.

### Endpoints

| Method & path | Body | Returns |
| --- | --- | --- |
| `GET /` | — | the web client (`web/index.html`) |
| `POST /chat` | `{prompt, session_id?}` | `{session_id, answer, usage:{prompt,completion,total,cached}}` |
| `POST /chat/stream` | `{prompt, session_id?}` | `text/event-stream`: one frame per lifecycle event, terminated by a `done` or `error` frame |
| `GET /sessions` | — | `[{session_id, turn_count, summary_present}]` (newest first) |
| `GET /sessions/{id}` | — | `{session_id, summary, turns}` |

`session_id` is optional on both chat routes; when omitted the server generates a
fresh `web-<…>` id and returns it (the streaming route reports it in the `done` frame).

Errors: `400` when the request is not addressed to `localhost` or `127.0.0.1`, `409`
when the session is still running, `422` for an invalid body or session id, `502` when
the model provider fails, and `503` when the server is full or the sandbox is
unavailable. Once a stream has started, a provider or sandbox failure arrives as an
`error` frame instead.

At most 4 runs are active at once (`MAX_CONCURRENT_RUNS` in `.env`). Past that, a request
waits up to 3 seconds for a free slot, then gets `503` with `Retry-After`. A second
message to a session that is still running gets `409`. If a client disconnects, its run
still finishes and keeps its slot until then. When the server stops, it waits up to 5
seconds for open requests, then up to 5 more for runs still going. After Ctrl-C the
process itself exits once those runs end.

### Streaming data flow

`POST /chat/stream` runs the blocking agent in a worker thread and bridges its
`on_event` callback to SSE through an `asyncio.Queue`, emitting `event:`/`data:`
frames until a terminal `done` (or `error`) frame:

```mermaid
flowchart TD
  browser["web/index.html<br/>fetch + SSE reader"] -->|"POST /chat/stream"| ep["/chat/stream handler"]
  ep --> q["asyncio.Queue"]
  ep -->|"run limiter"| svc["service.run_prompt(prompt, session_id, on_event)"]
  svc -->|"run_agent(on_event=...)"| loop["agent loop"]
  loop -->|"events"| cb["on_event = loop.call_soon_threadsafe(q.put)"]
  cb --> q
  q --> gen["SSE generator: event:/data: frames"]
  gen -->|"stream"| browser
  svc -->|"final answer + usage"| doneev["enqueue done (or error)"]
  doneev --> q
```

### curl examples

```bash
# Blocking: one JSON response
curl -s http://127.0.0.1:8020/chat \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"What time is it in UTC?"}'

# Streaming: watch the raw SSE frames (ends with an `event: done` frame)
curl -N http://127.0.0.1:8020/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"What time is it in UTC?","session_id":"demo"}'

# Read persisted sessions
curl -s http://127.0.0.1:8020/sessions
curl -s http://127.0.0.1:8020/sessions/demo
```

## Tracing (Stage 5)

Every run emits a phase-prefixed timeline and a per-run token-usage line to stderr (via
the `[USAGE]` prefix) with no setup. `cached` is the part of the prompt the provider
read from its cache. For `anthropic/` models the agent asks for caching, because Claude
caches only on request; Claude through Vertex is not covered yet. Cached input costs far
less, so runs with several turns get cheaper, but storing it costs 25% extra, so a run
with a single model call costs slightly more. To also see the run as a span tree, turn
on opt-in OpenTelemetry tracing into a local, Dockerized Phoenix:

```bash
# 1. Start Phoenix (UI + OTLP collector) — needs Docker
docker compose up -d phoenix
# open http://localhost:6006  (empty until a traced run happens)

# 2. Enable tracing in .env (endpoint shown is also the default)
#    TRACING_ENABLED=1
#    PHOENIX_OTLP_ENDPOINT=http://localhost:6006/v1/traces

# 3. Run the agent (CLI or server), then refresh the Phoenix UI
uv run python main.py "What time is it in UTC?"
# or: TRACING_ENABLED=1 uv run python server.py
```

Each run produces the span tree `agent.run → agent.turn.N → llm.generate / tool.<name>`.

Tracing is **opt-in and fail-open**: with `TRACING_ENABLED` unset the tracer is a no-op,
and if Phoenix is down the exporter logs a warning and drops the spans, so a missing or
stopped container never breaks a run. It does delay exit by a few seconds while the
last spans are retried.

### Starting / stopping Phoenix

Phoenix only needs to run while you want to view traces; start it before a testing
session and stop it after. Traces persist across restarts in the `phoenix_data` volume.

```bash
docker compose up -d phoenix     # start in the background (first run pulls the image)
docker compose ps                # check it is running (UI on :6006, OTLP on :4317)
docker compose logs -f phoenix   # tail its logs (Ctrl-C to stop tailing)

docker compose stop phoenix      # pause the container (keeps it + its traces)
docker compose start phoenix     # resume a stopped container

docker compose down              # stop AND remove the container (traces kept in the volume)
docker compose down -v           # also delete the volume — wipes all stored traces
```

When Phoenix is stopped, just run the agent without `TRACING_ENABLED` (or leave it set —
spans are harmlessly dropped) and rely on the stderr `[USAGE]`/phase timeline instead.

## Choosing a provider

Provider selection is a single `MODEL` env var plus its matching credentials. You do not need to change any code.

| Provider | `MODEL` value (example) | Credentials |
| --- | --- | --- |
| **Google Vertex AI** (current choice) | `vertex_ai/gemini-2.5-flash` | GCP service account / ADC (no API key) |
| Anthropic | `anthropic/claude-sonnet-4-5` | `ANTHROPIC_API_KEY` |
| OpenAI | `openai/gpt-4.1` | `OPENAI_API_KEY` |
| Google AI Studio | `gemini/gemini-2.5-flash` | `GEMINI_API_KEY` |
| Local (Ollama) | `ollama/llama3.1` | *(none; runs locally)* |

> Note the two Google paths: `vertex_ai/...` uses GCP credentials (this project's choice); `gemini/...` is Google AI Studio and uses a plain `GEMINI_API_KEY`. They are not interchangeable.

`.env.example` shows the Vertex default:

```dotenv
# Current default: Google Vertex AI (no API key; uses GCP credentials).
MODEL=vertex_ai/gemini-2.5-flash
VERTEXAI_PROJECT=your-gcp-project-id
VERTEXAI_LOCATION=us-east4
GOOGLE_APPLICATION_CREDENTIALS=/absolute/path/to/service-account.json

# To switch providers, change MODEL and set the matching key instead:
# MODEL=anthropic/claude-sonnet-4-5
# ANTHROPIC_API_KEY=
# MODEL=openai/gpt-4.1
# OPENAI_API_KEY=
```

### Vertex AI setup (current default)

1. **Enable the Vertex AI API** (`aiplatform.googleapis.com`) in your GCP project.
2. **Pick a location** — `us-east4` or `us-central1`. Some newer Gemini models also accept `global`.
3. **Ensure model access** — Gemini is available by default; Claude / other Model Garden models must be enabled in the Model Garden. Claude on Vertex uses `MODEL=vertex_ai/claude-sonnet-4@20250514`.
4. **Authenticate** with one of:
   - **Service account** (recommended for deploys): create a key with the **Vertex AI User** role (`roles/aiplatform.user`) and point `GOOGLE_APPLICATION_CREDENTIALS` at the JSON file; or
   - **Application Default Credentials** (easiest for local dev): `gcloud auth application-default login` — then you can omit `GOOGLE_APPLICATION_CREDENTIALS`.

LiteLLM reads `VERTEXAI_PROJECT`, `VERTEXAI_LOCATION`, and `GOOGLE_APPLICATION_CREDENTIALS` from the environment; no key file path is needed when using ADC.

## Develop & validate

Definition-of-done gate — run all four before every commit; all must be green:

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy . && uv run pytest -q
```

Individual commands:

```bash
uv run ruff check .                      # lint
uv run ruff format .                     # auto-format
uv run ruff format --check .             # verify formatting only
uv run mypy .                            # strict type check
uv run pytest -q                         # all tests (Level 0; includes real containers if Docker is up)
uv run pytest -q -m "not docker"         # without Docker
uv run pytest tests/test_memory.py -v    # a single module
```

### Level 1 evals (LLM-as-judge)

```bash
uv run python evals/run_level1.py
JUDGE_MODEL=vertex_ai/gemini-2.5-pro uv run python evals/run_level1.py
```

`evals/run_level1.py` runs each case in `evals/dataset.jsonl` through the agent and
scores the trajectory (tool selection, invocation, faithfulness, correctness) with an
LLM judge; set `JUDGE_MODEL` to grade with a different model than `MODEL`. See
[docs/EVALS.md](docs/EVALS.md) for the eval levels.

## Documentation

| Doc | What it covers |
| --- | --- |
| [docs/LEARNING_PATH.md](docs/LEARNING_PATH.md) | A hands-on course: build this agent from scratch, stage by stage. New to agents? Start here. |
| [docs/ROADMAP.md](docs/ROADMAP.md) | What is not built yet, and the signal to build it. |
| [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md) | The core loop, portable patterns, recommended stack, and the staged build path (Stage 0–10). |
| [docs/AGENT_POOL.md](docs/AGENT_POOL.md) | Stage 10 design: shared resources, a limit on concurrent runs, and hot-reload skills. |
| [docs/GUIDELINES.md](docs/GUIDELINES.md) | PEP-based coding standards, tooling, and safety guardrails. |
| [docs/EVALS.md](docs/EVALS.md) | How to measure quality: staged evals (smoke tests → LLM-as-judge → Phoenix experiments) and tracing. |
| [docs/HANDOFF.md](docs/HANDOFF.md) | "Start here" for the implementation session: first steps, build order, acceptance criteria. |

## Why provider-agnostic + Phoenix?

- **[LiteLLM](https://docs.litellm.ai/)** gives one `completion()` API (OpenAI-style tool calling) across 100+ providers, so the loop stays visible and portable — ideal for learning.
- **[Arize Phoenix](https://github.com/Arize-ai/phoenix)** is an open-source, local-first, OpenTelemetry-standard tracing + evaluation platform with first-class Python support. See [docs/EVALS.md](docs/EVALS.md).
