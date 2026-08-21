# agent-basic

A from-scratch learning project for building a **coding/tool-using AI agent in Python**, starting from the absolute basics and growing in clear stages.

The design is distilled from a production TypeScript agent (`nexa-agent`) but rebuilt around a **provider-agnostic** Python stack so you can swap LLM providers by changing a model string, not the code.

> Status: **Stages 0–4 implemented** (bare call → tool loop → primitives + workspace → skills → prompt composition + memory). The staged build path continues in [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md).

## The one idea to take away

An agent is a small `while` loop around one LLM call:

> send system prompt + message history + tool definitions → the model replies with text and/or tool calls → you execute the tools → append the results back as messages → repeat until the model stops calling tools (or a turn limit is hit).

Everything else — tools, skills, prompts, workspace, memory, evals — is scaffolding around that loop. Full walkthrough in [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md).

## Documentation index

| Doc | What it covers |
| --- | --- |
| [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md) | The core loop, portable patterns, recommended stack, and the staged build path (Stage 0–5). Start here. |
| [docs/GUIDELINES.md](docs/GUIDELINES.md) | PEP-based coding standards, tooling, and safety guardrails. |
| [docs/EVALS.md](docs/EVALS.md) | How to measure quality: staged evals (smoke tests → LLM-as-judge → Phoenix experiments) and tracing. |
| [docs/HANDOFF.md](docs/HANDOFF.md) | "Start here" for the implementation session: first steps, build order, acceptance criteria. |

## Prerequisites

- **Python 3.11+**
- **[uv](https://docs.astral.sh/uv/)** for environment and dependency management
- **One LLM provider API key** (Anthropic, OpenAI, Google Gemini, or a local runtime like Ollama)

## Setup

```bash
# 1. Install runtime + dev dependencies (from pyproject.toml / uv.lock)
uv sync

# 2. Configure your provider
cp .env.example .env
#   then edit .env
```

### Choosing a provider

Provider selection is a single `MODEL` env var plus its matching credentials. The agent loop never changes.

| Provider | `MODEL` value (example) | Credentials |
| --- | --- | --- |
| **Google Vertex AI** (current choice) | `vertex_ai/gemini-2.5-flash` | GCP service account / ADC (no API key) |
| Anthropic | `anthropic/claude-sonnet-4-5` | `ANTHROPIC_API_KEY` |
| OpenAI | `openai/gpt-4.1` | `OPENAI_API_KEY` |
| Google AI Studio | `gemini/gemini-2.5-flash` | `GEMINI_API_KEY` |
| Local (Ollama) | `ollama/llama3.1` | *(none; runs locally)* |

> Note the two Google paths: `vertex_ai/...` uses GCP credentials (this project's choice); `gemini/...` is Google AI Studio and uses a plain `GEMINI_API_KEY`. They are not interchangeable.

`.env.example` (planned, Vertex default) will look like:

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
2. **Pick a location** — `us-east4` (matches `nexa-agent`) or `us-central1`. Some newer Gemini models also accept `global`.
3. **Ensure model access** — Gemini is available by default; Claude / other Model Garden models must be enabled in the Model Garden. Claude on Vertex uses `MODEL=vertex_ai/claude-sonnet-4@20250514`.
4. **Authenticate** with one of:
   - **Service account** (recommended for deploys): create a key with the **Vertex AI User** role (`roles/aiplatform.user`) and point `GOOGLE_APPLICATION_CREDENTIALS` at the JSON file; or
   - **Application Default Credentials** (easiest for local dev): `gcloud auth application-default login` — then you can omit `GOOGLE_APPLICATION_CREDENTIALS`.

LiteLLM reads `VERTEXAI_PROJECT`, `VERTEXAI_LOCATION`, and `GOOGLE_APPLICATION_CREDENTIALS` from the environment; no key file path is needed when using ADC.

## Running

```bash
# One-shot prompt through the agent loop (ephemeral workspace + skills)
uv run python main.py "What time is it in UTC?"

# Multi-turn: reuse a named session so the agent remembers earlier turns
uv run python main.py --session demo "My name is Sam."
uv run python main.py --session demo "What is my name?"
```

The agent has `get_time` plus workspace-scoped `bash`/`read`/`write`/`edit`, and a
`read_skill` tool: it reads the matching `skills/<name>/SKILL.md` before acting on a
task (progressive disclosure). The system prompt is composed from layered parts
(base rules + skill index + environment + workspace files + conversation summary),
and each run persists to a per-session JSON file under `.sessions/<name>.json`
(gitignored): recent turns are replayed verbatim and older turns are summarized.
Later stages add tracing — all documented in [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md).

### How a run works

```mermaid
flowchart TD
  cli["main.py<br/>prompt + --session"] --> load["load_session(name)<br/>.sessions/name.json"]
  load --> compose["compose_system_prompt<br/>base + skills + env + workspace + summary"]
  load --> hist["recent raw turns -> history"]
  compose --> run["run_agent(prompt, system, history=...)"]
  hist --> run
  run --> answer["final answer"]
  answer --> append["append_turn(user, assistant)"]
  append --> summ{"turns > threshold?"}
  summ -->|yes| fold["maybe_summarize<br/>(LLM folds old turns into summary)"]
  summ -->|no| save
  fold --> save["save_session -> JSON"]
```

## Examples to try

The agent logs a phase-prefixed timeline to stderr (`[TOOL_CALL]`, `[TOOL_RESPONSE]`,
`[RESPONSE]`); the final answer is the last line. Remember the workspace is ephemeral
per run, so file operations must happen within a single prompt — only the conversation
persists across runs (via `--session`).

```bash
# A single tool call (watch for [TOOL_CALL] tool=get_time)
uv run python main.py "What time is it in UTC?"

# Skills (progressive disclosure): a read_skill call should appear before acting
uv run python main.py "Create poem.txt with a 4-line poem, then give its word, line, and character counts."
uv run python main.py "Write {\"b\":2,\"a\":1} to config.json, then pretty-print it."

# Primitives + workspace, composed within one run
uv run python main.py "Make a.txt, b.txt, c.txt each with a sentence, list them, and show the total line count."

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

## Develop & validate

Definition-of-done gate — run all four before every commit; all must be green:

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy . && uv run pytest -q
```

All commands (setup, lint/type/test, run, evals):

```bash
# Setup
uv sync                                  # install/refresh deps from uv.lock
cp .env.example .env                     # then edit .env (see "Choosing a provider")

# Lint / format / type-check (individually)
uv run ruff check .                      # lint
uv run ruff format .                     # auto-format (drop the "check" below to fix)
uv run ruff format --check .             # verify formatting only
uv run mypy .                            # strict type check

# Tests (Level 0 — deterministic, no network)
uv run pytest -q                         # everything
uv run pytest tests/test_memory.py -v    # a single module (swap the path)

# Run the agent (needs a live provider)
uv run python main.py "What time is it in UTC?"
uv run python main.py --session demo "My name is Sam."
uv run python main.py --session demo "What is my name?"
rm -rf .sessions/                        # clear all persisted session memory

# Level 1 LLM-as-judge evals (needs a live provider)
uv run python evals/run_level1.py
JUDGE_MODEL=vertex_ai/gemini-2.5-pro uv run python evals/run_level1.py
```

`evals/run_level1.py` runs each case in `evals/dataset.jsonl` through the agent and
scores the trajectory (tool selection, invocation, faithfulness, correctness) with an
LLM judge; set `JUDGE_MODEL` to grade with a different model than `MODEL`. See
[docs/EVALS.md](docs/EVALS.md) for the eval levels.

## Why provider-agnostic + Phoenix?

- **[LiteLLM](https://docs.litellm.ai/)** gives one `completion()` API (OpenAI-style tool calling) across 100+ providers, so the loop stays visible and portable — ideal for learning.
- **[Arize Phoenix](https://github.com/Arize-ai/phoenix)** is an open-source, local-first, OpenTelemetry-standard tracing + evaluation platform with first-class Python support. See [docs/EVALS.md](docs/EVALS.md).
