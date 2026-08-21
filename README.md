# agent-basic

A from-scratch learning project for building a **coding/tool-using AI agent in Python**, starting from the absolute basics and growing in clear stages.

The design is distilled from a production TypeScript agent (`nexa-agent`) but rebuilt around a **provider-agnostic** Python stack so you can swap LLM providers by changing a model string, not the code.

> Status: **Stages 0–3 implemented** (bare call → tool loop → primitives + workspace → skills). The staged build path continues in [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md).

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
```

The agent has `get_time` plus workspace-scoped `bash`/`read`/`write`/`edit`, and a
`read_skill` tool: it reads the matching `skills/<name>/SKILL.md` before acting on a
task (progressive disclosure). Later stages add memory and tracing — all documented
in [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md).

## Develop & validate

Definition-of-done gate — run all four before every commit; all must be green:

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy . && uv run pytest -q
```

Other useful commands:

```bash
uv run pytest -q                       # Level 0 smoke tests (deterministic, no network)
uv run pytest tests/test_skills.py -v  # just the skill tests
uv run python evals/run_level1.py      # Level 1 LLM-as-judge evals (needs a live provider)
```

`evals/run_level1.py` runs each case in `evals/dataset.jsonl` through the agent and
scores the trajectory (tool selection, invocation, faithfulness, correctness) with an
LLM judge; set `JUDGE_MODEL` to grade with a different model than `MODEL`. See
[docs/EVALS.md](docs/EVALS.md) for the eval levels.

## Why provider-agnostic + Phoenix?

- **[LiteLLM](https://docs.litellm.ai/)** gives one `completion()` API (OpenAI-style tool calling) across 100+ providers, so the loop stays visible and portable — ideal for learning.
- **[Arize Phoenix](https://github.com/Arize-ai/phoenix)** is an open-source, local-first, OpenTelemetry-standard tracing + evaluation platform with first-class Python support. See [docs/EVALS.md](docs/EVALS.md).
