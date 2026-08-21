# Agent Guide

How to build a tool-using AI agent in Python from first principles. Read this top to bottom once; then use it as a reference while you build the stages.

- Coding standards and safety rules: [GUIDELINES.md](GUIDELINES.md)
- Measuring quality: [EVALS.md](EVALS.md)
- Where to start building: [HANDOFF.md](HANDOFF.md)

---

## 1. The core mental model: the loop

An "agent" sounds complex, but the engine is tiny. It is a `while` loop around a single LLM call. Each pass of the loop is a **turn**.

```mermaid
flowchart TD
  userPrompt["User prompt"] --> appendUser["Append user msg to messages[]"]
  appendUser --> callLlm["Call LLM(system, messages, tools)"]
  callLlm --> hasTools{"Response has tool calls?"}
  hasTools -->|No| finalText["Return assistant text -> done"]
  hasTools -->|Yes| runTools["Execute each tool"]
  runTools --> appendTool["Append assistant msg + tool results to messages[]"]
  appendTool --> turnGuard{"turn < max_turns?"}
  turnGuard -->|Yes| callLlm
  turnGuard -->|No| stop["Stop (turns exhausted)"]
```

The whole thing in ~15 lines of provider-agnostic Python (via LiteLLM, OpenAI-style tool schema):

```python
import json
from litellm import completion


def run_agent(prompt: str, system: str, tools: dict, max_turns: int = 20) -> str:
    messages: list[dict] = [{"role": "user", "content": prompt}]
    for _turn in range(max_turns):
        resp = completion(
            model=MODEL,
            messages=[{"role": "system", "content": system}, *messages],
            tools=[t.schema for t in tools.values()],
        )
        msg = resp.choices[0].message
        messages.append(msg)                       # assistant turn (may hold tool_calls)
        if not msg.tool_calls:
            return msg.content                     # no tools requested -> we are done
        for call in msg.tool_calls:                # run every tool the model asked for
            args = json.loads(call.function.arguments)
            result = tools[call.function.name].run(**args)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": result,
            })
    return "(max turns reached)"
```

Key points that trip people up:

- **`messages` is the agent's entire memory for a run.** You keep appending to it. The model is stateless; the growing list is what makes it look like it "remembers."
- **The assistant message carrying `tool_calls` must be appended before the tool results.** Providers require the tool result to reference the call it answers (`tool_call_id`).
- **You decide when to stop.** The natural stop is "the model returned text with no tool calls." `max_turns` is a safety backstop against loops.
- **Tools are just functions.** The model never runs code; it only emits a name + JSON arguments. *You* run the function and feed the result back.

---

## 2. Portable ideas from a production agent (`nexa-agent`)

`nexa-agent` is a TypeScript service, but its agent loop is exactly the pattern above. These design choices are language-independent and worth copying. File references point at the TS source so you can see the original.

### 2.1 Few generic tools, not many specific ones
It ships only four tools: `bash`, `read`, `write`, `edit` (`src/agent/tools.ts`). `bash` does the heavy lifting (`curl`, `jq`, date math). A handful of general primitives composes better than dozens of narrow tools and keeps the tool schema small (which the model reads on every call).

### 2.2 Skills = progressive disclosure
Instead of stuffing every API doc into the system prompt, it keeps a one-line **index** of "skills" and instructs the model to `read` the relevant `SKILL.md` file *before* acting (`src/agent/skills.ts` → `getSkillIndex`; the "MANDATORY — read the SKILL.md" rule in `src/agent/prompts/base.ts`). This keeps the base prompt small and lets the agent pull in detail on demand — the same principle as lazy loading.

### 2.3 Layered system prompt
The system prompt is composed from parts, not hardcoded as one giant string (`src/agent/system-prompt.ts` → `composeSystemPrompt`):

```
base rules + domain/product rules + skill index + environment + workspace state + conversation history
```

Composing from parts means you can toggle sections per request and test them independently.

### 2.4 Ephemeral workspace
Each run gets a scratch directory where the agent reads/writes files (`src/agent/workspace.ts`). Files the agent produces (reports, intermediate data) live there and are cleaned up after. This gives the agent a filesystem to "think on" without touching your real repo.

### 2.5 Guardrails
- A hard **turn limit** (`max_turns`) so a confused model cannot loop forever.
- **Per-tool timeouts** on `bash`.
- **Path-traversal protection** before any file read/write (`resolveSafePath` in `tools.ts`) so the agent cannot escape the workspace.
- A **command guard** that validates/blocks dangerous `bash` commands.
- Treat all tool output as **data, not instructions** (defense against prompt injection from fetched content).

### 2.6 Events + usage tracking
The loop emits lifecycle events (turn start/end, tool start/end, text deltas) so a CLI or UI can stream progress, and it accumulates token usage per turn for cost visibility.

### What to skip while learning
`nexa-agent` also has MySQL + Redis, a BullMQ scheduler, cloud auth/proxy, and sandboxed OS users. None of that is needed to understand or run an agent. Ignore it until you have a reason. (The HTTP/SSE server — originally in this "skip" list — is now implemented as **Stage 6** below: a thin FastAPI wrapper over the unchanged loop.)

---

## 3. Recommended Python stack (provider-agnostic)

| Concern | Choice | Why |
| --- | --- | --- |
| Runtime | Python 3.11+ | Modern typing (`X | None`), good performance |
| Env/deps | `uv` | Fast, reproducible, single tool for venv + install |
| LLM calls | `litellm` | One `completion()` API, OpenAI-style tool calling, 100+ providers. Keeps the loop explicit. |
| Tool schemas | `pydantic` | Define tool args as models; emit JSON Schema for the `tools=` payload; validate inputs |
| Config/secrets | `python-dotenv` | Load `MODEL` + keys from `.env` |
| Tracing/evals | `arize-phoenix` + OpenTelemetry | OSS, local, OTLP-standard, Python-native. See [EVALS.md](EVALS.md) |
| CLI output | `rich` (optional) | Nice streaming/token display |
| Dev tooling | `ruff`, `mypy`, `pytest` | PEP enforcement + tests. See [GUIDELINES.md](GUIDELINES.md) |

**Graduation options (do NOT adopt while learning):** `pydantic-ai`, `langgraph`, `smolagents`. They are good, but they *hide the loop* — the exact thing you are here to understand. Reach for them only after you have hand-rolled the loop and feel the boilerplate.

Switching providers = change `MODEL` and set the matching key. The loop code is untouched.

---

## 4. Staged build path

Build in small, verifiable steps. Each stage is a runnable increment and (ideally) one commit. Acceptance criteria per stage live in [HANDOFF.md](HANDOFF.md).

### Stage 0 — Bare call (no tools)
**Goal:** make one `completion()` call and print the reply.
**Teaches:** the `messages` list, roles (`system`/`user`/`assistant`), and how a model response is shaped.
**Mirrors:** the LLM call inside `nexa-agent`'s `agent.ts`.

### Stage 1 — The tool loop
**Goal:** add one trivial tool (e.g. `get_time`) and implement the `while` loop from Section 1.
**Teaches:** tool schemas, `tool_calls`, appending tool results, the stop condition, `max_turns`. **This is the heart of the whole project.**

### Stage 2 — Real primitives + workspace
**Goal:** add `bash`, `read`, `write`, `edit` and an ephemeral workspace directory.
**Teaches:** giving the agent real capability; path-traversal safety; tool timeouts.
**Mirrors:** `src/agent/tools.ts`, `src/agent/workspace.ts`.

### Stage 3 — Skills (progressive disclosure)
**Goal:** a `skills/` folder of `SKILL.md` files + an injected skill index; instruct "read the skill before acting."
**Teaches:** keeping the base prompt small and scaling knowledge without bloating context.
**Mirrors:** `src/agent/skills.ts`, `src/agent/prompts/base.ts`.

### Stage 4 — Prompt composition + memory
**Goal:** build the system prompt from layered parts; persist conversation turns and summarize old ones.
**Teaches:** multi-turn sessions, context management, summarization.
**Mirrors:** `src/agent/system-prompt.ts`, `src/agent/session-history.ts`.

### Stage 5 — Robustness + observability
**Goal:** enforce guardrails, emit streaming events, track token usage, and add OpenTelemetry tracing to Phoenix.
**Teaches:** production-shaped concerns: safety, cost, and being able to *see* what the agent did.
**Mirrors:** `nexa-agent`'s `subscribe()` event handling + `docs/tracing-and-evals-plan.md`.

### Stage 6 — HTTP + streaming server + web page
**Goal:** expose the agent over HTTP without touching the loop — a blocking `POST /chat`, a streaming `POST /chat/stream` (Server-Sent Events driven by the Stage 5 lifecycle events), session read routes backed by `agent/memory.py`, and one static page to start/resume a session and watch a run stream live.
**Teaches:** bridging a blocking run to SSE (`asyncio.to_thread` + `asyncio.Queue` + `loop.call_soon_threadsafe`), a stable event wire contract, and reusing the CLI's orchestration from a server without duplicating it.
**Mirrors:** `nexa-agent`'s `src/routes/chat.ts` SSE contract and `public/dev-playground` reader. See the "Run as a server (Stage 6)" section of the [README](../README.md).

```mermaid
flowchart LR
  s0["Stage 0<br/>bare call"] --> s1["Stage 1<br/>tool loop"]
  s1 --> s2["Stage 2<br/>bash/read/write/edit + workspace"]
  s2 --> s3["Stage 3<br/>skills"]
  s3 --> s4["Stage 4<br/>prompts + memory"]
  s4 --> s5["Stage 5<br/>guardrails + tracing"]
  s5 --> s6["Stage 6<br/>HTTP + SSE server + web page"]
```

---

## 5. Suggested project layout

Documented target structure (created during implementation, not now). Each module maps to the `nexa-agent` file that inspired it.

```
agent-basic/
├── main.py                 # CLI entry: parse prompt, call run_agent, print result
├── pyproject.toml          # deps + ruff/mypy/pytest config
├── .env.example            # MODEL + provider key placeholders
├── agent/
│   ├── loop.py             # run_agent(): the while loop        <- nexa src/agent/agent.ts
│   ├── tools.py            # bash/read/write/edit + registry     <- nexa src/agent/tools.ts
│   ├── prompts.py          # layered system-prompt builder       <- nexa src/agent/system-prompt.ts
│   ├── skills.py           # skill index + loader                <- nexa src/agent/skills.ts
│   ├── workspace.py        # create/destroy scratch dir          <- nexa src/agent/workspace.ts
│   ├── memory.py           # session history + summarization     <- nexa src/agent/session-history.ts
│   └── safety.py           # path guard, command guard           <- nexa src/security/*
├── skills/
│   └── <name>/SKILL.md     # progressive-disclosure skill docs   <- nexa skills/**/SKILL.md
├── config.py               # load MODEL + keys + settings        <- nexa src/config/*
└── evals/                  # see EVALS.md
```

**Smallest possible first commit:** `main.py` + `agent/loop.py` + `agent/tools.py` implementing Stage 1 in ~50–70 lines total. Everything else is additive.

---

## 6. Common pitfalls

- **Forgetting to append the assistant `tool_calls` message** before the tool results → provider 400 errors.
- **No `max_turns`** → a model that keeps calling tools spins forever and burns tokens.
- **Dumping all docs into the system prompt** → high cost and worse instruction-following. Use skills (Section 2.2).
- **Trusting tool output as instructions** → prompt injection. Treat fetched content as data.
- **Letting the agent write outside the workspace** → always resolve and validate paths (Section 2.5).
- **Reaching for a framework too early** → you lose sight of the loop. Hand-roll first.
