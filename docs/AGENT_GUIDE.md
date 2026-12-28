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

## 2. Portable ideas from a production agent

The reference agent is a TypeScript service, but its agent loop is exactly the pattern above. These design choices are language-independent and worth copying. File references point at the TS source so you can see the original.

### 2.1 Few generic tools, not many specific ones
It ships only four tools: `bash`, `read`, `write`, `edit` (`src/agent/tools.ts`). `bash` does the heavy lifting (`curl`, `jq`, date math; this project's sandbox has neither `curl` nor `jq`, and no network). A handful of general primitives composes better than dozens of narrow tools and keeps the tool schema small (which the model reads on every call).

Four is a starting point, not a rule. Use `bash` + a skill for open-ended work; use a dedicated tool when a step needs validation, ownership or a transaction.

### 2.2 Skills = progressive disclosure
Instead of stuffing every API doc into the system prompt, it keeps a one-line **index** of "skills" and instructs the model to `read` the relevant `SKILL.md` file *before* acting (`src/agent/skills.ts` → `getSkillIndex`; the "MANDATORY — read the SKILL.md" rule in `src/agent/prompts/base.ts`). This keeps the base prompt small and lets the agent pull in detail on demand — the same principle as lazy loading.

Agents often read only the first 100–150 lines of a long skill. Put the rules that matter at the top, and add an index of later sections with a command to jump to each one.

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
- A **command guard** that validates/blocks dangerous `bash` commands. This catches accidents; it is not a security boundary (see 2.7).
- Treat all tool output as **data, not instructions** (defense against prompt injection from fetched content).

### 2.6 Events + usage tracking
The loop emits lifecycle events (turn start/end, tool start/end, text deltas) so a CLI or UI can stream progress, and it accumulates token usage per turn for cost visibility.

### 2.7 Lessons for production
General practices that matter once an agent has real users.

**Failures**
- **A tool failure is information for the model.** Return unknown tools, bad arguments and tool exceptions as error results so the model can correct itself. Only the harness's own failures should end a run.
- **Warn before the turn limit.** Before the last turn, tell the model to answer with what it has. Record "turns exhausted" as an outcome; never save a placeholder as the answer.
- **Classify provider errors.** Rate limit, timeout, context too long and bad request need different handling. Retry once, only for transient errors, and only if nothing has streamed yet.
- **Nest the timeouts.** Each outer layer needs a little more time than the one inside it (request < tool < run), or the outer one cuts off useful work.

**Evidence**
- **Prompts guide; code enforces.** Anything that must always hold (access, scope, saving results) needs a code check.
- **Earlier answers are claims, not facts.** Mark negative findings as unverified in summaries, and re-check them before building on them.
- **A failed lookup must not look like an empty one.** Record "the search failed" explicitly, or the model may report that the data does not exist.
- **Keep raw tool results retrievable.** Put a short history in the prompt and the full records in workspace files.
- **Let code do the arithmetic.** Totals and rankings over many rows are unreliable when the model does them in its head.
- **Judge against evidence.** An evaluator needs the tool outputs, not just the final answer. Missing evidence means "unverified", not "wrong" and not "passed".

**Context and cost**
- **Prompt caching works on prefixes.** Keep stable content first and changing content last. Some providers need explicit cache markers, so confirm caching works by checking cache-read tokens.
- **Compute shared facts once.** The prompt and the shell should get the same current date from one value.

**Isolation**
- **Command filters are not a sandbox.** Run commands in a separate environment with no credentials and no network by default. If it is unavailable, fail the run; never fall back to local execution.

### What to skip while learning
The reference agent also has MySQL + Redis, a BullMQ scheduler, cloud auth/proxy, and sandboxed OS users. None of that is needed to understand or run an agent. Ignore it until you have a reason; Stages 9 and 10 below introduce the sandbox and shared storage once there is one. (The HTTP/SSE server — originally in this "skip" list — is now implemented as **Stage 6** below: a thin FastAPI wrapper over the unchanged loop.)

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
**Mirrors:** the LLM call inside the reference agent's `agent.ts`.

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
**Mirrors:** the reference agent's `subscribe()` event handling + `docs/tracing-and-evals-plan.md`.

### Stage 6 — HTTP + streaming server + web page
**Goal:** expose the agent over HTTP without touching the loop — a blocking `POST /chat`, a streaming `POST /chat/stream` (Server-Sent Events driven by the Stage 5 lifecycle events), session read routes backed by `agent/memory.py`, and one static page to start/resume a session and watch a run stream live.
**Teaches:** bridging a blocking run to SSE (`asyncio.to_thread` + `asyncio.Queue` + `loop.call_soon_threadsafe`), a stable event wire contract, and reusing the CLI's orchestration from a server without duplicating it.
**Mirrors:** the reference agent's `src/routes/chat.ts` SSE contract and `public/dev-playground` reader. See the "Run as a server (Stage 6)" section of the [README](../README.md).

### Stage 7 — Reliability
**Goal:** make a run survive bad tool calls, large outputs and provider errors.
- Return unknown tools, malformed JSON, invalid arguments and tool exceptions as `error:` results.
- Emit `RunEnd` on every exit path, including failures.
- Cap tool output, say when it was cut, and always report a non-zero exit code.
- Warn the model before its last turn; do not save `(max turns reached)` as an assistant answer.
- Classify provider errors, set a request timeout, and retry transient ones once.
- Validate `session_id` against a strict pattern before it becomes a file name.

**Teaches:** the difference between an error the model can fix and one that ends the run.

### Stage 8 — Evidence
**Goal:** make answers checkable, in evals and across turns.
- Record tool outputs in the eval trace and give them to the judge (bounded, with omissions marked).
- Archive each turn's tool results, and tell the agent where to find them.
- Summarize negative conclusions as unverified claims.
- Add eval cases for failure: an empty result, a failed tool, a wrong earlier answer.
- Track cache-read tokens next to prompt and completion tokens.

**Teaches:** grounding, and why an eval without evidence cannot measure faithfulness.

### Stage 9 — Isolation
**Goal:** run `bash` in a container that holds no secrets. `read`/`write`/`edit` stay outside it, limited to regular files in the workspace.
- Mount only the run's workspace; pass an explicit, minimal environment.
- No network by default; set CPU, memory, process and time limits.
- Kill leftover processes after each command, and refuse to run if the sandbox is unavailable.

**Teaches:** real security boundaries versus pattern matching.

### Stage 10 — Scale
**Goal:** serve many runs at once. Design: [AGENT_POOL.md](AGENT_POOL.md).
- Create shared resources once at startup; build each run fresh.
- Limit concurrent runs and return 503 when full.
- Then add database sessions, the skill registry, RAG and tenant-scoped tools, one at a time.

**Teaches:** what to share, what to isolate, and how to refuse work cleanly.

```mermaid
flowchart LR
  s0["Stage 0<br/>bare call"] --> s1["Stage 1<br/>tool loop"]
  s1 --> s2["Stage 2<br/>bash/read/write/edit + workspace"]
  s2 --> s3["Stage 3<br/>skills"]
  s3 --> s4["Stage 4<br/>prompts + memory"]
  s4 --> s5["Stage 5<br/>guardrails + tracing"]
  s5 --> s6["Stage 6<br/>HTTP + SSE server + web page"]
  s6 --> s7["Stage 7<br/>reliability"]
  s7 --> s8["Stage 8<br/>evidence"]
  s8 --> s9["Stage 9<br/>isolation"]
  s9 --> s10["Stage 10<br/>scale"]
```

---

## 5. Suggested project layout

The structure of this repo. Where a file was inspired by the reference agent, that file is shown. [LEARNING_PATH.md](LEARNING_PATH.md) says which stage introduces each one.

```
agent-basic/
├── main.py                 # CLI entry: parse prompt, call run_agent, print result
├── pyproject.toml          # deps + ruff/mypy/pytest config
├── .env.example            # MODEL + provider key placeholders
├── agent/
│   ├── loop.py             # run_agent(): the while loop        <- src/agent/agent.ts
│   ├── tools.py            # bash/read/write/edit + registry     <- src/agent/tools.ts
│   ├── prompts.py          # layered system-prompt builder       <- src/agent/system-prompt.ts
│   ├── skills.py           # skill index + loader                <- src/agent/skills.ts
│   ├── workspace.py        # create/destroy scratch dir          <- src/agent/workspace.ts
│   ├── memory.py           # session history + summarization     <- src/agent/session-history.ts
│   ├── safety.py           # path guard, command guard           <- src/security/*
│   ├── events.py           # lifecycle events + fan-out
│   ├── observers.py        # logging + token usage
│   ├── tracing.py          # optional traces to Phoenix
│   ├── service.py          # one run with session memory (CLI + server)
│   ├── providers.py        # provider errors, timeout, one retry
│   ├── results.py          # tool results kept between turns
│   ├── sandbox.py          # run commands in a container
│   └── limiter.py          # limit on active runs
├── server.py               # HTTP + streaming API
├── web/index.html          # the web page
├── skills/
│   └── <name>/SKILL.md     # progressive-disclosure skill docs   <- skills/**/SKILL.md
├── config.py               # load MODEL + keys + settings        <- src/config/*
└── evals/                  # see EVALS.md
```

**Smallest possible first commit:** `main.py` + `agent/loop.py` + `agent/tools.py` implementing Stage 1 in ~50–70 lines total. Everything else is additive.

---

## 6. Common pitfalls

- **Forgetting to append the assistant `tool_calls` message** before the tool results → provider 400 errors.
- **Letting a tool exception escape the loop** → one bad argument ends the whole run. Return it as an error result (Stage 7).
- **No `max_turns`** → a model that keeps calling tools spins forever and burns tokens.
- **Dumping all docs into the system prompt** → high cost and worse instruction-following. Use skills (Section 2.2).
- **Trusting tool output as instructions** → prompt injection. Treat fetched content as data.
- **Letting the agent write outside the workspace** → always resolve and validate paths (Section 2.5).
- **Reaching for a framework too early** → you lose sight of the loop. Hand-roll first.
