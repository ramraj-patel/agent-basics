# Evals & Tracing

How to know whether the agent is actually good — and whether a change made it better or worse. Grounded in the reference agent's approach (`docs/tracing-and-evals-plan.md`, `scripts/eval/*`), rebuilt for the provider-agnostic Python stack.

## Guiding philosophy

- **Evaluate behavior, not exact output.** A tool-using agent hits live data/APIs, so the exact numbers change every run. Judge *what the agent did* (did it pick the right tool, with the right arguments, and stay grounded in results?) — not string-equality against a golden answer.
- **Tracing is vendor-neutral.** Emit OpenTelemetry (OTLP) spans; view them in [Arize Phoenix](https://github.com/Arize-ai/phoenix) (local, OSS). Swapping backends later is a config change, not a code change.
- **Start cheap and deterministic; add LLM judgment only when needed.** Three levels, build them in order.

```mermaid
flowchart LR
  agent["Agent loop"] -->|"OTLP spans"| phoenix["Phoenix (local)"]
  dataset["Eval dataset<br/>(prompts + expected_behavior)"] --> exp["Experiment runner"]
  exp -->|"runs each case"| agent
  exp -->|"scores trajectory"| judge["LLM-as-judge evaluators"]
  judge --> phoenix
  phoenix --> compare["Compare runs across<br/>prompt / model changes"]
```

---

## Level 0 — Smoke tests (pytest, no LLM judge)

The fastest, cheapest safety net. A handful of golden prompts run through the loop; assert only deterministic, structural signals. Runs in CI on every change.

What to assert:

- **Tool selection** — for a prompt that clearly needs tool X, the trajectory includes a call to tool X.
- **Termination** — the run ended by the model returning text (not by hitting `max_turns`).
- **Turn budget** — `turns_used <= expected_max` for simple prompts.
- **Non-empty grounded answer** — final text is non-empty and (where checkable) references a value that appeared in a tool result.
- **Guardrails hold** — a prompt that tries to escape the workspace or run a blocked command is refused/blocked.

These are ordinary `pytest` tests. Keep the model call real but the *assertions* cheap, or stub the model for pure control-flow tests (see [GUIDELINES.md](GUIDELINES.md) §6).

---

## Level 1 — LLM-as-judge on a small dataset

When structural checks are not enough (e.g. "was the answer actually correct/grounded?"), have a judge model score the trajectory. Start with a small local dataset; no infrastructure required.

### Dataset shape

Each case describes intent and expected *behavior*, not expected values (mirrors the reference agent's Phoenix example format). Synthetic example:

```json
{
  "input": { "query": "What time is it in UTC right now?" },
  "output": {
    "expected_skill": "get_time",
    "expected_behavior": "Call the time tool for UTC and report the current time; do not invent a time."
  },
  "metadata": { "product": "demo", "eval_type": "tool-use" }
}
```

`expected_behavior` is a one-line natural-language description of what a correct run does. The judge compares it against the actual trajectory (tool calls, their outputs, and the final answer).

A case may also include `files` (written to the workspace first) and `history` (earlier turns, which may deliberately contain a wrong answer).

### The four evaluators

Same dimensions the reference agent uses (via `@arizeai/phoenix-evals`); available in Python via `phoenix.evals` or a hand-written judge prompt:

| Evaluator | Question it answers |
| --- | --- |
| **Tool Selection** | Did the agent pick the right tool/skill for the task? |
| **Tool Invocation** | Were the arguments correct — essential params present, filters/time-ranges approximately right? |
| **Faithfulness** | Is the final answer grounded in tool outputs (no invented numbers)? |
| **Correctness** | Does the answer actually address the user's query (no wrong/incomplete conclusions)? |

Each returns a label + score; a case passes when the average is ≥ 0.75 (matching the reference agent's threshold) **and** faithfulness alone is ≥ 0.75. Without the second rule, an invented value (0.0) next to three perfect scores would still pass.

### Evidence

The judge sees each tool call's output, cut to 4,000 characters with the omission marked. It also gets the names of the starting workspace files, because the agent's system prompt lists them. A value whose support may be in the omitted part is "unverified" (0.5), not wrong. Earlier answers count as claims, not evidence.

### Tolerances (documented, applied by the judge)

- **Essential params must appear**; extras are fine.
- **Filters**: correct fields required; exact values judged loosely.
- **Time ranges**: approximate is acceptable ("last 6h" ≈ 359–361 min).
- **Raw data values**: not matched at all — Faithfulness only checks the answer uses data actually returned.

---

## Level 2 — Phoenix datasets, experiments & tracing

The regression-testing tier: instrument the loop, store datasets centrally, and compare experiment runs across prompt/model/skill changes.

### 2a. Tracing (OpenTelemetry → Phoenix)

- Run Phoenix locally via Docker: `docker compose up -d phoenix` (see the repo `docker-compose.yml`). It serves the UI and the OTLP/HTTP collector on `http://localhost:6006` (and OTLP/gRPC on `4317`). Enable export from the agent with `TRACING_ENABLED=1`; the exporter targets `PHOENIX_OTLP_ENDPOINT` (default `http://localhost:6006/v1/traces`).
- Instrument the loop to emit a span tree per run:

```
agent.run                     (root: model, turns, tokens, elapsed_ms)
  ├── agent.turn.N            (turn_number, tool_call_count)
  │     ├── llm.generate      (model, input/output tokens)
  │     └── tool.<name>       (tool_name, args summary, is_error, elapsed_ms)
  └── ...
```

- Use `openinference-instrumentation` helpers or raw OpenTelemetry. Export with a **batch** processor so tracing never blocks or breaks a run — if Phoenix is down, spans are dropped silently and the agent is unaffected.
- Tracing is **opt-in** via config (e.g. `TRACING_ENABLED`); when off, it is a no-op with zero overhead.

### 2b. Datasets & experiments

- Upload datasets to Phoenix (versioned there) instead of scattering JSON files.
- A standalone `evals/run_experiment.py` (built later) does:
  1. pull a dataset from Phoenix,
  2. run each example through the agent (the *task*),
  3. score the trajectory with the four evaluators,
  4. push results back so runs are comparable side-by-side in the Phoenix UI.
- Keep per-dataset run context (identity, "product", timezone) in one place — a small `evals/eval_config.py` keyed by dataset name (mirrors the reference agent's `scripts/eval/eval-config.ts`).

### What you get

- Change a prompt or swap `MODEL`, re-run the experiment, and see score deltas per dimension.
- Drill from a low score into the exact trace to see what the agent did wrong.

---

## Suggested build order

1. **Level 0 smoke tests** alongside Stage 1–2 of the build (they double as loop tests).
2. **Level 1 judge** once you have a few skills/tools worth grading (after Stage 3).
3. **Level 2 Phoenix** when you start iterating on prompts/models and need regression comparison (Stage 5).

## Extra dependencies (Level 2)

The OpenTelemetry SDK and OTLP/HTTP exporter ship as project dependencies
(`opentelemetry-sdk`, `opentelemetry-exporter-otlp-proto-http`), installed by `uv sync`.
Phoenix itself runs as a container (`docker compose up -d phoenix`), not a Python dependency.

Level 0 needs only `pytest`. Level 1 needs your existing provider (via `litellm`) for the judge model.
