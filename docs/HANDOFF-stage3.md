# Handoff — resume at Stage 3

Self-contained handoff for the session that builds **Stage 3 (Skills)**. Read
`AGENT_GUIDE.md`, `GUIDELINES.md`, `EVALS.md`, and the original `HANDOFF.md`
first, then this file.

## Current state
- Repo remote `origin` = `https://github.com/ramraj-patel/agent-basics.git` (private).
  `main` tracks `origin/main`; working tree clean.
- **Stages 0–2 complete, committed, tagged, pushed:**

```
20fc52d (tag: v0.2.0, origin/main) Stage 2: real primitives + workspace + guards
3f5a03b (tag: v0.1.0) chore: enforce no-print / use-logger coding rule
6539b98 Stage 1: tool loop with get_time + Level 0 smoke tests
2301bdb Stage 0: project bootstrap + bare completion() call
```

## Layout / architecture
- `config.py` — loads `MODEL` from `.env` (raises if unset).
- `main.py` — CLI entry; creates a `Workspace`, calls `build_tools(root)`, runs
  `run_agent(prompt, tools=...)`, logs the answer. No `print` anywhere.
- `agent/loop.py` — `run_agent()` while-loop. Workspace-agnostic: uses
  `default_tools()` (get_time only) when `tools is None`. Stops on no tool_calls;
  enforces `max_turns` (default 10). Phase-prefixed logging.
- `agent/tools.py` — `Tool` (pydantic args → OpenAI JSON schema, `.run()`),
  `get_time`, workspace-bound `bash`/`read`/`write`/`edit` factories,
  `build_tools(root, bash_timeout=30)`, `default_tools()`.
- `agent/safety.py` — `resolve_safe_path` (blocks `..`, absolute, symlink escapes),
  `assert_safe_command` (regex denylist), `SafetyError` hierarchy.
- `agent/workspace.py` — ephemeral `Workspace` (create/destroy/context manager).
- `tests/` — `conftest.py` (sets `MODEL` for hermetic imports), `test_loop.py`
  (stubbed `completion()`), `test_tools.py`, `test_safety.py`, `test_workspace.py`.
  **27 tests, all pass.**
- `.cursor/rules/no-print-use-logger.mdc` — always-on rule.

## Environment
Python 3.11 via `uv`. Provider: Vertex AI (`vertex_ai/gemini-2.5-flash`, project
`it-vertex-dev-01`, `us-east4`, creds outside repo). `.env` gitignored;
`litellm[google]` installed (required for Vertex auth).

## Conventions & gotchas
- **DoD gate (pass before every commit):**
  `uv run ruff check . && uv run ruff format --check . && uv run mypy . && uv run pytest -q`
  mypy `strict`; ruff selects `E,F,I,UP,B,T20` (T20 bans `print()`); `docs/`
  excluded from ruff; pytest `pythonpath=["."]`.
- **No `print()` ever — use a module `logger`** (so the CLI's final answer is on stderr).
- One stage per commit; only commit/tag/push when the user explicitly asks.
- GateGuard hook: every file write is blocked on first attempt and demands 4 facts
  (callers, no-duplicate via Glob, data-file fields, verbatim user instruction).
  Present them, then retry the identical write.
- GitHub via `gh` CLI only. If mypy reports a missing `.venv/.../*.py` after a
  dependency change: `rm -rf .mypy_cache` and re-run.

## Next: Stage 3 — Skills (progressive disclosure)
Goal (AGENT_GUIDE §2.2 / §4): a `skills/<name>/SKILL.md` folder + `agent/skills.py`
that builds a one-line **skill index** injected into the system prompt, plus a
"MANDATORY: read the relevant SKILL.md before acting" instruction.
**Acceptance:** the agent reads the correct `SKILL.md` before acting.

**Key decision:** the existing `read` tool is workspace-scoped, so it cannot read
repo `skills/*/SKILL.md`. Recommended: add a dedicated `read_skill(name)` tool/
loader in `agent/skills.py` that reads from `skills/`, and inject
`get_skill_index()` into the `system` string passed to `run_agent`. Full layered
prompt composition is Stage 4 — keep Stage 3 a light injection.

**Evals:** bring up **Level 1** LLM-as-judge over a small
`{query, expected_skill, expected_behavior}` dataset (see `EVALS.md`). Keep Level 0
pytest smoke tests deterministic (stubbed `completion()`), no network.

**Done when:** DoD gate green, a test that the correct skill is selected, then a
single Stage 3 commit + `v0.3.0` tag (only when the user asks).
