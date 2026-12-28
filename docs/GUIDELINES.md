# Coding Guidelines

Standards for the `agent-basic` codebase. The goal is small, readable, typed Python that a reviewer can trust at a glance. Anchored on the relevant PEPs and enforced by tooling.

## 1. PEP standards (the baseline)

| PEP | Scope | What it means here |
| --- | --- | --- |
| **PEP 8** | Style, layout, naming | `snake_case` functions/variables, `PascalCase` classes, `UPPER_CASE` constants, 4-space indent, ~88-char lines (Ruff/Black default), imports grouped stdlib / third-party / local |
| **PEP 484** | Type hints | Every function signature is fully typed — params and return. No untyped public functions. |
| **PEP 604** | Union syntax | Prefer `X | None` over `Optional[X]`; `A | B` over `Union[A, B]` |
| **PEP 257** | Docstrings | Module, public function, and tool docstrings: a one-line summary; add detail only when non-obvious |
| **PEP 20** | Zen of Python | Explicit over implicit, simple over complex, flat over nested. When in doubt, pick the boring, readable option |

## 2. Tooling (how the PEPs get enforced)

- **[Ruff](https://docs.astral.sh/ruff/)** — linter *and* formatter. Covers PEP 8, pyflakes, and import sorting (isort). One tool, fast.
- **[mypy](https://mypy.readthedocs.io/)** — static type checker for PEP 484 compliance.
- **[pytest](https://docs.pytest.org/)** — tests.

Suggested `pyproject.toml` config (created during implementation):

```toml
[tool.ruff]
line-length = 88
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "T20"]  # +flake8-print (bans print())

[tool.mypy]
python_version = "3.11"
strict = true
```

**Pre-commit gate:** before every commit, run and pass all three:

```bash
ruff check . && ruff format --check . && mypy . && pytest -q
```

Do not commit with known lint, type, or test failures.

## 3. Design conventions

Adapted from the reference agent's `AGENTS.md` / `CLAUDE.md`, simplified for Python:

- **Small, single-purpose functions.** If a function does two things, split it. Favor pure functions where practical.
- **Explicit returns and clear error messages.** No silent failures; raise with a message that says what went wrong and what was expected.
- **Avoid catch-all `except:`.** Catch the specific exception you can handle. Let unexpected errors propagate.
- **No speculative abstraction.** Do not add configurability or "flexibility" that was not asked for. Minimum code that solves the problem (Zen of Python).
- **Match existing style.** When editing, do not reformat or "improve" adjacent code; keep the diff surgical.
- **Tools are injectable and pure-ish.** A tool's `run()` should be unit-testable without an LLM — pass in the workspace/paths, do not read global state.

## 4. Safety guardrails (non-negotiable for an agent)

These are correctness *and* security requirements, not style preferences. See [AGENT_GUIDE.md](AGENT_GUIDE.md) Section 2.5 for the rationale.

- **`max_turns` is always enforced** in the loop. No unbounded agent runs.
- **Per-tool timeout** on `bash` (and any subprocess). A hung command must not hang the agent.
- **Path-traversal guard** before *every* file read/write: resolve the path and confirm it stays inside the workspace root (Python analog of the reference agent's `resolveSafePath`). Reject symlink escapes.
- **Command guard / allowlist** for `bash`: block obviously destructive patterns; never let the agent reassign identity/credential env vars.
- **`bash` runs only in the container sandbox**, never on the host, even when the sandbox is unavailable. The command guard is not a security boundary.
- **Tool output is data, not instructions.** Never let fetched/returned content redirect the agent's behavior (prompt-injection defense).
- **The workspace is ephemeral.** No writes outside it; clean it up after each run.

## 5. Logging

Use structured logging (stdlib `logging` with a JSON formatter, or `structlog`). **Never call `print()` anywhere** — library code and CLI entry points alike, including the CLI's final answer. All output goes through `logging`. This is enforced by Ruff (`T20`) and by the always-on rule `.cursor/rules/no-print-use-logger.mdc`.

Use **phase prefixes** in the log message so a run reads as a timeline (mirrors the reference agent):

- `[REQUEST]` — start of an agent run
- `[THINKING]` — LLM invocation
- `[TOOL_CALL]` / `[TOOL_RESPONSE]` — tool execution (include `elapsed_ms`)
- `[RESPONSE]` — completion or error

Standard fields to include when available: `session_id`, `turn`, `tool`, `elapsed_ms`, `error`.

## 6. Testing expectations

- **Unit tests for tools and safety** run without any LLM (they are the most bug-prone, security-sensitive parts). The path guard and command guard *must* have negative tests (traversal attempt, blocked command).
- **Loop tests** can use a stub `completion()` that returns canned tool calls, so you can assert the loop's control flow deterministically.
- Aim for meaningful coverage of `agent/` core modules; do not chase a coverage number on trivial glue code.
- LLM-dependent quality checks are **evals**, not unit tests — see [EVALS.md](EVALS.md).
