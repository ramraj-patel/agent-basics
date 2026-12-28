# Scaling Design: Shared Resources and Bounded Runs

This is the design for Stage 10 in [AGENT_GUIDE.md](AGENT_GUIDE.md). Do Stages
7–9 first: more concurrency multiplies reliability and isolation problems.

**Decision:** share expensive resources, build every run fresh, and limit how
many runs are active. Do not pool agents. An earlier draft pooled pre-warmed
"agent shells"; Section 5 explains why that was dropped.

---

## 1. Problem Statement

### Current architecture

Every call to `POST /chat` or `POST /chat/stream` runs through `run_prompt()`
in `agent/service.py`, which constructs the full agent execution stack from
scratch:

```
run_prompt()
  ├── load_session()          read .sessions/<id>.json from disk
  ├── _OutcomeCollector()       fresh instance
  ├── LoggingSubscriber()     fresh instance
  ├── UsageTracker()          fresh instance
  ├── build_tracer()          fresh SpanTracer on the shared provider
  ├── build_skill_tool()      glob skills/*/SKILL.md, build Tool
  ├── Workspace.create()      tempfile.mkdtemp()
  ├── build_tools()           5 Tool objects (closures over tmpdir)
  ├── compose_system_prompt() string concatenation
  └── run_agent()             fresh messages list, Usage accumulator
```

After the run, the workspace is destroyed. Only the tracer provider is reused
across requests (step 1 of Section 6).

This works today because every object is cheap: closures, dataclasses, small
string concatenations. The bottleneck is the LLM API call (seconds), not object
construction (microseconds).

### Why this breaks at scale

Three planned additions change the cost profile:

- **RAG** -- Vector store client initialization, embedding model warm-up, and
  index connection setup are expensive. Doing this per-request adds hundreds of
  milliseconds of latency and burns file descriptors / sockets that should be
  pooled.

- **Database-backed sessions** -- Replacing the JSON-file session store with a
  real database requires a connection pool. Opening a fresh connection per
  request is wasteful and will exhaust database connection limits under load.

- **Multi-tenant API query-layer skills** -- Tenant-scoped HTTP clients, auth
  token caches, and rate limiters should be shared across requests, not rebuilt
  every time.

At millions of requests per day (~12+ req/sec sustained, with bursts
significantly higher), per-request construction becomes a measurable overhead
and a source of resource exhaustion: file descriptors, database connections, and
vector store sockets.

### Goal

Share the expensive resources and limit how many runs are active, while keeping
per-request isolation guarantees intact. No compromises on logging, session isolation,
memory management, ephemeral workspaces, or thread safety.

---

## 2. Design Constraints (Non-Negotiable)

These properties are preserved from the current design. Any scaling design
that violates them is rejected.

### Logging

- Each request gets its own `LoggingSubscriber` and `UsageTracker` instances.
- The `fan_out()` dispatcher isolates subscribers from each other: a broken
  subscriber is logged and skipped, never crashing the run.
- Per-request `SpanTracer` instances hold mutable span references for exactly
  one run.

### Session isolation

- No cross-contamination of conversation history or tenant data between
  concurrent requests.
- A request for `session_id=X` must never see turns from `session_id=Y`.
- Tenant context (tenant_id, permissions, rate-limit bucket) is bound at
  request time and never leaks to another request.

### Memory management

- Rolling summarization via `maybe_summarize()` stays intact: once turn count
  exceeds the threshold, the oldest turns are folded into a summary via an LLM
  call.
- Session reads and writes remain serialized per `session_id` (currently via
  `_session_lock()`).

### Ephemeral workspaces

- Each run gets its own `tempfile.mkdtemp()` directory.
- The `bash`, `read`, `write`, and `edit` tools are scoped to that directory
  via closures.
- The workspace is destroyed when the run ends, regardless of success or
  failure.
- No file leakage between requests.

### Thread safety

- Per-session locks prevent interleaved writes to the same session.
- No shared mutable state between concurrent runs.
- The run limiter must be thread-safe.

---

## 3. What Can Be Shared vs What Must Stay Per-Request

### Shared (created once at startup)

These are expensive to create, safe to share (read-only or internally
synchronized), and benefit from reuse:

- **LLM client / HTTP connection pool** -- `litellm` manages this internally
  via `httpx`, so reuse one configured client.
- **RAG client** -- Vector store connection, embedding model handle, and index
  references. Created once, used read-only by concurrent runs.
- **Database connection pool** -- A bounded pool (e.g., asyncpg, SQLAlchemy
  pool) shared across all requests. Replaces the per-request file I/O for
  session storage.
- **Tracer provider + batch span processor** -- one per process, in
  `agent/tracing.py` (done). Creating one per request left an exporter thread
  behind each time.
- **Skill registry** -- `SkillRegistry` holds the skill index, tool
  definitions, and guide content. Shared read-only; reloaded atomically (see
  Section 7).
- **Multi-tenant auth token cache and HTTP session pool** -- Shared `httpx`
  client with connection pooling and a thread-safe token cache keyed by
  tenant_id.

### Per-run (created at start, destroyed at end)

These carry mutable per-run state or must be isolated for correctness:

- **Workspace tmpdir** -- Fresh `tempfile.mkdtemp()`, destroyed when the run ends.
- **Workspace-bound tools** -- `bash`, `read`, `write`, `edit` closures over
  the tmpdir path. Cannot be reused because the path changes every run.
- **Subscribers list** -- `LoggingSubscriber`, `UsageTracker`,
  `_OutcomeCollector`, caller's `on_event`. Each accumulates state for one run.
- **SpanTracer instance** -- Holds mutable span references (`_run`, `_turn`,
  `_llm`, `_tool`) for exactly one run.
- **Messages list** -- Conversation history snapshot plus the new prompt.
  Mutated during the run as the model generates responses and tool results are
  appended.
- **Tenant context** -- `tenant_id`, permissions, rate-limit bucket. Passed
  into the run explicitly; never stored on a shared object.

---

## 4. Architecture

```
process startup
  └── Resources (one per process)
        db pool, http client, tracer provider, skill registry, rag client

request
  ├── take ownership of the session     busy → 409
  ├── take a run slot                   full → 503 + Retry-After
  ├── build the run: workspace, tools, subscribers, skill snapshot, tenant
  ├── run_agent(...)                    the loop is unchanged
  └── finally: destroy workspace, release slot, release session
```

### Shared resources

Not built yet; the tracer provider lives in `agent/tracing.py` (Section 6, step 1).

```python
@dataclass(frozen=True)
class Resources:
    tracer_provider: TracerProvider | None
    skills: SkillRegistry
    # Added when each step needs it: db_pool, http_client, rag_client
```

Create it in FastAPI's `lifespan` handler and close it there on shutdown. Each
client manages its own connections, reconnects and thread safety.

### Limiting runs

- One semaphore with `max_concurrent_runs` permits.
- Wait briefly for a slot (a few seconds), then return 503 with `Retry-After`.
- Take session ownership *before* the slot, so a second message to a busy
  session does not use up capacity while it waits.
- Release both in `finally`, on success, failure and cancellation.

### Choosing the limit

Active runs = arrival rate x run duration. At 12 requests/sec and an assumed 30
seconds per run, about **360 runs** are active at once. CPU count is the wrong
starting point, because runs spend most of their time waiting on the model.

- Measure run duration first, then set the limit from memory, sandbox capacity
  and provider rate limits. Load-test it.
- `asyncio.to_thread` uses a default pool of at most 32 threads (fewer on small
  machines), which silently caps concurrency. Give runs their own
  `ThreadPoolExecutor` sized to the limit.
- Reach the total by adding containers. If the loop later becomes async, the
  thread pool goes away and this design stays the same.

### Health and shutdown

- `/health` reports active runs, the limit, and whether each shared resource
  is reachable.
- Track slot wait time and the number of refused requests.
- On shutdown: refuse new runs, wait for active ones up to a deadline, cancel
  the rest, then close shared resources.

### Retrying safely

Retry a run elsewhere only after an explicit "full" response. If a response was
lost, the work may already have started; running it again can repeat paid work
and side effects.

---

## 5. Why Not Pool Agents

- **A shell holds nothing of its own.** It only points at shared resources, so
  a pool of shells is a semaphore with extra lifecycle code.
- **Evicting a shell repairs nothing.** If the database is down, every
  replacement shell points at the same database. The client has to recover.
- **Reuse adds risk.** Per-run state must be cleared perfectly every time. A
  fresh run has nothing to clear.
- **Setup is cheap.** Building the per-run objects takes far less time than one
  model call. If a profile ever shows otherwise, share that one resource.

Trade-off: the limit is per process. A fair limit across containers or tenants
needs a shared store and should wait until there is a real need.

---

## 6. Migration Path

Each step ships and is tested on its own.

1. **Shared tracer provider (done).** Created on the first traced run, flushed
   when the server stops and closed when the process exits. `Resources` waits
   until there is a second thing to share.
   *Check:* 100 concurrent runs create one provider.
2. **Run limit (done).** `agent/limiter.py`: a slot per run, held until the run
   really ends, on a dedicated executor. A busy session gets 409, a full server
   503, and stopping waits for active runs. `/health` is not built yet.
   *Check:* with a limit of 2, a third concurrent request gets 503, and a failed
   run gives its slot back.
3. **Database sessions.** Replace the JSON files. Replace the in-process session
   lock with ownership held in the database, so it works across containers. Give
   each run an ID and reject writes from a run that lost ownership.
   *Check:* two containers cannot interleave turns in one session.
4. **Skill registry** with snapshots and reload (Section 7).
   *Check:* a run started before a reload keeps its original skills.
5. **RAG.** Add the client to `Resources` and expose a `retrieve` tool. The
   server supplies `tenant_id`; the model never does. Treat results as data, and
   report a failed search differently from an empty one.
   *Check:* tenant A can never retrieve tenant B's documents.
6. **Tenant-scoped query tools.** Same rule: identity and credentials are added
   outside the model's reach and checked in code.

---

## 7. Hot-Reload Skills

### Current state

Skills are already lazy-loaded. The system prompt carries only a one-line
index built by `get_skill_index()` in `agent/skills.py`. The full `SKILL.md`
content is read on-demand when the agent calls the `read_skill` tool.

The index is rebuilt every request inside `compose_system_prompt()` in
`agent/prompts.py`, so a new skill dropped into `skills/` would appear on the
next request. However, at scale:

1. The index is embedded in the system prompt at the start of the run. Mid-run
   skill additions are invisible to that run.
2. Globbing `skills/*/SKILL.md` on every request adds filesystem I/O that
   compounds under load.

### Two types of skills

Both must be supported:

**Instruction-only skills** -- A `SKILL.md` that teaches the agent a procedure
using tools it already has. No executable code, no new tools. Examples:
`word-count`, `json-format`.

Build this type first; it covers most needs.

**Executable skills** -- A `SKILL.md` plus a `skill.py` that registers new
`Tool` objects and may need setup/teardown. Example: a `query-metrics` skill
that calls an internal API with tenant-scoped authentication. These are
authored exclusively by internal developers and operators -- trusted code, no
sandboxing required. Add one only when the server must control a step
(credentials, validation, a transaction). Its code runs in the server process,
outside the Stage 9 sandbox, so it must never execute model-written commands.

### Skill package structure

```
skills/
  word-count/              # instruction-only (unchanged)
    SKILL.md

  query-metrics/           # executable skill
    SKILL.md               # required: tells the agent when/how to use the tools
    skill.py               # implements SkillModule protocol
```

### SkillModule protocol

What a `skill.py` must implement:

```python
from typing import Protocol

class SkillModule(Protocol):
    def setup(self, ctx: SkillContext) -> None:
        """Called once when the skill is loaded.

        ctx provides shared resources: db_pool, http_client, config.
        """

    def teardown(self) -> None:
        """Called before the skill is unloaded or before reload."""

    def tools(self) -> list[Tool]:
        """Return Tool objects this skill contributes to the agent."""
```

- `setup()` handles expensive one-time initialization: authenticate to APIs,
  open connections, warm caches.
- `tools()` returns standard `Tool` objects (same class from `agent/tools.py`)
  that are merged into the agent's tool registry.
- `teardown()` cleans up resources before a reload or shutdown.
- `SKILL.md` is always required. It teaches the agent when and how to use the
  tools that `skill.py` provides.

### Approaches evaluated

**A. Filesystem watch + cached index (simplest, instruction-only)**

- Watch `skills/` with `watchdog` or `inotify`; on change, re-scan and swap
  the cached index under a lock.
- Pros: zero-downtime, trivial to implement.
- Cons: filesystem-only; does not support executable skills or non-local
  sources (database, S3).

**B. Skill registry with snapshot isolation (recommended)**

- A `SkillRegistry` singleton manages both skill types.
- Holds an immutable `SkillSnapshot` containing: index string, tool dict,
  guide dict, version number.
- `reload()` builds a new snapshot atomically; in-flight runs keep their old
  snapshot reference.
- Triggered by: filesystem watcher, admin API (`POST /admin/skills/reload`),
  or periodic poll.
- Sources are pluggable: filesystem, database table, S3 prefix, API endpoint.
- Supports multi-tenant skill sets (tenant X sees skills A,B; tenant Y sees
  skills B,C).

**C. Sandboxed plugin execution (not needed)**

- Full sandboxing with restricted imports and resource limits.
- Only necessary when untrusted users write skills. Since only internal
  developers and operators author skills, this complexity is not warranted.
  Can be added later if the trust boundary changes.

**Decision: Option B.**

### SkillSnapshot (immutable)

```python
@dataclass(frozen=True)
class SkillSnapshot:
    version: int
    index: str                     # one-liner-per-skill for the system prompt
    tools: dict[str, Tool]         # merged Tool objects from executable skills
    guides: dict[str, str]         # skill_name -> SKILL.md content
```

A snapshot is created once and never mutated. Each run captures a
reference when it starts. Multiple snapshots may coexist: the current one (served
to new requests) and older ones (still held by in-flight runs).

### Hot-reload lifecycle

```
reload() acquires _reload_lock
  │
  ├─ 1. Scan skill sources for new, changed, or removed skills
  ├─ 2. For new/changed executable skills:
  │     importlib.util.module_from_spec() → load into a fresh module namespace
  ├─ 3. Call setup(ctx) on new skill modules
  │     ctx carries shared resources: db_pool, http_client, config
  ├─ 4. Build NEW SkillSnapshot (immutable):
  │     - index: merged one-liners from all SKILL.md files
  │     - tools: merged Tool dicts from all executable skills
  │     - guides: merged SKILL.md contents
  │     - version: previous + 1
  ├─ 5. Atomic swap: _current = new_snapshot
  ├─ 6. Grace period for in-flight runs holding old snapshot to drain
  ├─ 7. Call teardown() on OLD skill modules after grace period
  └─ 8. Release _reload_lock
```

### Why in-flight runs are safe

- **Snapshot immutability**: a run captures `registry.snapshot()` when
  it starts. That snapshot's `tools`, `index`, and `guides` never change after
  creation.
- **Atomic swap**: a reload assigns `_current` to a new snapshot object.
  Python's GIL makes single-reference assignment atomic. In-flight runs still
  hold a reference to the old snapshot.
- **No in-place reload**: module loading uses
  `importlib.util.module_from_spec()` to load into a fresh namespace. Never
  uses `importlib.reload()`, which would mutate the existing module and corrupt
  shared state.
- **Deferred teardown**: `teardown()` on old skill modules runs only after the
  grace period, so connections and resources used by in-flight runs are never
  pulled out from under them.
- **Serialized reloads**: `_reload_lock` ensures only one reload runs at a
  time.

### Integration with a run

- `SkillRegistry` is one of the shared `Resources`.
- Each run calls `registry.snapshot()` once at the start and keeps that
  immutable `SkillSnapshot` until it ends.
- The snapshot's `tools` dict is merged with the per-request workspace-bound
  tools to form the full tool registry for that run.
- The snapshot's `index` is injected into the system prompt via
  `compose_system_prompt()`.
- The `read_skill` tool reads from `snapshot.guides[name]` instead of
  from the filesystem, so in-flight runs see a consistent view even if
  a SKILL.md was updated mid-run.

---

## 8. File Impact

| File | Change |
|---|---|
| `agent/resources.py` (new) | `Resources`: create and close shared clients |
| `agent/limiter.py` (new) | Run slots, wait timeout, shutdown |
| `agent/database.py` (new, step 3) | Session store and ownership |
| `agent/rag.py` (new, step 5) | Vector store and embedding client |
| `server.py` | `lifespan`, 503/409 responses, `/health`, skill reload endpoint |
| `agent/service.py` | Takes `Resources`; builds and cleans up each run |
| `agent/tracing.py` | One shared provider; a `SpanTracer` per run |
| `agent/skills.py`, `agent/prompts.py` | Read from the skill snapshot |

`agent/loop.py`, `agent/events.py` and `agent/workspace.py` need no changes for
this stage.
