# Roadmap: What We Have Not Built, and Why

Stages 0–9 are done, along with the parts of Stage 10 that are useful now: shared tracing, a limit on active runs and prompt caching.

The rest is parked on purpose. Each item solves a problem we do not have yet. Start one when you see its signal, not before.

## Next: problems we have today

Found on 2026-12-28 by giving the agent a real task: finding unusual rows in a CSV file. It found all 8 planted problems in three runs out of three, but:

| Problem | Fix |
| --- | --- |
| There is no way to give the agent a file | A `--file` option; web uploads later |
| Follow-up questions fail, because each run starts with an empty folder | Keep a session's files with the session |
| It once stated a wrong total that it had not calculated | A prompt rule to calculate with a tool, and an eval case |

The first two are the final project in the [learning path](LEARNING_PATH.md#final-project).

## Parked: problems we do not have yet

The designs are in [AGENT_POOL.md](AGENT_POOL.md).

| Item | Today | Build it when | Done when |
| --- | --- | --- | --- |
| **Database for sessions** | One JSON file per session, on one server | You need a second server, or sessions must survive losing the disk | Two servers cannot mix up messages in one session |
| **Skill registry** | Skills are read from a folder, and the list is rebuilt on every run | Skills change while the server is busy, or need versions or owners | A run keeps the skills it started with, even if they change |
| **Document search (RAG)** | The agent reads files in its folder | Answers depend on more documents than it can open and read | Answers cite their source, and a failed search is not reported as "nothing found" |
| **Per-customer tools** | One user, no customer data | Two customers' data is reachable from the same server | Code, not the model, decides whose data is used, and a test proves one customer cannot see another's |

**If several are needed,** start with the database, because the others are easier to run on more than one server once it exists. Add customer checks before connecting any customer's data, including to document search.

## Small known limits

- Tokens used to summarize old messages are not counted in the usage total.
- Prompt caching is requested only for `anthropic/` models, not for Claude through Vertex.
- The server has no `/health` endpoint.
- After Ctrl-C, the server exits only when active runs finish.
