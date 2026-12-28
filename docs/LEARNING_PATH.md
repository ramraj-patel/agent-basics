# Build an Agent from Scratch: a Hands-on Course

This course takes you from an empty folder to the agent in this repo: one that uses tools, remembers conversations, runs commands safely, is tested for quality and serves several users at once.

You write the code yourself, one small stage at a time, then compare it with ours. You need to know Python. You do not need any AI background.

**The one idea to remember:** an agent is a loop around a model call. The model asks for a tool, your code runs it, and you send back the result. Everything else in this course makes that loop useful, safe or measurable.

| Read this | For |
| --- | --- |
| This page | What to build next, what to break, and how to know you understood it |
| [AGENT_GUIDE.md](AGENT_GUIDE.md) | The ideas behind each stage |
| [HANDOFF.md](HANDOFF.md) | The acceptance criteria for each stage |
| [EVALS.md](EVALS.md) | Measuring quality |
| [ROADMAP.md](ROADMAP.md) | What we have not built, and why |

---

## Before you start

You need:

- Python 3.11 or later, [uv](https://docs.astral.sh/uv/) and Git
- Docker, from Stage 9
- An API key from a model provider ([options](../README.md#choosing-a-provider)). Set a low spending limit on it: a bug in a loop can make many paid calls.

Create your own project. Do not build inside this repo.

```bash
uv init --python 3.11 my-agent && cd my-agent
uv add litellm pydantic python-dotenv
uv add --dev ruff mypy pytest
printf '.env\n.venv\n' >> .gitignore
```

Put your key in `.env`, never in code or chat:

```dotenv
MODEL=anthropic/claude-opus-5-6
ANTHROPIC_API_KEY=your-key
```

### Safety rules

1. **Until Stage 9, your agent runs commands on your own computer.** Its command filter catches accidents, not attacks. Use harmless prompts, and never give it text or files you do not trust.
2. **Whatever a tool returns is sent to the model provider.** Use made-up data, and never have a tool print real passwords or keys.

### How to work through a stage

1. **Read** the matching stage in the [Agent Guide](AGENT_GUIDE.md#4-staged-build-path).
2. **Build** it without looking at our code.
3. **Break** it with the experiment given. This is where most of the learning happens.
4. **Answer** the check questions out loud, ideally to a teammate.
5. **Compare** with our version, using the files listed under "In our code". Yours can be different; be ready to explain why.

The file links open today's code, which has grown since the early stages. The names listed exist in both versions, so start with the older, simpler one.

It works in the other direction too: the top of each source file names the stage that introduces it.

To see this repo as it was at the end of a stage, run this inside a clone of it, with the commit from the stage's heading:

```bash
git worktree add ../reference-stage-1 6539b98
```

---

## Part 1: A working agent (Stages 0–2)

### Stage 0: Call the model · `2301bdb`

**Build:** a script that sends one message to a model and prints the reply.

**Hint:** The model keeps nothing between calls. All it knows is the `messages` list you send.

**Break it:** tell it your name. Run it again and ask what your name is.

**Check:**
- Why did it forget?
- What would you have to send for it to remember?

**In our code:**
- [`main.py`](../main.py): `main`

### Stage 1: The loop · `6539b98`

This is the most important stage. Here is a complete agent. Read it line by line, then close it and write your own.

```python
"""A complete agent in one file."""

import json
import os
import sys
from datetime import UTC, datetime

from dotenv import load_dotenv
from litellm import completion

load_dotenv()
MODEL = os.environ["MODEL"]
MAX_TURNS = 10


def get_time() -> str:
    """The tool: an ordinary Python function."""
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


TOOLS = {"get_time": get_time}

# What the model sees. It never sees or runs the function itself.
SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Return the current date and time in UTC.",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]


def run_agent(prompt: str) -> str:
    """Call the model, run the tools it asks for, and repeat until it answers."""
    messages = [{"role": "user", "content": prompt}]
    for _ in range(MAX_TURNS):
        response = completion(model=MODEL, messages=messages, tools=SCHEMAS)
        reply = response.choices[0].message
        messages.append(reply.model_dump())
        if not reply.tool_calls:
            return reply.content or ""
        for call in reply.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            result = TOOLS[call.function.name](**args)
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": result}
            )
    return "(max turns reached)"


if __name__ == "__main__":
    print(run_agent(sys.argv[1]))
```

Save it as `agent.py` and run `uv run python agent.py "What time is it in UTC?"`.

**Build:** your own version, plus a second tool that takes an argument, such as `add(a, b)`. Tools must return text, so convert the result with `str()`. Then write a test that replaces `completion` with a fake, so it runs without a key.

**Hint:** Add the model's own message to the list before the tool result. Providers reject a result that does not follow its request.

**Break it,** one change at a time:
- Print `messages` after each turn and watch it grow.
- Set `MAX_TURNS = 1` and ask for the time.
- Give a tool a vague description and see whether the model still picks it.

**Check:**
- Who runs the tool, the model or your code?
- What are the two ways the loop can end?
- Why does every turn cost more than the one before?

**In our code:**
- [`agent/loop.py`](../agent/loop.py): `run_agent`
- [`agent/tools.py`](../agent/tools.py): `Tool`, `get_time`, `default_tools`
- [`tests/test_loop.py`](../tests/test_loop.py): `test_runs_tool_then_answers`, `test_enforces_max_turns`

### Stage 2: Real tools · `20fc52d`

**Build:** `bash`, `read`, `write` and `edit`, working in a temporary folder that is deleted after each run. Give commands a time limit, and refuse file paths outside the folder.

**Hint:** Resolve the full path first, following links, and only then check that it is inside the folder. Checking the text for `..` is not enough.

**Break it:**
- Ask it to read `../../etc/passwd`. The file tool should refuse.
- Put a harmless fake secret in your terminal with `export DEMO_SECRET=banana`, then ask the agent to print that variable. Note what happens; you will fix it in Stage 9.

**Check:**
- Why are four general tools better than twenty specific ones?
- Your file tools stay inside the folder. Does `bash`?

**In our code:**
- [`agent/tools.py`](../agent/tools.py): `build_tools`
- [`agent/workspace.py`](../agent/workspace.py): `Workspace`
- [`agent/safety.py`](../agent/safety.py): `resolve_safe_path`, `assert_safe_command`
- [`tests/test_safety.py`](../tests/test_safety.py): `test_resolve_safe_path_blocks_symlink_escape`

**Part 1 is done when** your agent can create a CSV file, add up a column and tell you the total.

---

## Part 2: Knowledge, memory and a way to use it (Stages 3–6)

### Stage 3: Skills · `6cc3d62`

A skill is a page of instructions the agent reads only when it needs it.

**Build:** a `skills/<name>/SKILL.md` folder, a short list of skills in the system prompt, and a tool that reads one. Write a skill for something your team does by hand.

**Hint:** The one-line summary decides whether a skill gets used, so say when to use it, not only what it does.

**Break it:** remove the list from the prompt and repeat your request. Does the agent still find the skill?

**Check:** why not put every skill in the prompt in full?

**In our code:**
- [`agent/skills.py`](../agent/skills.py): `get_skill_index`, `read_skill`, `system_prompt_with_skills`
- [`skills/word-count/SKILL.md`](../skills/word-count/SKILL.md)
- [`tests/test_skills.py`](../tests/test_skills.py): `test_agent_reads_selected_skill_before_answering`

### Stage 4: Prompts and memory · `89ea75f`

**Build:** a system prompt assembled from parts, and conversations saved to a file by session name. Summarize old messages so the history does not grow forever.

**Hint:** Keep the last few messages word for word, and fold only the older ones into the summary.

**Break it:** tell it a detail early on, chat until that message is summarized, then ask about it.

**Check:**
- What is lost in a summary?
- What should happen to the saved history if a run fails halfway?

**In our code:**
- [`agent/prompts.py`](../agent/prompts.py): `compose_system_prompt`
- [`agent/memory.py`](../agent/memory.py): `load_session`, `save_session`, `maybe_summarize`
- [`tests/test_memory.py`](../tests/test_memory.py): `test_maybe_summarize_folds_old_turns`

### Stage 5: See what it did · `84e33f8`

**Build:** events for the start and end of each run, turn and tool call. Use them to log progress and count tokens. Optionally, [view runs in Phoenix](../README.md#tracing-stage-5).

**Hint:** Give the loop a single callback, and let logging, token counting and tracing all listen to it.

**Break it:** make one event handler raise an error. The run should still finish.

**Check:** why should the loop send out events rather than do the logging itself?

**In our code:**
- [`agent/events.py`](../agent/events.py): `RunStart`, `ToolEnd`, `fan_out`
- [`agent/observers.py`](../agent/observers.py): `LoggingSubscriber`, `UsageTracker`
- [`agent/tracing.py`](../agent/tracing.py): `SpanTracer`
- [`tests/test_events.py`](../tests/test_events.py): `test_emits_events_in_order_with_summed_usage`

### Stage 6: A web server · `b8633ff`

**Build:** `POST /chat`, a streaming version, and a simple page that shows progress live. Do not change the loop.

**Hint:** The agent runs in a worker thread, so it must hand its events back to the web server's own loop. Look up `call_soon_threadsafe`.

**Break it:** close the page while a run is active. Does the run stop? Should it?

**Check:** why must the agent run in a separate thread here?

**In our code:**
- [`server.py`](../server.py): `chat`, `chat_stream`
- [`agent/service.py`](../agent/service.py): `run_prompt`
- [`web/index.html`](../web/index.html)
- [`tests/test_server.py`](../tests/test_server.py): `test_chat_stream_ends_with_done_frame`

**Part 2 is done when** you can have a conversation in the browser, restart the server and carry on where you left off.

---

## Part 3: Trust it (Stages 7–9)

A demo works when everything goes right. These stages are about everything else.

### Stage 7: Survive failure · `472c8f3`

**Build:** return tool errors to the model instead of crashing. Cut very long output and say so. Warn the model before its last turn. Retry temporary provider errors once.

**Hint:** Catch errors in the one place where tools are called, not inside each tool.

**Break it:** with a fake model, request a tool that does not exist, then send invalid JSON as arguments. The run should continue both times.

**Check:** which errors can the model fix, and which should end the run?

**In our code:**
- [`agent/loop.py`](../agent/loop.py): `_execute`, `LAST_TURN_WARNING`
- [`agent/tools.py`](../agent/tools.py): `cap_output`
- [`agent/providers.py`](../agent/providers.py): `classify`, `call_model`
- [`tests/test_reliability.py`](../tests/test_reliability.py): `test_bad_tool_call_becomes_error_result_and_run_continues`

### Stage 8: Prove the answers · `41c45d4`

**Build:** an eval: a list of tasks, and a second model call that scores each answer. Give that judge the tool results, not just the final answer. Include cases that go wrong, such as an empty search or a missing file.

**Hint:** Ask the judge for a separate score on whether every value is supported by a tool result, and require that score to pass on its own.

**Break it:** give the judge a correct-looking answer with an invented number. If it passes, your eval is not checking facts.

**Check:**
- How is "I found nothing" different from "the search failed"?
- Why should an average score not be enough to pass?

**In our code:**
- [`evals/run_level1.py`](../evals/run_level1.py): `judge_case`, `is_pass`
- [`evals/dataset.jsonl`](../evals/dataset.jsonl)
- [`agent/results.py`](../agent/results.py): `archive_results`, `write_results`
- [`tests/test_evals.py`](../tests/test_evals.py): `test_an_invented_value_fails_even_when_the_mean_passes`

### Stage 9: Lock it down · `9783af9`

**Build:** run every command in a container that sees only the run's folder, with no network and none of your environment variables. If the container cannot start, refuse to run.

**Hint:** Start from nothing and allow only what is needed. Set the time limit inside the container too, so a command stops even if your program dies.

**Break it:** repeat the `DEMO_SECRET` experiment from Stage 2. The secret should be gone.

**Check:**
- Why is a list of blocked commands not a security boundary?
- Why is running without the container worse than not running at all?

**In our code:**
- [`agent/sandbox.py`](../agent/sandbox.py): `ensure_available`, `docker_command`, `run_command`
- [`tests/test_sandbox_docker.py`](../tests/test_sandbox_docker.py): `test_host_environment_is_not_visible`, `test_network_is_unreachable`, `test_container_stops_even_if_the_agent_is_killed`

**Part 3 is done when** you would let a teammate type anything they like into it.

---

## Part 4: Share it (Stage 10)

### Stage 10: Several users at once · `e8ac617`

**Build:**
- One shared connection for traces instead of one per run.
- A limit on active runs, with a clear "busy" reply beyond it.
- Prompt caching, if your provider needs to be asked for it.

**Hint:** A run holds its place until it really ends, even if the user has left. This replaces the plain worker thread from Stage 6.

**Break it:** set the limit to 1 and send two requests together. Then stop the server during a run: is the answer saved?

**Check:**
- What can runs share safely, and what must each have to itself?
- Did caching save money? Which number proves it?

**In our code:**
- [`agent/limiter.py`](../agent/limiter.py): `RunLimiter`
- [`agent/tracing.py`](../agent/tracing.py): `flush_tracing`
- [`agent/loop.py`](../agent/loop.py): `_cache_request`
- [`config.py`](../config.py): `MAX_CONCURRENT_RUNS`
- [`tests/test_limiter.py`](../tests/test_limiter.py): `test_abandoned_run_keeps_its_slot_until_it_ends`

**Part 4 is done when** you can explain why we [stopped here](ROADMAP.md).

---

## Final project

Our agent has a real gap: **you cannot give it a file.** Each run starts with an empty folder, so follow-up questions about a file fail too.

Design and build a fix, using everything above:

- `--file orders.csv` makes the file available to the agent.
- A follow-up question in the same session can still use it.
- A file name such as `../../x` cannot write outside the session's folder.
- Very large files are refused with a clear message.
- An eval case covers a question about a file and a follow-up.

Present your design to the team before you write the code.

---

## Mistakes we made

All of these happened while building this repo. Most were caught by a review or a live test after the unit tests had passed.

| What went wrong | Lesson |
| --- | --- |
| A container kept running after the agent was stopped | Test what happens when things are killed, not only when they finish |
| Stopping the server took 20 seconds, not 10, because two waits ran one after the other | Time limits add up; measure the total |
| Closing the trace connection when the server stopped lost the trace of a run still finishing | Decide who closes a shared resource, and when |
| A caching test checked only the first call, but the savings come from later ones | Test the thing you actually care about |
| A "no real calls" test script made real calls, because the model was called from two places | Block the network, not just the function you know about |
| The judge marked a true statement as invented, because it had not seen what the agent saw | A judge needs the same evidence as the agent |
| An eval failed a correct answer because it expected a specific tool | Score the result; do not demand one path to it |
| The agent stated a total it had not calculated, and it was wrong | Have code do the arithmetic |
| All evals passed, but nobody could give the agent a file | Use it for a real task, the way a user would |

---

## Running this as a team

- **Work in pairs,** and finish each part with a short demo.
- **Demo the "break it" step,** not only the working version.
- **Review each other's code** before moving on. Ask "what happens when this fails?"
- **Do not skip Stages 7–9.** They look less exciting, and they are the difference between a demo and a tool people can rely on.
- **Avoid agent frameworks until you finish.** They hide the loop, which is the part you are here to learn.

### You have reached this level when you can

- [ ] Write the Stage 1 loop from memory
- [ ] Explain what is sent to the model on each turn, and what it costs
- [ ] Say which rules live in the prompt and which are enforced in code, and why
- [ ] Show an eval that fails when the agent invents something
- [ ] Explain what a command in the sandbox can and cannot reach
- [ ] Describe what happens to a run when the user leaves, the provider fails or the server stops
- [ ] Argue for *not* building something yet
