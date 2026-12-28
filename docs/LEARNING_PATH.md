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

## The course at a glance

Each stage fixes a problem left by the one before it.

| Stage | The problem | What you add |
| --- | --- | --- |
| 0. Call the model | You don't know what a model can do alone | One request and reply |
| 1. The loop | A model can only write text | A loop that runs tools |
| 2. Real tools | It cannot do useful work | Files and commands in a temporary folder |
| 3. Skills | It does not know how your team works | Instructions it reads when needed |
| 4. Prompts and memory | It forgets everything between runs | Saved and summarized conversations |
| 5. See what it did | You cannot tell why it went wrong | Events, logs and token counts |
| 6. A web server | Only you can use it | A web page with live progress |
| 7. Survive failure | One error ends the whole run | Recovery and clear errors |
| 8. Prove the answers | It can be confidently wrong | Quality tests with evidence |
| 9. Lock it down | Its commands can reach everything you can | A sealed container |
| 10. Several users at once | Too many runs slow everything down | A limit, shared connections and caching |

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

1. **Read** the problem, what, why and how, then the matching stage in the [Agent Guide](AGENT_GUIDE.md#4-staged-build-path).
2. **Build** it without looking at our code.
3. **Break** it with the experiment given. This is where most of the learning happens.
4. **Answer** the check questions out loud, ideally to a teammate.
5. **Compare** with our version, using the files listed under "In our code". Yours can be different; be ready to explain why.

The file links open today's code, which has grown since the early stages. The names listed exist in both versions, so start with the older, simpler one.

It works in the other direction too: the top of each source file names the stage that introduces it.

Each stage's heading links to its commit, with links below it to browse the code and see the changes on GitHub. To run that version yourself, use the commit ID inside a clone of this repo:

```bash
git worktree add ../reference-stage-1 6539b98
```

---

## Part 1: A working agent (Stages 0–2)

### Stage 0: Call the model · [`2301bdb`](https://github.com/ramraj-patel/agent-basics/commit/2301bdb)

[Browse the code at this stage](https://github.com/ramraj-patel/agent-basics/tree/2301bdb)

**The problem:** You want to use a model from your own code, and you need to know what it can and cannot do alone.

- **What:** One request to a model, and one reply.
- **Why:** Everything later is built from this single call. Knowing its limits explains why each later stage exists.
- **How:** You send a list of messages, each with a role: `system` for your rules, `user` for the person, `assistant` for the model. The model returns the next message.

**Build:** a script that sends one message to a model and prints the reply.

**Hint:** The model keeps nothing between calls. All it knows is the `messages` list you send.

**Break it:** tell it your name. Run it again and ask what your name is.

**Check:**
- Why did it forget?
- What would you have to send for it to remember?

**In our code:**
- [`main.py`](../main.py): `main`

### Stage 1: The loop · [`6539b98`](https://github.com/ramraj-patel/agent-basics/commit/6539b98)

[Browse the code at this stage](https://github.com/ramraj-patel/agent-basics/tree/6539b98) · [See everything this stage changed](https://github.com/ramraj-patel/agent-basics/compare/2301bdb...6539b98)

**The problem:** A model can only write text. It cannot check the time, read a file or run anything, so it guesses or says it can't.

- **What:** A loop that lets the model ask for a tool and use the result.
- **Why:** This is what turns a chatbot into an agent: it can act, look at what happened and decide what to do next.
- **How:** You send descriptions of your tools with the messages. The model replies with either an answer or a tool request. You run the tool, add the result to the messages and call the model again, until it answers or runs out of turns.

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

### Stage 2: Real tools · [`20fc52d`](https://github.com/ramraj-patel/agent-basics/commit/20fc52d)

[Browse the code at this stage](https://github.com/ramraj-patel/agent-basics/tree/20fc52d) · [See everything this stage changed](https://github.com/ramraj-patel/agent-basics/compare/6539b98...20fc52d)

**The problem:** Telling the time is not useful work. Real tasks need files and commands, and those can damage your computer.

- **What:** Tools to run commands and to read, write and edit files, inside a temporary folder.
- **Why:** The agent can now do real tasks. The folder gives it somewhere to work, and the limits stop simple accidents.
- **How:** Each run gets a new, empty folder. File tools check every path before touching it, commands have a time limit, and the folder is deleted at the end.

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

### Stage 3: Skills · [`6cc3d62`](https://github.com/ramraj-patel/agent-basics/commit/6cc3d62)

[Browse the code at this stage](https://github.com/ramraj-patel/agent-basics/tree/6cc3d62) · [See everything this stage changed](https://github.com/ramraj-patel/agent-basics/compare/20fc52d...6cc3d62)

**The problem:** The agent does not know how your team does things. Putting every instruction in every request is slow and expensive, and important rules get lost.

- **What:** Instruction pages the agent opens only when a task needs them.
- **Why:** You can teach it many procedures while each request stays small, and anyone can add one without touching the code.
- **How:** The system prompt holds one line per skill. When a request matches, the agent calls a tool to read the full page, then follows it.

**Build:** a `skills/<name>/SKILL.md` folder, a short list of skills in the system prompt, and a tool that reads one. Write a skill for something your team does by hand.

**Hint:** The one-line summary decides whether a skill gets used, so say when to use it, not only what it does.

**Break it:** remove the list from the prompt and repeat your request. Does the agent still find the skill?

**Check:** the agent chose the wrong skill. What would you change first?

**In our code:**
- [`agent/skills.py`](../agent/skills.py): `get_skill_index`, `read_skill`, `system_prompt_with_skills`
- [`skills/word-count/SKILL.md`](../skills/word-count/SKILL.md)
- [`tests/test_skills.py`](../tests/test_skills.py): `test_agent_reads_selected_skill_before_answering`

### Stage 4: Prompts and memory · [`89ea75f`](https://github.com/ramraj-patel/agent-basics/commit/89ea75f)

[Browse the code at this stage](https://github.com/ramraj-patel/agent-basics/tree/89ea75f) · [See everything this stage changed](https://github.com/ramraj-patel/agent-basics/compare/6cc3d62...89ea75f)

**The problem:** Every run starts from nothing, so you cannot ask a follow-up question. If you simply keep everything, the conversation grows until it is slow, costly and too long for the model.

- **What:** Saved conversations, summaries of the older parts, and a system prompt built from separate pieces.
- **Why:** People can carry on where they left off, without paying to resend the whole history each time.
- **How:** Before a run, load the session and add its summary and recent messages. After it, save the new messages and summarize the oldest ones if there are too many.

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

### Stage 5: See what it did · [`84e33f8`](https://github.com/ramraj-patel/agent-basics/commit/84e33f8)

[Browse the code at this stage](https://github.com/ramraj-patel/agent-basics/tree/84e33f8) · [See everything this stage changed](https://github.com/ramraj-patel/agent-basics/compare/89ea75f...84e33f8)

**The problem:** When an answer is wrong, slow or expensive, you cannot tell why. All you see is the final text.

- **What:** A record of every turn, tool call and token count.
- **Why:** You cannot fix or improve what you cannot see. Token counts also show what each run costs.
- **How:** The loop announces what is happening as small events. Separate listeners turn them into log lines, token totals and optional traces.

**Build:** events for the start and end of each run, turn and tool call. Use them to log progress and count tokens. Optionally, [view runs in Phoenix](../README.md#tracing-stage-5).

**Hint:** Give the loop a single callback, and let logging, token counting and tracing all listen to it.

**Break it:** make one event handler raise an error. The run should still finish.

**Check:** why should the loop send out events rather than do the logging itself?

**In our code:**
- [`agent/events.py`](../agent/events.py): `RunStart`, `ToolEnd`, `fan_out`
- [`agent/observers.py`](../agent/observers.py): `LoggingSubscriber`, `UsageTracker`
- [`agent/tracing.py`](../agent/tracing.py): `SpanTracer`
- [`tests/test_events.py`](../tests/test_events.py): `test_emits_events_in_order_with_summed_usage`

### Stage 6: A web server · [`b8633ff`](https://github.com/ramraj-patel/agent-basics/commit/b8633ff)

[Browse the code at this stage](https://github.com/ramraj-patel/agent-basics/tree/b8633ff) · [See everything this stage changed](https://github.com/ramraj-patel/agent-basics/compare/84e33f8...b8633ff)

**The problem:** Only someone with your code and a terminal can use the agent, and they see nothing until it finishes.

- **What:** A web server and a page that shows progress live.
- **Why:** Other people and programs can use it, and a long wait feels shorter when you can see it working.
- **How:** The server calls the same function as the command line. The events from Stage 5 are sent to the browser as they happen, over one open connection.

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

### Stage 7: Survive failure · [`472c8f3`](https://github.com/ramraj-patel/agent-basics/commit/472c8f3)

[Browse the code at this stage](https://github.com/ramraj-patel/agent-basics/tree/472c8f3) · [See everything this stage changed](https://github.com/ramraj-patel/agent-basics/compare/b8633ff...472c8f3)

**The problem:** One bad tool request, a huge output or a brief provider outage can end the whole run and waste the work done so far.

- **What:** Clear handling for each kind of failure.
- **Why:** Failures are normal in real use. A good agent recovers when it can, and explains itself when it can't.
- **How:** Tool failures go back to the model as results it can react to. Long output is cut with a note, temporary provider errors get one retry, and every run reports how it ended.

**Build:** return tool errors to the model instead of crashing. Cut very long output and say so. Warn the model before its last turn. Retry temporary provider errors once.

**Hint:** Catch errors in the one place where tools are called, not inside each tool.

**Break it:** with a fake model, request a tool that does not exist, then send invalid JSON as arguments. The run should continue both times.

**Check:** which errors can the model fix, and which should end the run?

**In our code:**
- [`agent/loop.py`](../agent/loop.py): `_execute`, `LAST_TURN_WARNING`
- [`agent/tools.py`](../agent/tools.py): `cap_output`
- [`agent/providers.py`](../agent/providers.py): `classify`, `call_model`
- [`tests/test_reliability.py`](../tests/test_reliability.py): `test_bad_tool_call_becomes_error_result_and_run_continues`

### Stage 8: Prove the answers · [`41c45d4`](https://github.com/ramraj-patel/agent-basics/commit/41c45d4)

[Browse the code at this stage](https://github.com/ramraj-patel/agent-basics/tree/41c45d4) · [See everything this stage changed](https://github.com/ramraj-patel/agent-basics/compare/472c8f3...41c45d4)

**The problem:** An agent can sound certain and be wrong. Reading a few answers yourself does not tell you whether a change made it better or worse.

- **What:** Tests for answer quality, and saved tool results that later answers can be checked against.
- **Why:** You can change a prompt or a model and know what happened, instead of hoping. Invented facts are caught.
- **How:** Run a fixed list of tasks. A second model call scores each answer against the tool results. Results are also saved with the session, so the agent can look back at them.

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

### Stage 9: Lock it down · [`9783af9`](https://github.com/ramraj-patel/agent-basics/commit/9783af9)

[Browse the code at this stage](https://github.com/ramraj-patel/agent-basics/tree/9783af9) · [See everything this stage changed](https://github.com/ramraj-patel/agent-basics/compare/41c45d4...9783af9)

**The problem:** The agent can run any command as you. A mistake, or a hidden instruction in a file it reads, could reach your files, your keys and the internet.

- **What:** A sealed container for every command.
- **Why:** Safety no longer depends on the model behaving well. Even a harmful command has little to reach.
- **How:** Each command runs in a new container with only the run's folder attached, no network, no secrets, and limits on time, memory and processes. The container is then removed.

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

### Stage 10: Several users at once · [`e8ac617`](https://github.com/ramraj-patel/agent-basics/commit/e8ac617)

[Browse the code at this stage](https://github.com/ramraj-patel/agent-basics/tree/e8ac617) · [See everything this stage changed](https://github.com/ramraj-patel/agent-basics/compare/9783af9...e8ac617)

**The problem:** If many people use it at once, runs compete for memory and processing power until everything slows down or fails.

- **What:** Shared connections, a limit on active runs, and lower costs through caching.
- **Why:** Turning away one request clearly is better than failing all of them slowly.
- **How:** Create costly connections once and share them, but keep each run's data separate. A run must get a free place before it starts. Later turns reuse the part of the prompt the provider has already read.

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
