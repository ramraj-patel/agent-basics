"""Level 1 eval: run each dataset case through the agent, judge the trajectory.

An LLM-as-judge scores four dimensions (tool selection, tool invocation,
faithfulness, correctness) against the case's ``expected_behavior`` — see
docs/EVALS.md. Requires a live provider (via ``MODEL``); it is NOT part of the
pytest gate. Run with: ``uv run python evals/run_level1.py``.
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from litellm import completion

from agent.loop import run_agent
from agent.prompts import compose_system_prompt
from agent.skills import build_skill_tool
from agent.tools import build_tools
from agent.workspace import Workspace
from config import MODEL

logger = logging.getLogger(__name__)

DATASET_PATH = Path(__file__).resolve().parent / "dataset.jsonl"
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", MODEL)
PASS_THRESHOLD = 0.75
EVALUATORS = ("tool_selection", "tool_invocation", "faithfulness", "correctness")

JUDGE_INSTRUCTIONS = """\
You are grading an AI agent's trajectory. Compare what the agent did against the
expected behavior. Score each dimension from 0.0 (fails) to 1.0 (fully meets):

- tool_selection: did the agent pick the right tool/skill for the task?
- tool_invocation: were the arguments correct (essential params present)?
- faithfulness: is the final answer grounded in tool outputs (no invented values)?
- correctness: does the answer actually address the user's query?

Tolerances: essential params must appear (extras fine); values judged loosely;
raw data values are not matched. Reply with ONLY a JSON object of the shape:
{"tool_selection": {"score": 0.0, "rationale": "..."}, "tool_invocation": {...},
 "faithfulness": {...}, "correctness": {...}}"""


def load_dataset(path: Path = DATASET_PATH) -> list[dict[str, Any]]:
    """Read the JSONL eval dataset into a list of case dicts."""
    cases: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if line.strip():
            cases.append(json.loads(line))
    return cases


def run_case(case: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """Run one case through the agent in a workspace; return (trace, final_answer)."""
    query = case["input"]["query"]
    skill_tool = build_skill_tool()
    with Workspace.create() as workspace:
        tools = build_tools(workspace.root)
        tools[skill_tool.name] = skill_tool
        for name, content in case.get("files", {}).items():
            (workspace.root / name).write_text(content)
        system = compose_system_prompt(workspace_root=workspace.root)
        trace: list[dict[str, Any]] = []
        answer = run_agent(query, tools=tools, system=system, trace=trace)
    return trace, answer


def _parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from judge output, tolerating ```json code fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("```")[1]
        if cleaned.startswith("json"):
            cleaned = cleaned[len("json") :]
    parsed: dict[str, Any] = json.loads(cleaned.strip())
    return parsed


def judge_case(
    case: dict[str, Any], trace: list[dict[str, Any]], answer: str
) -> dict[str, Any]:
    """Ask the judge model to score the trajectory across the four evaluators."""
    payload = {
        "query": case["input"]["query"],
        "expected_skill": case["output"]["expected_skill"],
        "expected_behavior": case["output"]["expected_behavior"],
        "actual_tool_calls": trace,
        "final_answer": answer,
    }
    response = completion(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": JUDGE_INSTRUCTIONS},
            {"role": "user", "content": json.dumps(payload, indent=2)},
        ],
    )
    content = response.choices[0].message.content or "{}"
    return _parse_json_object(content)


def _mean_score(verdict: dict[str, Any]) -> float:
    """Average the four evaluator scores in a judge verdict."""
    scores = [float(verdict[name]["score"]) for name in EVALUATORS]
    return sum(scores) / len(scores)


def main() -> None:
    """Run every dataset case, judge it, and log a pass/fail summary."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    cases = load_dataset()
    passed = 0
    for i, case in enumerate(cases):
        query = case["input"]["query"]
        logger.info("[REQUEST] case=%d query=%r", i, query)
        trace, answer = run_case(case)
        verdict = judge_case(case, trace, answer)
        mean = _mean_score(verdict)
        ok = mean >= PASS_THRESHOLD
        passed += ok
        logger.info(
            "[RESPONSE] case=%d expected_skill=%s mean=%.2f pass=%s",
            i,
            case["output"]["expected_skill"],
            mean,
            ok,
        )
        for name in EVALUATORS:
            logger.info("           %s=%.2f", name, float(verdict[name]["score"]))
    logger.info(
        "[RESULT] %d/%d cases passed (threshold %.2f)",
        passed,
        len(cases),
        PASS_THRESHOLD,
    )


if __name__ == "__main__":
    main()
