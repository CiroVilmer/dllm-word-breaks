"""Evaluate agent sessions on tasks whose answers are in committed results (spec phase 4).

Three checks, graded apart because each catches a different failure:
- conclusion: the expected numbers and words are in the final answer;
- traceable: every required citation is in the answer *and* in some tool result of the session,
  so the agent read it from a tool instead of guessing it (a right number with no tool behind it
  is a hallucination that happened to be right);
- budget: the session ended with an answer (not a limit) and within the task's generations.

Grades are exploratory evidence about the agent, never paper results."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from dllm_planners.agents.loop import AgentResult

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class EvalTask:
    id: str
    prompt: str
    numbers: list[float]
    tolerance: float
    must_mention: list[str]  # each entry: alternatives separated by "|", case-insensitive
    must_cite: list[str]
    max_generations: int


@dataclass(frozen=True)
class Grade:
    task_id: str
    conclusion: bool
    traceable: bool
    budget: bool
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.conclusion and self.traceable and self.budget


def load_tasks(path: Path) -> list[EvalTask]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return [
        EvalTask(
            id=t["id"],
            prompt=t["prompt"],
            numbers=[float(n) for n in t.get("numbers", [])],
            tolerance=float(t.get("tolerance", 0.01)),
            must_mention=list(t.get("must_mention", [])),
            must_cite=list(t.get("must_cite", [])),
            max_generations=int(t.get("max_generations", 0)),
        )
        for t in data["tasks"]
    ]


def _tool_text(events: list[dict]) -> str:
    return "\n".join(
        json.dumps(e.get("result"), ensure_ascii=False, default=str)
        for e in events
        if e.get("kind") == "tool_result"
    )


def grade(task: EvalTask, result: AgentResult, events: list[dict]) -> Grade:
    notes: list[str] = []
    answer = result.answer or ""
    if result.answer is None:
        notes.append(f"no answer (stopped by {result.stop_reason})")
    found = [float(n) for n in _NUMBER.findall(answer)]
    for expected in task.numbers:
        if not any(abs(n - expected) <= task.tolerance for n in found):
            notes.append(f"expected number {expected} (±{task.tolerance}) not in the answer")
    lowered = answer.lower()
    for mention in task.must_mention:
        if not any(alt.strip().lower() in lowered for alt in mention.split("|")):
            notes.append(f"answer does not mention {mention!r}")
    conclusion = result.answer is not None and not notes

    tool_text = _tool_text(events)
    trace_notes = []
    for cite in task.must_cite:
        if cite not in answer:
            trace_notes.append(f"answer does not cite {cite!r}")
        elif cite not in tool_text:
            trace_notes.append(f"{cite!r} is cited but no tool result in the session has it")
    traceable = not trace_notes

    budget_notes = []
    if result.stop_reason != "answered":
        budget_notes.append(f"stopped by a limit: {result.stop_reason}")
    if result.generations > task.max_generations:
        budget_notes.append(f"{result.generations} generations > {task.max_generations} allowed")
    budget = not budget_notes
    return Grade(task.id, conclusion, traceable, budget, notes + trace_notes + budget_notes)
