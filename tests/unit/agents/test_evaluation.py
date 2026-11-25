"""Grading agent sessions on tasks with known answers: conclusion, traceability, budget."""

from pathlib import Path

from dllm_planners.agents.evaluation import EvalTask, grade, load_tasks
from dllm_planners.agents.loop import AgentResult

TASKS = Path(__file__).resolve().parents[3] / "configs" / "agent_eval" / "tasks.yaml"
TASK = EvalTask(
    id="t",
    prompt="q",
    numbers=[1.76, 2.25],
    tolerance=0.01,
    must_mention=["Spanish|español"],
    must_cite=["ptau0.9-b16"],
    max_generations=0,
)
READ = [{"kind": "tool_result", "tool": "read_results", "result": {"setting": "ptau0.9-b16"}}]


def _result(answer, stop="answered", generations=0):
    return AgentResult(answer, stop, 2, 40, generations, None)


def test_grade_passes_a_correct_cited_answer():
    answer = "Yes: in español 1.762 vs 2.25 in English (ptau0.9-b16), measured."
    g = grade(TASK, _result(answer), READ)
    assert (g.conclusion, g.traceable, g.budget, g.passed) == (True, True, True, True)


def test_grade_fails_wrong_number():
    g = grade(TASK, _result("Spanish 1.80 vs 2.25 (ptau0.9-b16)"), READ)
    assert not g.conclusion and not g.passed
    assert any("1.76" in note for note in g.notes)


def test_grade_fails_missing_mention():
    g = grade(TASK, _result("1.76 vs 2.25 (ptau0.9-b16)"), READ)
    assert not g.conclusion


def test_grade_fails_citation_not_from_a_tool():
    g = grade(TASK, _result("Spanish 1.76 vs 2.25 (ptau0.9-b16)"), [])
    assert g.conclusion and not g.traceable and not g.passed


def test_grade_fails_over_budget_or_no_answer():
    answer = "Spanish 1.76 vs 2.25 (ptau0.9-b16)"
    assert not grade(TASK, _result(answer, generations=1), READ).budget
    stopped = grade(TASK, _result(None, stop="max_turns"), READ)
    assert not stopped.budget and not stopped.conclusion


def test_task_without_checks_needs_only_an_answer_in_budget():
    free = EvalTask("n", "q", [], 0.01, [], [], 2)
    assert grade(free, _result("compared", generations=2), []).passed
    assert not grade(free, _result("compared", generations=3), []).passed


def test_load_tasks_reads_the_three():
    tasks = load_tasks(TASKS)
    assert [t.id for t in tasks] == ["cp4-pard-language-gap", "cp3-k8-grouping-es", "new-run-tau"]
    assert tasks[0].numbers == [1.76, 2.25] and tasks[2].max_generations == 2
