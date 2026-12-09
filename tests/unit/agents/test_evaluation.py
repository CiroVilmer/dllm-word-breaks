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
READ = [
    {
        "kind": "tool_result",
        "tool": "read_results",
        "result": {"setting": "ptau0.9-b16", "es": 1.7621, "en": 2.2495},
    }
]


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
    no_setting = [{"kind": "tool_result", "result": {"es": 1.7621, "en": 2.2495}}]
    g = grade(TASK, _result("Spanish 1.76 vs 2.25 (ptau0.9-b16)"), no_setting)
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
    assert tasks[0].expected_answer == ["yes", "sí", "si"] and tasks[2].expected_answer == []


# --- final-review fixes -------------------------------------------------------------------------

YES = EvalTask("y", "q", [1.76, 2.25], 0.01, [], ["ptau0.9-b16"], 0, ["yes", "sí", "si"])
READ_NUMBERS = [
    {
        "kind": "tool_result",
        "tool": "read_results",
        "result": {"rows": [{"setting": "ptau0.9-b16", "es": 1.7621, "en": 2.2495}]},
    }
]


def test_wrong_conclusion_with_right_numbers_fails():
    answer = "Spanish is not slower: 1.76 vs 2.25 (ptau0.9-b16).\nANSWER: no"
    assert not grade(YES, _result(answer), READ_NUMBERS).conclusion
    right = "Spanish is slower: 1.76 vs 2.25 (ptau0.9-b16).\nANSWER: Yes."
    assert grade(YES, _result(right), READ_NUMBERS).passed


def test_missing_answer_line_fails():
    answer = "Spanish is slower: 1.76 vs 2.25 (ptau0.9-b16)."
    g = grade(YES, _result(answer), READ_NUMBERS)
    assert not g.conclusion and any("ANSWER:" in n for n in g.notes)


def test_numbers_must_come_from_a_tool():
    answer = "1.76 vs 2.25 (ptau0.9-b16)\nANSWER: yes"
    only_setting = [{"kind": "tool_result", "tool": "x", "result": {"setting": "ptau0.9-b16"}}]
    g = grade(YES, _result(answer), only_setting)
    assert g.conclusion and not g.traceable


def test_spanish_decimal_comma():
    answer = "En español es más lento: 1,76 contra 2,25 (ptau0.9-b16).\nANSWER: sí"
    assert grade(YES, _result(answer), READ_NUMBERS).passed


def test_task_2_wrong_setting_fails():
    task = next(t for t in load_tasks(TASKS) if t.id == "cp3-k8-grouping-es")
    events = [
        {
            "kind": "tool_result",
            "result": {"rows": [["k8-grp-b16", 4.8920], ["k8-gopw-b16", 5.7798]]},
        }
    ]
    wrong = "k8-gopw-b16 is lower: 5.78 vs 4.89 for k8-grp-b16.\nANSWER: k8-gopw-b16"
    right = "k8-grp-b16 is lower: 4.89 vs 5.78 for k8-gopw-b16.\nANSWER: k8-grp-b16"
    assert not grade(task, _result(wrong), events).passed
    assert grade(task, _result(right), events).passed


GEN_OK = {"kind": "tool_result", "tool": "generate", "result": {"kept_tokens_per_reveal_fwd": 1.0}}
CMP_FAIL = {"kind": "tool_result", "tool": "compare", "result": {"error": "404"}}
NEW_RUN = EvalTask(
    id="new",
    prompt="q",
    numbers=[],
    tolerance=0.01,
    must_mention=[],
    must_cite=[],
    max_generations=2,
    must_call=["generate", "generate", "compare"],
)


def test_grade_fails_when_a_needed_tool_never_succeeded():
    """The s004 eval session (2026-12-04): two generations, every compare failed, and the old
    grade passed it because the task had no numbers or citations."""
    g = grade(
        NEW_RUN, _result("Both 1.0, no difference.", generations=2), [GEN_OK, GEN_OK, CMP_FAIL]
    )
    assert g.conclusion and not g.traceable and not g.passed
    assert any("compare needed 1" in n for n in g.notes)


def test_grade_fails_an_answer_crediting_a_tool_that_failed():
    task = EvalTask("t", "q", [], 0.01, [], [], 2)
    answer = "No significant difference (measured from the compare tool)."
    g = grade(task, _result(answer, generations=2), [GEN_OK, GEN_OK, CMP_FAIL])
    assert not g.traceable
    assert any("credits the compare tool" in n for n in g.notes)


def test_grade_passes_when_the_needed_tools_succeeded():
    cmp_ok = {"kind": "tool_result", "tool": "compare", "result": {"b_minus_a": {}}}
    answer = "Both 1.0 (from the compare tool)."
    g = grade(NEW_RUN, _result(answer, generations=2), [GEN_OK, GEN_OK, cmp_ok])
    assert g.passed, g.notes


def test_the_new_run_task_needs_the_comparison():
    tasks = {t.id: t for t in load_tasks(TASKS)}
    assert tasks["new-run-tau"].must_call == ["generate", "generate", "compare"]
