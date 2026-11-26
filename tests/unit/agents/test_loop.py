"""The explicit agent loop over the phase 3 tools, on CPU: a scripted chat model against the
phase 1 app over the fake backend."""

import json

import pytest

from dllm_planners.agents.client import ServerClient
from dllm_planners.agents.guards import Limits, always, cli_approval
from dllm_planners.agents.loop import AgentLoop
from dllm_planners.agents.tools import Budget, ToolBox
from dllm_planners.agents.transcript import Transcript
from tests.support.agent_fakes import make_server
from tests.support.scripted_chat import ScriptedChatModel, call

GEN = {"prompt": "hola", "planner": "threshold-prefix", "tau": 0.9, "max_new_tokens": 64}


@pytest.fixture
def box(tmp_path):
    http, worker = make_server(tmp_path)
    toolbox = ToolBox(ServerClient(http), Budget(), log_path=tmp_path / "calls.jsonl")
    yield toolbox
    worker.stop()


def _tool_messages(messages):
    return [m for m in messages if m["role"] == "tool"]


def test_answers_after_one_tool_call(box):
    model = ScriptedChatModel(["Plan: list the planners.\n" + call("list_planners"), "Done."])
    result = AgentLoop(model, box).run("Which planners?")
    assert result.stop_reason == "answered" and result.answer == "Done."
    assert result.turns == 2 and result.plan == "Plan: list the planners."
    second = model.seen[1]
    assert second[0]["role"] == "system" and second[1] == {
        "role": "user",
        "content": "Which planners?",
    }
    assert "planners" in json.loads(_tool_messages(second)[-1]["content"])
    assert second[2]["tool_calls"][0]["function"]["name"] == "list_planners"


def test_tools_offered_are_the_allowed_ones(box):
    model = ScriptedChatModel(["ok"])
    AgentLoop(model, box, limits=Limits(allowed_tools=frozenset({"list_planners"}))).run("q")
    assert [t["function"]["name"] for t in model.tools_seen[0]] == ["list_planners"]


def test_malformed_call_goes_back_as_error(box):
    model = ScriptedChatModel(['<tool_call>{"name": </tool_call>', "Answer."])
    result = AgentLoop(model, box).run("q")
    assert result.stop_reason == "answered"
    last = model.seen[1][-1]
    assert last["role"] == "tool" and "malformed tool call" in json.loads(last["content"])["error"]


def test_unknown_and_disallowed_tools_are_errors(box, tmp_path):
    model = ScriptedChatModel(
        [call("read_results", {"experiment": "x"}) + call("no_such_tool"), "Answer."]
    )
    limits = Limits(allowed_tools=frozenset({"list_planners"}))
    AgentLoop(model, box, limits=limits).run("q")
    errors = [json.loads(m["content"])["error"] for m in _tool_messages(model.seen[1])]
    assert errors[0].startswith("tool read_results is not allowed")
    assert errors[1].startswith("tool no_such_tool is not allowed")
    log = tmp_path / "calls.jsonl"
    assert not log.exists() or "read_results" not in log.read_text()


def test_max_turns(box):
    model = ScriptedChatModel([call("budget_status")])
    result = AgentLoop(model, box, limits=Limits(max_turns=4)).run("q")
    assert (result.stop_reason, result.turns, result.answer) == ("max_turns", 4, None)


def test_max_agent_tokens(box):
    model = ScriptedChatModel([call("budget_status")], completion_tokens=50)
    result = AgentLoop(model, box, limits=Limits(max_agent_tokens=120)).run("q")
    assert result.stop_reason == "max_agent_tokens"
    assert result.turns == 3 and result.agent_tokens == 150


def test_max_prompt_tokens_checked_before_sending(box):
    model = ScriptedChatModel([call("budget_status")], prompt_tokens=30000)
    result = AgentLoop(model, box).run("q")
    assert result.stop_reason == "max_prompt_tokens" and len(model.seen) == 1


def test_free_quota_then_gate(box):
    asked = []

    def gate(name, arguments, number):
        asked.append((name, number))
        return False

    model = ScriptedChatModel([call("generate", GEN) + call("generate", GEN), "Answer."])
    result = AgentLoop(model, box, limits=Limits(free_generations=1), approve=gate).run("q")
    outs = [json.loads(m["content"]) for m in _tool_messages(model.seen[1])]
    assert "error" not in outs[0], outs[0]
    assert outs[1]["error"].startswith("denied by the human operator")
    assert box.budget.used_generations == 1 and result.generations == 1
    assert asked == [("generate", 2)]


def test_approved_generate_runs(box):
    model = ScriptedChatModel([call("generate", GEN), "Answer."])
    result = AgentLoop(model, box, limits=Limits(free_generations=0), approve=always(True)).run("q")
    assert result.generations == 1 and box.budget.used_generations == 1


def test_eof_gate_denies(box):
    def closed(_prompt):
        raise EOFError

    gate = cli_approval(input_fn=closed, print_fn=lambda *a: None)
    model = ScriptedChatModel([call("generate", GEN), "Answer."])
    AgentLoop(model, box, limits=Limits(free_generations=0), approve=gate).run("q")
    out = json.loads(_tool_messages(model.seen[1])[0]["content"])
    assert out["error"].startswith("denied by the human operator")
    assert box.budget.used_generations == 0


def test_tool_result_truncated(box):
    model = ScriptedChatModel([call("list_planners"), "Answer."])
    AgentLoop(model, box, limits=Limits(max_tool_result_chars=50)).run("q")
    content = _tool_messages(model.seen[1])[0]["content"]
    head, sep, note = content.partition("... [truncated: ")
    assert sep and len(head) == 50 and note.endswith(" chars]")


def test_two_calls_run_in_order(box):
    model = ScriptedChatModel([call("budget_status") + call("list_planners"), "Answer."])
    AgentLoop(model, box).run("q")
    outs = [json.loads(m["content"]) for m in _tool_messages(model.seen[1])]
    assert "generations" in outs[0] and "planners" in outs[1]


def test_transcript_records_the_session(box, tmp_path):
    transcript = Transcript(tmp_path / "s" / "transcript.jsonl")
    model = ScriptedChatModel(["Plan.\n" + call("list_planners"), "Answer."])
    AgentLoop(model, box, transcript=transcript).run("q")
    events = transcript.events()
    kinds = [e["kind"] for e in events]
    assert kinds == [
        "start",
        "model_input",
        "model_output",
        "plan",
        "tool_call",
        "tool_result",
        "model_input",
        "model_output",
        "end",
    ]
    out = events[2]
    assert out["raw"].startswith("Plan.") and out["prompt_tokens"] == 100
    assert out["completion_tokens"] == 20
    end = events[-1]
    assert end["stop_reason"] == "answered" and end["agent_tokens"] == 40
    assert end["generations"] == 0 and end["answer"] == "Answer."


# --- final-review fixes -------------------------------------------------------------------------


class CountingModel(ScriptedChatModel):
    """A scripted model that can measure the next prompt before it is sent."""

    def __init__(self, replies, size):
        super().__init__(replies)
        self.size = size

    def count_tokens(self, messages, tools):
        return self.size


def test_prompt_measured_before_sending(box):
    model = CountingModel(["Answer."], size=30000)
    result = AgentLoop(model, box).run("q")
    assert result.stop_reason == "max_prompt_tokens" and model.seen == []


def test_calls_past_the_per_reply_cap_are_not_run(box):
    model = ScriptedChatModel([call("budget_status") * 3, "Answer."])
    AgentLoop(model, box, limits=Limits(max_calls_per_reply=2)).run("q")
    outs = [json.loads(m["content"]) for m in _tool_messages(model.seen[1])]
    assert "generations" in outs[0] and "generations" in outs[1]
    assert outs[2]["error"].startswith("not run: more than 2 tool calls")


def test_no_tool_runs_on_the_turn_that_hits_a_limit(box, tmp_path):
    transcript = Transcript(tmp_path / "t.jsonl")
    model = ScriptedChatModel([call("generate", GEN)])
    result = AgentLoop(model, box, limits=Limits(max_turns=1), transcript=transcript).run("q")
    assert result.stop_reason == "max_turns" and result.generations == 0
    assert box.budget.used_generations == 0
    not_run = [e for e in transcript.events() if e["kind"] == "tool_result"]
    assert not_run and not_run[0]["result"]["error"].startswith("not run: max_turns")


def test_malformed_errors_follow_the_valid_results_and_quote_the_block(box):
    model = ScriptedChatModel(
        [call("list_planners") + '<tool_call>{"name": oops</tool_call>', "A."]
    )
    AgentLoop(model, box).run("q")
    tool_msgs = _tool_messages(model.seen[1])
    assert "planners" in json.loads(tool_msgs[0]["content"])
    err = json.loads(tool_msgs[1]["content"])["error"]
    assert err.startswith("malformed tool call") and '{"name": oops' in err
