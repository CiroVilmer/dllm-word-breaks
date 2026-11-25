import json

import pytest

from dllm_planners.agents.client import ServerClient
from dllm_planners.agents.tools import TOOLS, Budget, ToolBox
from tests.support.agent_fakes import make_server
from tests.support.serving_fakes import FakeBackend

GEN = {"prompt": "hola", "planner": "threshold-prefix", "tau": 0.9, "max_new_tokens": 64}


@pytest.fixture
def box(tmp_path):
    http, worker = make_server(tmp_path)
    toolbox = ToolBox(ServerClient(http), Budget(), log_path=tmp_path / "calls.jsonl")
    yield toolbox
    worker.stop()


def test_generate_returns_text_and_counters(box):
    out = box.call("generate", GEN)
    assert "error" not in out, out
    assert out["model"] == "fake" and out["text"] and out["run_id"]
    assert out["kept_tokens_per_reveal_fwd"] == out["n_kept"] / out["n_kept_fwds"]
    assert out["batch_gpu_s"] >= 0


def test_generate_reuses_a_conversation(box):
    first = box.call("generate", GEN)
    second = box.call("generate", {**GEN, "conversation_id": first["conversation_id"]})
    assert second["conversation_id"] == first["conversation_id"]
    assert second["request_id"] != first["request_id"]


def test_budget_refuses_generate_before_posting(tmp_path):
    http, worker = make_server(tmp_path)
    toolbox = ToolBox(ServerClient(http), Budget(max_generations=1))
    assert "error" not in toolbox.call("generate", GEN)
    refused = toolbox.call("generate", GEN)
    worker.stop()
    assert "budget" in refused["error"]
    assert toolbox.budget.used_generations == 1


def test_read_only_tools_work_after_the_budget_is_spent(tmp_path):
    http, worker = make_server(tmp_path)
    toolbox = ToolBox(ServerClient(http), Budget(max_generations=1))
    rid = toolbox.call("generate", GEN)["request_id"]
    toolbox.call("generate", GEN)
    summary = toolbox.call("get_trace_summary", {"request_id": rid})
    worker.stop()
    assert "error" not in summary and "error" not in toolbox.call("budget_status", {})


def test_budget_is_rebuilt_from_the_log(tmp_path):
    http, worker = make_server(tmp_path)
    log = tmp_path / "calls.jsonl"
    first = ToolBox(ServerClient(http), Budget(max_generations=2), log_path=log)
    first.call("generate", GEN)
    first.call("generate", GEN)
    restarted = ToolBox(
        ServerClient(http), Budget.from_log(log, max_generations=2, max_gpu_s=600), log_path=log
    )
    refused = restarted.call("generate", GEN)
    worker.stop()
    assert restarted.budget.used_generations == 2
    assert "budget" in refused["error"]


def test_generate_reports_a_backend_error(tmp_path):
    http, worker = make_server(tmp_path, FakeBackend(fail_on=frozenset({0})))
    out = ToolBox(ServerClient(http), Budget()).call("generate", GEN)
    worker.stop()
    assert "fake failure" in out["error"]


def test_trace_summary_counts_reveals(box):
    rid = box.call("generate", GEN)["request_id"]
    out = box.call("get_trace_summary", {"request_id": rid})
    bundle = box.client.bundle(rid)
    reveals = sum(len(row["chosen"]) for row in bundle["steps"])
    assert sum(int(size) * n for size, n in out["reveals_per_step"].items()) == reveals
    assert out["model"] == "fake"


def test_score_broken_words_returns_the_sample_row(box):
    rid = box.call("generate", GEN)["request_id"]
    out = box.call("score_broken_words", {"request_id": rid})
    assert out["scorer"] == "broken_words@1" and out["sample_id"] == rid
    assert {"n_kept", "n_kept_fwds", "oov", "multi_scored", "model"} <= set(out)


def test_unknown_request_is_an_error_dict(box):
    assert "error" in box.call("get_trace_summary", {"request_id": "nope123"})
    assert "error" in box.call("score_broken_words", {"request_id": "nope123"})


def test_compare_pools_sum_over_sum(box):
    a = [box.call("generate", {**GEN, "seed": s})["request_id"] for s in (1, 2)]
    b = [box.call("generate", {**GEN, "seed": s})["request_id"] for s in (3, 4)]
    out = box.call("compare", {"a": a, "b": b})
    rows = [box.call("score_broken_words", {"request_id": r}) for r in a]
    expected = sum(r["n_kept"] for r in rows) / sum(r["n_kept_fwds"] for r in rows)
    assert out["a"]["kept_tokens_per_reveal_fwd"] == expected
    assert out["a"]["n"] == 2 and "n = 2" in out["note"]


def test_compare_refuses_mixed_models(box, monkeypatch):
    a = [box.call("generate", GEN)["request_id"]]
    b = [box.call("generate", GEN)["request_id"]]
    real = box.client.bundle

    def other_model(rid):
        bundle = real(rid)
        if rid == b[0]:
            bundle["manifest"]["model"]["key"] = "another-model"
        return bundle

    monkeypatch.setattr(box.client, "bundle", other_model)
    assert "model" in box.call("compare", {"a": a, "b": b})["error"]


def test_call_rejects_unknown_fields_and_wrong_types(box):
    bad_planner = box.call("generate", {"prompt": "x", "planner": "pard"})
    extra_key = box.call("generate", {**GEN, "temperature": 0.7})
    assert "invalid arguments for generate" in bad_planner["error"]
    assert "invalid arguments for generate" in extra_key["error"]
    assert box.budget.used_generations == 0


def test_unknown_tool_is_an_error_dict(box):
    assert "unknown tool" in box.call("rm_rf", {})["error"]


def test_unreachable_server_is_an_error_dict():
    toolbox = ToolBox(ServerClient.connect("http://127.0.0.1:9", timeout_s=2), Budget())
    assert "127.0.0.1:9" in toolbox.call("list_planners", {})["error"]


def test_every_call_is_logged(box):
    box.call("list_planners", {})
    box.call("generate", {"prompt": "x", "planner": "pard"})
    lines = [json.loads(x) for x in box.log_path.read_text().splitlines()]
    assert [x["tool"] for x in lines] == ["list_planners", "generate"]
    assert "output" in lines[0] and "error" in lines[1]
    assert all("input" in x and "duration_s" in x for x in lines)


def test_tool_specs_have_schemas():
    for spec in TOOLS:
        assert callable(getattr(ToolBox, spec.name))
        assert spec.json_schema()["type"] == "object"
        assert spec.description
