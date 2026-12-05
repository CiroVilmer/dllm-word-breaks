import json

import pytest

from dllm_planners.agents.client import ServerClient
from dllm_planners.agents.tools import TOOLS, Budget, ToolBox
from tests.support.agent_fakes import make_server
from tests.support.serving_fakes import FakeBackend

GEN = {"prompt": "hola", "planner": "threshold-prefix", "tau": 0.9, "max_new_tokens": 64}
GEN_SETTINGS = {"planner": "threshold-prefix", "tau": 0.9, "max_new_tokens": 64}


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


def test_pending_request_is_an_error_dict(tmp_path):
    http, worker = make_server(tmp_path, start=False)
    client = ServerClient(http)
    rid = client.post_turn(client.new_conversation(), "hola", {**GEN_SETTINGS})
    out = ToolBox(client, Budget()).call("get_trace_summary", {"request_id": rid})
    worker.stop()
    assert "pending" in out["error"]


def test_unexpected_exception_is_an_error_dict_and_logged(box, monkeypatch):
    def broken(rid):
        raise KeyError("manifest")

    monkeypatch.setattr(box.client, "bundle", broken)
    out = box.call("score_broken_words", {"request_id": "abc123"})
    assert "internal error" in out["error"]
    assert json.loads(box.log_path.read_text().splitlines()[-1])["tool"] == "score_broken_words"


def test_budget_survives_a_truncated_log_line(tmp_path):
    log = tmp_path / "calls.jsonl"
    log.write_text(
        '{"tool": "generate", "charged_gpu_s": 1.5}\n{"tool": "generate", "charged_gp',
        encoding="utf-8",
    )
    budget = Budget.from_log(log, max_generations=5, max_gpu_s=600)
    assert budget.used_generations == 2  # the truncated generate line is charged, conservatively
    assert budget.used_batch_gpu_s == 1.5


def test_concurrent_generates_never_exceed_the_budget(tmp_path):
    import threading
    import time

    http, worker = make_server(tmp_path)
    log = tmp_path / "calls.jsonl"
    toolbox = ToolBox(ServerClient(http), Budget(max_generations=1), log_path=log)
    real_post = toolbox.client.post_turn
    posts = []

    def slow_post(*args, **kwargs):
        posts.append(1)
        time.sleep(0.2)  # both calls are inside generate before either finishes
        return real_post(*args, **kwargs)

    toolbox.client.post_turn = slow_post
    outs = []
    threads = [
        threading.Thread(target=lambda: outs.append(toolbox.call("generate", GEN)))
        for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    worker.stop()
    assert len(posts) == 1
    assert sum("budget" in o.get("error", "") for o in outs) == 1
    charged = [json.loads(x) for x in log.read_text().splitlines() if "charged_gpu_s" in x]
    assert len(charged) == 1


def test_timed_out_generate_is_charged(tmp_path):
    http, worker = make_server(tmp_path, start=False)
    log = tmp_path / "calls.jsonl"
    toolbox = ToolBox(ServerClient(http), Budget(), log_path=log, wait_timeout_s=0.2)
    out = toolbox.call("generate", GEN)
    worker.stop()
    assert "still" in out["error"]
    assert toolbox.budget.used_generations == 1
    assert json.loads(log.read_text().splitlines()[-1])["charged_gpu_s"] == 0.2


def test_unknown_conversation_is_not_charged(box):
    out = box.call("generate", {**GEN, "conversation_id": "nope123"})
    assert "error" in out and box.budget.used_generations == 0


def test_compare_gives_bootstrap_cis_and_the_difference(box):
    """Spec phase 3: compare reports CIs (from analysis/). Each request is one bootstrap unit;
    the two sides are resampled independently (they are not paired)."""
    a = [box.call("generate", {**GEN, "seed": s})["request_id"] for s in (1, 2, 3)]
    b = [box.call("generate", {**GEN, "seed": s})["request_id"] for s in (4, 5, 6)]
    out = box.call("compare", {"a": a, "b": b})
    for side in ("a", "b"):
        point = out[side]["kept_tokens_per_reveal_fwd"]
        lo, hi = out[side]["kept_tokens_per_reveal_fwd_ci95"]
        assert lo <= point <= hi
    diff = out["b_minus_a"]["kept_tokens_per_reveal_fwd"]
    assert diff["estimate"] == pytest.approx(
        out["b"]["kept_tokens_per_reveal_fwd"] - out["a"]["kept_tokens_per_reveal_fwd"]
    )
    lo, hi = diff["ci95"]
    assert lo <= diff["estimate"] <= hi
    assert "bootstrap" in out["note"] and "not paired" in out["note"]
    assert box.call("compare", {"a": a, "b": b}) == out  # seeded: the same twice


def test_compare_ci_of_a_single_request_is_degenerate(box):
    a = [box.call("generate", {**GEN, "seed": 1})["request_id"]]
    out = box.call("compare", {"a": a, "b": a})
    point = out["a"]["kept_tokens_per_reveal_fwd"]
    assert out["a"]["kept_tokens_per_reveal_fwd_ci95"] == [point, point]


def test_read_tools_accept_the_run_id(box):
    """Agents confuse the two ids generate returns (s004 eval session, 2026-12-04): the read
    tools take either."""
    out = box.call("generate", GEN)
    by_rid = box.call("get_trace_summary", {"request_id": out["request_id"]})
    by_run = box.call("get_trace_summary", {"request_id": out["run_id"]})
    assert "error" not in by_run and by_run == by_rid
    cmp = box.call("compare", {"a": [out["run_id"]], "b": [out["request_id"]]})
    assert "error" not in cmp, cmp


def test_run_ids_are_remembered_across_a_restart(tmp_path):
    http, worker = make_server(tmp_path)
    log = tmp_path / "calls.jsonl"
    out = ToolBox(ServerClient(http), Budget(), log_path=log).call("generate", GEN)
    restarted = ToolBox(ServerClient(http), Budget(), log_path=log)
    summary = restarted.call("score_broken_words", {"request_id": out["run_id"]})
    worker.stop()
    assert "error" not in summary, summary


def test_unknown_id_says_which_id_to_pass(box):
    out = box.call("get_trace_summary", {"request_id": "deadbeef1234"})
    assert "request_id or run_id that generate returned" in out["error"]


def test_timed_out_generate_is_corrected_once_it_finishes(tmp_path):
    """A timeout charges the wait provisionally; once the server finishes the request, the next
    budget check replaces it with the real batch time (it no longer eats the whole budget)."""
    http, worker = make_server(tmp_path, start=False)
    log = tmp_path / "calls.jsonl"
    toolbox = ToolBox(ServerClient(http), Budget(max_gpu_s=1.0), log_path=log, wait_timeout_s=0.2)
    out = toolbox.call("generate", GEN)
    assert "still" in out["error"] and toolbox.budget.used_batch_gpu_s == 0.2
    status = toolbox.call("budget_status", {})
    assert status["provisional"]["request_ids"]  # not finished yet: the charge stands
    worker.start()
    rid = status["provisional"]["request_ids"][0]
    toolbox.client.wait_record(rid, timeout_s=10)
    status = toolbox.call("budget_status", {})
    worker.stop()
    assert "provisional" not in status
    assert toolbox.budget.used_batch_gpu_s < 0.2
    assert toolbox.budget.used_generations == 1
    rebuilt = Budget.from_log(log, max_generations=5, max_gpu_s=1.0)
    assert rebuilt.used_generations == 1
    assert rebuilt.used_batch_gpu_s == pytest.approx(toolbox.budget.used_batch_gpu_s)


def test_budget_reset_starts_a_new_budget(tmp_path):
    log = tmp_path / "calls.jsonl"
    log.write_text('{"tool": "generate", "charged_gpu_s": 1.5}\n' * 3, encoding="utf-8")
    assert Budget.from_log(log, max_generations=3, max_gpu_s=600).spent()
    Budget.reset_log(log, reason="test")
    budget = Budget.from_log(log, max_generations=3, max_gpu_s=600)
    assert (budget.used_generations, budget.used_batch_gpu_s) == (0, 0.0)
    assert len(log.read_text().splitlines()) == 4  # the log is kept


def test_spent_budget_carries_the_hint():
    budget = Budget(max_generations=0, hint=" (reset it)")
    assert budget.spent().endswith("(reset it)")
