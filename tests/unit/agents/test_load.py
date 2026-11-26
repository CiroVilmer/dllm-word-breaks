import pytest

from dllm_planners.agents.load import busy_seconds, load_metrics, percentiles

INFO = {"model_key": "fast-dllm-v2-1.5b", "max_batch": 8, "batched": True}


def record(rid, *, batch="b1", peers=(), sub=0.0, start=1.0, fin=2.0, status="ok"):
    return {
        "request_id": rid,
        "conversation_id": "c",
        "turn": 0,
        "status": status,
        "run_id": None if status == "error" else f"chat-{rid}",
        "batch_id": batch,
        "batch_peers": list(peers),
        "submitted_at": sub,
        "started_at": start,
        "finished_at": fin,
        "error": "boom" if status == "error" else None,
    }


def posted(rid):
    return {"kind": "posted", "request_id": rid, "persona": "p", "seed": 0}


def reply(rec, n=10):
    return {"kind": "reply", "request_id": rec["request_id"], "record": rec, "n_generated": n}


def test_percentiles_nearest_rank():
    assert percentiles(list(range(1, 11))) == {"n": 10, "p50": 5, "p90": 9, "max": 10}
    assert percentiles([]) == {"n": 0, "p50": None, "p90": None, "max": None}


def test_busy_seconds_union():
    assert busy_seconds([(0, 2), (1, 3), (5, 6)]) == 4.0
    assert busy_seconds([]) == 0.0


def test_batch_counted_once():
    recs = [record(r, batch="b1", peers=[x for x in "abc" if x != r]) for r in "abc"]
    recs.append(record("d", batch="b2"))
    events = [posted(r["request_id"]) for r in recs] + [reply(r) for r in recs]
    out = load_metrics(events, wall_s=10.0, info=INFO)["batch_size"]
    assert out == {"n_batches": 2, "p50": 1, "max": 3, "mean": 2.0}


def test_throughput_three_ways():
    recs = [record("a", sub=0.0, start=1.0, fin=4.0), record("b", sub=0.5, start=6.0, fin=10.0)]
    events = [posted("a"), posted("b"), reply(recs[0], n=10), reply(recs[1], n=30)]
    t = load_metrics(events, wall_s=20.0, info=INFO)["throughput"]
    assert t["orchestrator_wall"] == {
        "seconds": 20.0,
        "requests_per_s": 0.1,
        "tokens_per_s": 2.0,
        "n": 2,
    }
    assert t["server_span"]["seconds"] == 10.0
    assert t["server_busy"]["seconds"] == 7.0
    assert t["server_busy"]["tokens_per_s"] == pytest.approx(40 / 7)


def test_queue_wait_and_run_time():
    recs = [record("a", sub=0.0, start=1.0, fin=4.0), record("b", sub=0.0, start=3.0, fin=4.0)]
    out = load_metrics([reply(r) for r in recs], wall_s=5.0, info=INFO)
    assert out["queue_wait_s"] == {"n": 2, "p50": 1.0, "p90": 3.0, "max": 3.0}
    assert out["run_s"]["max"] == 3.0


def test_missing_and_errors_counted():
    ok, err = record("a"), record("b", status="error", batch="b2")
    events = [posted("a"), posted("b"), posted("c"), reply(ok, n=10), reply(err, n=None)]
    out = load_metrics(events, wall_s=10.0, info=INFO)
    assert out["requests"] == {"posted": 3, "answered": 2, "ok": 1, "error": 1, "missing": 1}
    assert out["throughput"]["orchestrator_wall"]["tokens_per_s"] == 1.0
    assert out["throughput"]["orchestrator_wall"]["n"] == 1


def test_no_replies_gives_empty_numbers():
    out = load_metrics([posted("a")], wall_s=3.0, info=INFO)
    assert out["throughput"]["server_span"] == {
        "seconds": 0.0,
        "requests_per_s": None,
        "tokens_per_s": None,
        "n": 0,
    }
    assert out["batch_size"] == {"n_batches": 0, "p50": None, "max": None, "mean": None}


def test_server_context_and_note():
    out = load_metrics(
        [], wall_s=1.0, info={"model_key": "llada", "max_batch": 1, "batched": False}
    )
    assert out["server"] == {"model_key": "llada", "max_batch": 1, "batched_warning": True}
    assert "exploratory" in out["note"]
