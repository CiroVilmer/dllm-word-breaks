from dllm_planners.serving.scheduler import next_batch
from dllm_planners.serving.types import DecodeSettings, GenerationRequest


def req(i, tau=0.9, *, isolated=False, t=0.0):
    return GenerationRequest(
        request_id=f"r{i}",
        conversation_id=f"c{i}",
        turn=0,
        messages=({"role": "user", "content": "hola"},),
        settings=DecodeSettings("threshold-prefix", tau=tau, max_new_tokens=64, seed=i),
        isolated=isolated,
        submitted_at=t,
    )


def ids(batch):
    return [r.request_id for r in batch]


def run(pending, *, now=1.0, max_batch=4, window_s=0.05, batched_model=True):
    return ids(
        next_batch(
            pending, max_batch=max_batch, window_s=window_s, now=now, batched_model=batched_model
        )
    )


def test_empty_queue_runs_nothing():
    assert run([]) == []


def test_isolated_head_runs_alone():
    assert run([req(1, isolated=True), req(2), req(3)]) == ["r1"]


def test_isolated_never_joins_a_batch():
    assert run([req(1), req(2, isolated=True), req(3)]) == ["r1", "r3"]


def test_groups_by_key_in_arrival_order():
    pending = [req(1, 0.9), req(2, 0.7), req(3, 0.9), req(4, 0.9)]
    assert run(pending) == ["r1", "r3", "r4"]


def test_waits_inside_the_window():
    assert run([req(1, t=1.0), req(2, t=1.0)], now=1.01) == []


def test_full_batch_runs_before_the_window():
    pending = [req(i, t=1.0) for i in range(4)]
    assert run(pending, now=1.0) == ["r0", "r1", "r2", "r3"]


def test_batch_is_capped_at_max_batch():
    pending = [req(i) for i in range(6)]
    assert run(pending) == ["r0", "r1", "r2", "r3"]


def test_oldest_request_decides_the_key():
    pending = [req(1, 0.7, t=0.0), req(2, 0.9, t=0.1), req(3, 0.9, t=0.2)]
    assert run(pending) == ["r1"]


def test_unbatched_model_runs_one_at_a_time():
    assert run([req(1), req(2)], batched_model=False) == ["r1"]
