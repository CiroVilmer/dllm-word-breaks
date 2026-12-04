from dllm_planners.serving.store import ServerStore
from dllm_planners.serving.types import DecodeSettings, GenerationRequest
from dllm_planners.serving.worker import Worker
from tests.support.serving_fakes import FakeBackend


def req(i, *, isolated=False, tau=0.9):
    return GenerationRequest(
        request_id=f"r{i}",
        conversation_id=f"c{i}",
        turn=0,
        messages=({"role": "user", "content": "hola"},),
        settings=DecodeSettings("threshold-prefix", tau=tau, max_new_tokens=64, seed=i),
        isolated=isolated,
        submitted_at=0.0,
    )


def run_all(tmp_path, requests, backend=None):
    """Submit everything before the thread starts, so the first job sees the whole queue."""
    backend = backend or FakeBackend()
    store = ServerStore(tmp_path)
    worker = Worker(backend, store, max_batch=8, window_s=0.0, clock=lambda: 1.0)
    for r in requests:
        worker.submit(r)
    worker.start()
    records = {r.request_id: worker.wait(r.request_id, timeout=10) for r in requests}
    worker.stop()
    return backend, store, records


def test_compatible_requests_share_one_job(tmp_path):
    backend, _, _ = run_all(tmp_path, [req(1), req(2), req(3)])
    assert backend.calls == [["r1", "r2", "r3"]]


def test_batch_peers_are_recorded(tmp_path):
    _, _, records = run_all(tmp_path, [req(1), req(2), req(3)])
    assert records["r1"].batch_peers == ("r2", "r3")
    assert records["r1"].batch_id == records["r3"].batch_id


def test_each_generation_has_its_run(tmp_path):
    _, store, records = run_all(tmp_path, [req(1), req(2)])
    steps, result = store.steps_and_result(records["r2"])
    assert records["r2"].status == "ok" and steps and result["sample_id"] == "r2"


def test_isolated_request_is_its_own_job(tmp_path):
    backend, _, _ = run_all(tmp_path, [req(1, isolated=True), req(2), req(3)])
    assert backend.calls == [["r1"], ["r2", "r3"]]


def test_incompatible_settings_are_separate_jobs(tmp_path):
    backend, _, _ = run_all(tmp_path, [req(1, tau=0.9), req(2, tau=0.7)])
    assert backend.calls == [["r1"], ["r2"]]


def test_backend_error_writes_error_records_and_the_worker_continues(tmp_path):
    backend = FakeBackend(fail_on=frozenset({0}))
    _, _, records = run_all(tmp_path, [req(1, isolated=True), req(2)], backend)
    assert (records["r1"].status, records["r1"].run_id) == ("error", None)
    assert "fake failure" in records["r1"].error
    assert records["r2"].status == "ok"


def test_assistant_turn_is_appended(tmp_path):
    _, store, records = run_all(tmp_path, [req(1)])
    _, result = store.steps_and_result(records["r1"])
    assert store.conversation("c1") == [
        {"role": "assistant", "content": result["output_text"], "request_id": "r1"}
    ]


def test_pending_until_finished(tmp_path):
    store = ServerStore(tmp_path)
    worker = Worker(FakeBackend(), store, window_s=0.0)
    worker.submit(req(1))
    assert worker.is_pending("r1")
    worker.start()
    worker.wait("r1", timeout=10)
    worker.stop()
    assert not worker.is_pending("r1")


class WrongCountBackend(FakeBackend):
    """Returns one generation too few on its first job: an error outside the backend's own run."""

    def run(self, requests):
        gens = super().run(requests)
        return gens[:-1] if len(self.calls) == 1 else gens


def test_worker_survives_an_error_outside_the_backend(tmp_path):
    _, _, records = run_all(tmp_path, [req(1), req(2, tau=0.7)], WrongCountBackend())
    assert records["r1"].status == "error"
    assert records["r2"].status == "ok"


def test_stop_wakes_waiters_of_unfinished_requests(tmp_path):
    import threading

    worker = Worker(FakeBackend(), ServerStore(tmp_path), window_s=0.0)
    worker.submit(req(1))  # never started: r1 stays queued
    import time

    threading.Timer(0.05, worker.stop).start()
    t0 = time.monotonic()
    assert worker.wait("r1", timeout=5) is None
    assert time.monotonic() - t0 < 1.0


# ---- model control (load / release between jobs, design 2026-12-04) ----------------------------


def test_control_runs_on_the_worker_thread_and_returns_seconds(tmp_path):
    import threading

    store = ServerStore(tmp_path)
    worker = Worker(FakeBackend(), store, max_batch=8, window_s=0.0)
    seen = []
    worker.start()
    try:
        seconds = worker.control(lambda: seen.append(threading.current_thread().name), timeout=5)
    finally:
        worker.stop()
    assert seen == ["serving-worker"]
    assert seconds >= 0.0


def test_control_runs_before_queued_jobs(tmp_path):
    backend = FakeBackend()
    store = ServerStore(tmp_path)
    worker = Worker(backend, store, max_batch=8, window_s=0.0)
    order = []
    worker.submit(req(1))
    import threading

    box = {}
    t = threading.Thread(target=lambda: box.update(s=worker.control(lambda: order.append("ctl"))))
    t.start()
    while not worker._controls:  # the control is queued before the thread starts
        pass
    worker.start()
    t.join(timeout=5)
    worker.wait("r1", timeout=5)
    worker.stop()
    order.extend(c for call in backend.calls for c in call)
    assert order == ["ctl", "r1"]


def test_control_error_reaches_the_caller_and_the_worker_survives(tmp_path):
    import pytest

    store = ServerStore(tmp_path)
    worker = Worker(FakeBackend(), store, max_batch=8, window_s=0.0, clock=lambda: 1.0)
    worker.start()
    try:

        def boom():
            raise RuntimeError("no memory")

        with pytest.raises(RuntimeError, match="no memory"):
            worker.control(boom, timeout=5)
        worker.submit(req(1))
        assert worker.wait("r1", timeout=5).status == "ok"
    finally:
        worker.stop()


def test_control_on_a_stopped_worker_fails_fast(tmp_path):
    import pytest

    worker = Worker(FakeBackend(), ServerStore(tmp_path), max_batch=8, window_s=0.0)
    worker.start()
    worker.stop()
    with pytest.raises(RuntimeError, match="stopped"):
        worker.control(lambda: None, timeout=1)
