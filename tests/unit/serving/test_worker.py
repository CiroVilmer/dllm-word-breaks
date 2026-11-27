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

    def run(self, requests, emit=None):
        gens = super().run(requests, emit)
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


def test_the_backend_streams_live_events_into_the_feed(tmp_path):
    """The worker gives the backend the feed's push; every request's feed has the backend's
    start event and its steps, and is closed once the request has its record."""
    backend, store, records = run_all(tmp_path, [req(1), req(2)])
    worker_feed = backend.live_seen
    for rid in ("r1", "r2"):
        assert records[rid].status == "ok"
        assert worker_feed[rid][0]["type"] == "start"
        assert any(e["type"] == "step" for e in worker_feed[rid])


def test_feeds_are_closed_after_the_record(tmp_path):
    store = ServerStore(tmp_path)
    worker = Worker(FakeBackend(), store, max_batch=8, window_s=0.0, clock=lambda: 1.0)
    worker.submit(req(1))
    worker.start()
    worker.wait("r1", timeout=10)
    events, finished = worker.live.read("r1", 0, timeout=5)
    worker.stop()
    assert finished is True and events[0]["type"] == "start"
    assert store.record("r1").status == "ok"


def test_a_failed_job_closes_its_feeds(tmp_path):
    store = ServerStore(tmp_path)
    worker = Worker(FakeBackend(fail_on=frozenset({0})), store, window_s=0.0, clock=lambda: 1.0)
    worker.submit(req(1))
    worker.start()
    worker.wait("r1", timeout=10)
    _, finished = worker.live.read("r1", 0, timeout=5)
    worker.stop()
    assert finished is True and store.record("r1").status == "error"
