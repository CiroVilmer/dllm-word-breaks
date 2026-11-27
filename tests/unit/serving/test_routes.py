import json

import pytest
from fastapi.testclient import TestClient

from dllm_planners.api.app import create_app
from dllm_planners.models.fake import FakeTokenizer
from dllm_planners.serving.service import ChatService
from dllm_planners.serving.store import ServerStore
from dllm_planners.serving.worker import Worker
from tests.support.serving_fakes import FakeBackend

SETTINGS = {"planner": "threshold-prefix", "tau": 0.9, "max_new_tokens": 64, "seed": 0}


def make(tmp_path, backend=None, *, start=True):
    backend = backend or FakeBackend()
    store = ServerStore(tmp_path / "chat")
    worker = Worker(backend, store, window_s=0.0)
    if start:
        worker.start()
    service = ChatService(worker, store, "fast-dllm-v2-1.5b")
    app = create_app(
        tmp_path / "runs",
        tokenizer_loader=lambda hf_id, revision, trust: FakeTokenizer(),
        chat=service,
    )
    return TestClient(app), backend, worker, store


@pytest.fixture
def chat(tmp_path):
    client, backend, worker, store = make(tmp_path)
    yield client, backend, worker, store
    worker.stop()


def new_conversation(client):
    return client.post("/api/chat/conversations").json()["conversation_id"]


def post_turn(client, cid, content="hola", settings=SETTINGS, **extra):
    body = {"content": content, "settings": settings, **extra}
    return client.post(f"/api/chat/conversations/{cid}/turns", json=body)


def frames(text):
    """The JSON payloads of an SSE body, in order."""
    prefix = "data: "
    lines = text.splitlines()
    return [json.loads(line[len(prefix) :]) for line in lines if line.startswith(prefix)]


def test_post_turn_then_stream_ends_with_done(chat):
    client, _, _, _ = chat
    cid = new_conversation(client)
    resp = post_turn(client, cid)
    assert resp.status_code == 202
    rid = resp.json()["request_id"]
    events = frames(client.get(f"/api/chat/requests/{rid}/events").text)
    assert events[0]["type"] == "start" and events[-1]["type"] == "done"
    assert any(e["type"] == "step" for e in events)


def test_record_and_conversation_after_the_turn(chat):
    client, _, worker, _ = chat
    cid = new_conversation(client)
    rid = post_turn(client, cid).json()["request_id"]
    worker.wait(rid, timeout=10)
    record = client.get(f"/api/chat/requests/{rid}").json()
    assert record["status"] == "ok" and record["conversation_id"] == cid
    turns = client.get(f"/api/chat/conversations/{cid}").json()["turns"]
    assert [t["role"] for t in turns] == ["user", "assistant"]


def test_second_turn_sends_the_whole_history(chat):
    client, backend, worker, _ = chat
    cid = new_conversation(client)
    worker.wait(post_turn(client, cid, "uno").json()["request_id"], timeout=10)
    rid = post_turn(client, cid, "dos").json()["request_id"]
    worker.wait(rid, timeout=10)
    assert backend.requests[rid].turn == 1
    roles = [m["role"] for m in backend.requests[rid].messages]
    assert roles == ["user", "assistant", "user"]


def test_invalid_settings_are_422_and_nothing_is_queued(chat):
    client, backend, _, _ = chat
    cid = new_conversation(client)
    resp = post_turn(client, cid, settings={**SETTINGS, "max_new_tokens": 50})
    assert resp.status_code == 422
    resp = post_turn(client, cid, settings={"planner": "threshold-prefix", "max_new_tokens": 64})
    assert resp.status_code == 422
    assert backend.calls == []
    assert client.get(f"/api/chat/conversations/{cid}").json()["turns"] == []


def test_second_turn_while_the_first_is_pending_is_409(tmp_path):
    client, _, worker, _ = make(tmp_path, start=False)
    cid = new_conversation(client)
    assert post_turn(client, cid).status_code == 202
    assert post_turn(client, cid).status_code == 409
    worker.start()
    worker.stop()


def test_pending_request_reads_202(tmp_path):
    client, _, worker, _ = make(tmp_path, start=False)
    rid = post_turn(client, new_conversation(client)).json()["request_id"]
    resp = client.get(f"/api/chat/requests/{rid}")
    assert (resp.status_code, resp.json()) == (202, {"status": "pending"})
    worker.start()
    worker.stop()


def test_unknown_conversation_is_404(chat):
    client, _, _, _ = chat
    assert post_turn(client, "nope123").status_code == 404
    assert client.get("/api/chat/conversations/nope123").status_code == 404


def test_unknown_request_is_404(chat):
    client, _, _, _ = chat
    assert client.get("/api/chat/requests/nope123").status_code == 404
    assert client.get("/api/chat/requests/nope123/events").status_code == 404


def test_malformed_id_is_400(chat):
    client, _, _, _ = chat
    assert client.get("/api/chat/requests/..bad").status_code == 400


def test_disconnect_mid_stream_still_persists(chat):
    client, _, worker, store = chat
    rid = post_turn(client, new_conversation(client)).json()["request_id"]
    with client.stream("GET", f"/api/chat/requests/{rid}/events") as resp:
        next(resp.iter_lines())
    record = worker.wait(rid, timeout=10)
    assert record.status == "ok"
    assert (store.runs_dir / record.run_id / "samples" / rid / "result.json").exists()


def test_backend_error_streams_an_error_frame(tmp_path):
    client, _, worker, _ = make(tmp_path, FakeBackend(fail_on=frozenset({0})))
    rid = post_turn(client, new_conversation(client)).json()["request_id"]
    events = frames(client.get(f"/api/chat/requests/{rid}/events").text)
    worker.stop()
    assert [e["type"] for e in events] == ["error"]
    assert "fake failure" in events[0]["detail"]


def test_planners_lists_the_count_and_grouping_rules(chat):
    client, _, _, _ = chat
    body = client.get("/api/chat/planners").json()
    assert "threshold-prefix" in body["planners"] and "co-reveal" in body["groupings"]


def test_read_only_app_is_unchanged_without_chat(tmp_path):
    app = create_app(tmp_path, tokenizer_loader=lambda h, r, t: FakeTokenizer())
    paths = set(app.openapi()["paths"])
    assert not any(p.startswith("/api/chat/") for p in paths)
    client = TestClient(app)
    pre = client.options(
        "/api/runs",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
    )
    assert pre.status_code == 400


def test_failed_turn_is_left_out_of_the_next_prompt(tmp_path):
    client, backend, worker, _ = make(tmp_path, FakeBackend(fail_on=frozenset({0})))
    cid = new_conversation(client)
    worker.wait(post_turn(client, cid, "uno").json()["request_id"], timeout=10)
    rid = post_turn(client, cid, "dos").json()["request_id"]
    worker.wait(rid, timeout=10)
    worker.stop()
    assert backend.requests[rid].messages == ({"role": "user", "content": "dos"},)


def test_turn_without_json_content_type_is_refused(chat):
    """Pins FastAPI's strict JSON content type (0.159): a cross-site page cannot queue a decode
    with a CORS-simple body (text/plain, or a Blob with no content type)."""
    client, backend, _, _ = chat
    cid = new_conversation(client)
    body = json.dumps({"content": "hola", "settings": SETTINGS})
    url = f"/api/chat/conversations/{cid}/turns"
    plain = client.post(url, content=body, headers={"Content-Type": "text/plain"})
    assert plain.status_code == 422
    # a cross-site fetch with a Blob body sends no content type at all
    bare = client.post(url, content=body.encode())
    assert "content-type" not in bare.request.headers
    assert bare.status_code == 422
    assert backend.calls == []


def test_waiting_stream_sends_keepalives(tmp_path):
    from dllm_planners.serving.service import ChatService

    store = ServerStore(tmp_path)
    worker = Worker(FakeBackend(), store, window_s=0.0)  # not started: the request waits
    service = ChatService(worker, store, "fast-dllm-v2-1.5b", keepalive_s=0.01)
    cid = service.new_conversation()
    from dllm_planners.serving.types import DecodeSettings

    rid = service.post_turn(
        cid, "hola", DecodeSettings("threshold-prefix", tau=0.9, max_new_tokens=64), False
    )
    assert next(service.events(rid)) == ": keepalive\n\n"


def test_stream_ends_with_an_error_when_the_worker_stops(tmp_path):
    from dllm_planners.serving.service import ChatService
    from dllm_planners.serving.types import DecodeSettings

    store = ServerStore(tmp_path)
    worker = Worker(FakeBackend(), store, window_s=0.0)  # never started
    service = ChatService(worker, store, "fast-dllm-v2-1.5b", keepalive_s=0.01)
    settings = DecodeSettings("threshold-prefix", tau=0.9, max_new_tokens=64)
    rid = service.post_turn(service.new_conversation(), "hola", settings, False)
    worker.stop()
    frames_out = list(service.events(rid))
    assert len(frames_out) == 1 and frames_out[0].startswith("event: error")


def test_bundle_of_a_finished_request(chat):
    client, _, worker, _ = chat
    rid = post_turn(client, new_conversation(client)).json()["request_id"]
    worker.wait(rid, timeout=10)
    resp = client.get(f"/api/chat/requests/{rid}/bundle")
    assert resp.status_code == 200
    body = resp.json()
    assert body["result"]["sample_id"] == rid and body["steps"]


def test_bundle_of_a_failed_request_is_409(tmp_path):
    client, _, worker, _ = make(tmp_path, FakeBackend(fail_on=frozenset({0})))
    rid = post_turn(client, new_conversation(client)).json()["request_id"]
    worker.wait(rid, timeout=10)
    worker.stop()
    resp = client.get(f"/api/chat/requests/{rid}/bundle")
    assert resp.status_code == 409 and "fake failure" in resp.json()["detail"]


def test_chat_runs_stay_out_of_the_api_runs_dir(chat, tmp_path):
    from dllm_planners.bench.plan import measured_wall_times

    client, _, worker, _ = chat
    worker.wait(post_turn(client, new_conversation(client)).json()["request_id"], timeout=10)
    assert client.get("/api/runs").json() == []
    assert measured_wall_times(tmp_path / "runs") == {}


def test_info_reports_the_model(chat):
    client, _, _, _ = chat
    assert client.get("/api/chat/info").json() == {
        "model_key": "fast-dllm-v2-1.5b",
        "max_batch": 8,
        "stub": False,
    }


class GatedBackend(FakeBackend):
    """Emits its live events, then holds the job until `release` is set: a stream can read the
    live events of a request that is still running."""

    def __init__(self):
        super().__init__()
        import threading

        self.emitted = threading.Event()
        self.release = threading.Event()

    def run(self, requests, emit=None):
        gens = super().run(requests, emit)
        self.emitted.set()
        assert self.release.wait(timeout=10)
        return gens


def live_service(tmp_path, backend):
    from dllm_planners.serving.types import DecodeSettings

    store = ServerStore(tmp_path)
    worker = Worker(backend, store, window_s=0.0)
    worker.start()
    service = ChatService(worker, store, "fast-dllm-v2-1.5b", keepalive_s=0.05)
    settings = DecodeSettings("threshold-prefix", tau=0.9, max_new_tokens=64)
    rid = service.post_turn(service.new_conversation(), "hola", settings, False)
    return service, worker, store, rid


def parse(frame):
    return json.loads(frame.split("data: ", 1)[1])


def test_a_running_request_streams_its_live_steps_before_it_finishes(tmp_path):
    backend = GatedBackend()
    service, worker, store, rid = live_service(tmp_path, backend)
    try:
        assert backend.emitted.wait(timeout=10)
        stream = service.events(rid)
        live = []
        n_live = len(backend.live_seen[rid])
        while len(live) < n_live:
            frame = next(stream)
            if not frame.startswith(":"):
                live.append(parse(frame))
        assert worker.is_pending(rid)  # all of that arrived while the request still ran
        assert live == backend.live_seen[rid]
        assert live[0]["live"] is True and all("display" in e for e in live[1:])
        backend.release.set()
        rest = [parse(f) for f in stream if not f.startswith(":")]
    finally:
        backend.release.set()
        worker.stop()
    assert [e["type"] for e in rest] == ["done"]  # no replay after a live stream
    _, result = store.steps_and_result(store.record(rid))
    assert rest[0]["text"] == result["output_text"]
    assert rest[0]["n_tokens"] == len(result["output_ids"])


def test_a_request_whose_feed_is_gone_is_replayed(tmp_path):
    from dllm_planners.serving.live import LiveFeed

    backend = FakeBackend()
    store = ServerStore(tmp_path)
    worker = Worker(backend, store, window_s=0.0)
    worker.live = LiveFeed(keep_finished=0)  # a closed feed is dropped at once
    worker.start()
    service = ChatService(worker, store, "fast-dllm-v2-1.5b", keepalive_s=0.05)
    from dllm_planners.serving.types import DecodeSettings

    settings = DecodeSettings("threshold-prefix", tau=0.9, max_new_tokens=64)
    rid = service.post_turn(service.new_conversation(), "hola", settings, False)
    worker.wait(rid, timeout=10)
    events = [parse(f) for f in service.events(rid) if not f.startswith(":")]
    worker.stop()
    assert events[0]["type"] == "start" and "live" not in events[0]
    assert events[-1]["type"] == "done"


APPROVAL = {
    "session": "20261127-adhoc",
    "tool": "generate",
    "arguments": {"prompt": "hola"},
    "number": 4,
    "timeout_s": 60,
}


def test_approval_round_trip(chat):
    client, _, _, store = chat
    created = client.post("/api/chat/approvals", json=APPROVAL)
    assert created.status_code == 201
    aid = created.json()["id"]
    pending = client.get("/api/chat/approvals", params={"status": "pending"}).json()
    assert [a["id"] for a in pending] == [aid]
    decided = client.post(f"/api/chat/approvals/{aid}/decision", json={"approved": True})
    assert decided.status_code == 200 and decided.json()["status"] == "approved"
    assert client.get(f"/api/chat/approvals/{aid}").json()["status"] == "approved"
    assert (store.root / "approvals.jsonl").exists()


def test_a_second_decision_is_409(chat):
    client, _, _, _ = chat
    aid = client.post("/api/chat/approvals", json=APPROVAL).json()["id"]
    client.post(f"/api/chat/approvals/{aid}/decision", json={"approved": False})
    again = client.post(f"/api/chat/approvals/{aid}/decision", json={"approved": True})
    assert again.status_code == 409


def test_unknown_approval_is_404_and_bad_ids_400(chat):
    client, _, _, _ = chat
    assert client.get("/api/chat/approvals/nope123").status_code == 404
    assert client.get("/api/chat/approvals/..%2Fx").status_code in (400, 404)


def test_invalid_approval_bodies_are_422(chat):
    client, _, _, _ = chat
    assert client.post("/api/chat/approvals", json={**APPROVAL, "timeout_s": 0}).status_code == 422
    assert client.post("/api/chat/approvals", json={**APPROVAL, "extra": 1}).status_code == 422
    aid = client.post("/api/chat/approvals", json=APPROVAL).json()["id"]
    bad = client.post(f"/api/chat/approvals/{aid}/decision", json={"approved": "yes"})
    assert bad.status_code == 422
