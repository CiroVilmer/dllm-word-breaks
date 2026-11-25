import pytest
from fastapi.testclient import TestClient

from dllm_planners.api.app import create_app
from dllm_planners.models.fake import FakeTokenizer
from dllm_planners.serving.store import ServerRecord, ServerStore
from tests.support.serving_fakes import fake_generation


def record(rid, *, status="ok", run_id=None, error=None, peers=()):
    return ServerRecord(
        request_id=rid,
        conversation_id="c1",
        turn=0,
        status=status,
        run_id=run_id,
        batch_id="b1",
        batch_peers=tuple(peers),
        submitted_at=1.0,
        started_at=2.0,
        finished_at=3.0,
        error=error,
    )


def test_generation_roundtrip(tmp_path):
    store = ServerStore(tmp_path)
    gen = fake_generation("r1")
    store.write_generation(gen, record("r1", run_id=gen.manifest["run_id"], peers=["r2"]))
    rec = store.record("r1")
    assert rec.run_id == "chat-r1" and rec.batch_peers == ("r2",)
    steps, result = store.steps_and_result(rec)
    assert len(steps) == len(gen.steps) and result["output_ids"] == gen.result["output_ids"]


def test_run_is_written_before_the_record(tmp_path, monkeypatch):
    store = ServerStore(tmp_path)
    gen = fake_generation("r1")

    def broken(_line):
        raise OSError("disk full")

    monkeypatch.setattr(store, "_append_record", broken)
    with pytest.raises(OSError):
        store.write_generation(gen, record("r1", run_id="chat-r1"))
    assert (tmp_path / "runs" / "chat-r1" / "samples" / "r1" / "result.json").exists()
    assert store.record("r1") is None


def test_error_record_has_no_run(tmp_path):
    store = ServerStore(tmp_path)
    store.write_error(record("r1", status="error", error="OutOfMemoryError()"))
    rec = store.record("r1")
    assert (rec.status, rec.run_id, rec.error) == ("error", None, "OutOfMemoryError()")


def test_last_record_wins(tmp_path):
    store = ServerStore(tmp_path)
    store.write_error(record("r1", status="error", error="first"))
    store.write_error(record("r1", status="error", error="second"))
    assert store.record("r1").error == "second"


def test_unknown_request_has_no_record(tmp_path):
    assert ServerStore(tmp_path).record("nope") is None


def test_conversation_keeps_turn_order(tmp_path):
    store = ServerStore(tmp_path)
    store.append_turn("c1", "user", "hola", None)
    store.append_turn("c1", "assistant", "buenas", "r1")
    store.append_turn("c1", "user", "¿qué tal?", None)
    turns = store.conversation("c1")
    assert [(t["role"], t["content"]) for t in turns] == [
        ("user", "hola"),
        ("assistant", "buenas"),
        ("user", "¿qué tal?"),
    ]
    assert turns[1]["request_id"] == "r1"


def test_unknown_conversation_is_empty(tmp_path):
    assert ServerStore(tmp_path).conversation("c9") == []


def test_the_viewer_reads_server_runs(tmp_path):
    store = ServerStore(tmp_path)
    gen = fake_generation("r1")
    store.write_generation(gen, record("r1", run_id="chat-r1"))
    app = create_app(
        tmp_path / "runs", tokenizer_loader=lambda hf_id, revision, trust: FakeTokenizer()
    )
    runs = TestClient(app).get("/api/runs").json()
    assert [r["run_id"] for r in runs] == ["chat-r1"]


def test_created_conversation_exists_and_is_empty(tmp_path):
    store = ServerStore(tmp_path)
    assert not store.has_conversation("c1")
    store.create_conversation("c1")
    assert store.has_conversation("c1") and store.conversation("c1") == []
