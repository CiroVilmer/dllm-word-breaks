"""Read-only chat store routes (no chat model) and typed chat routes in the OpenAPI export."""

from fastapi.testclient import TestClient

from dllm_planners.agents.client import ServerClient
from dllm_planners.api.app import create_app
from dllm_planners.api.openapi import export_app
from dllm_planners.models.fake import FakeTokenizer
from tests.support.agent_fakes import SETTINGS, make_server
from tests.support.serving_fakes import FakeBackend


def tokenizer(hf_id, revision, trust):
    return FakeTokenizer()


def one_turn(tmp_path, backend=None):
    """A conversation with one finished turn, written through the live chat server."""
    http, worker = make_server(tmp_path, backend)
    try:
        client = ServerClient(http)
        cid = client.new_conversation()
        rid = client.post_turn(cid, "hola", SETTINGS)
        client.wait_record(rid, timeout_s=30)
        live_bundle = http.get(f"/api/chat/requests/{rid}/bundle")
    finally:
        worker.stop()
    return cid, rid, live_bundle


def store_app(tmp_path):
    """The read-only app with no chat model, reading the same chat store."""
    return TestClient(
        create_app(tmp_path / "runs", tokenizer_loader=tokenizer, chat_dir=tmp_path / "chat")
    )


def test_store_lists_and_reads_conversations(tmp_path):
    cid, rid, _ = one_turn(tmp_path)
    client = store_app(tmp_path)
    (summary,) = client.get("/api/chat-store/conversations").json()
    assert summary["conversation_id"] == cid and summary["n_turns"] == 2
    assert summary["last_content"]
    detail = client.get(f"/api/chat-store/conversations/{cid}").json()
    assert [t["role"] for t in detail["turns"]] == ["user", "assistant"]
    assert [t["request_id"] for t in detail["turns"]] == [rid, rid]
    assert [t["status"] for t in detail["turns"]] == ["ok", "ok"]


def test_store_bundle_works_without_chat_model(tmp_path):
    _, rid, live = one_turn(tmp_path)
    assert live.status_code == 200
    stored = store_app(tmp_path).get(f"/api/chat-store/requests/{rid}/bundle")
    assert stored.status_code == 200 and stored.json() == live.json()


def test_store_bundle_unknown_is_404_and_error_record_is_409(tmp_path):
    cid, rid, _ = one_turn(tmp_path, FakeBackend(fail_on=frozenset({0})))
    client = store_app(tmp_path)
    assert client.get(f"/api/chat-store/requests/{rid}/bundle").status_code == 409
    assert client.get("/api/chat-store/requests/nope/bundle").status_code == 404
    turns = client.get(f"/api/chat-store/conversations/{cid}").json()["turns"]
    assert turns[0]["status"] == "error" and turns[0]["error"]


def test_missing_chat_dir_lists_nothing(tmp_path):
    client = store_app(tmp_path)
    assert client.get("/api/chat-store/conversations").json() == []
    assert client.get("/api/chat-store/conversations/nope").status_code == 404


def test_bad_ids_are_400(tmp_path):
    client = store_app(tmp_path)
    assert client.get("/api/chat-store/conversations/a b").status_code == 400
    assert client.get("/api/chat-store/requests/a b/bundle").status_code == 400


def test_openapi_has_chat_and_session_routes():
    doc = export_app().openapi()
    paths = doc["paths"]
    for path in (
        "/api/chat/info",
        "/api/chat/conversations/{conversation_id}/turns",
        "/api/chat-store/conversations",
        "/api/chat-store/requests/{request_id}/bundle",
        "/api/agent-sessions",
        "/api/concepts",
    ):
        assert path in paths, path
    schemas = doc["components"]["schemas"]
    assert "model_key" in schemas["ChatInfo"]["properties"]
    assert "request_id" in schemas["TurnAccepted"]["properties"]
    assert "batch_peers" in schemas["ServerRecordOut"]["properties"]


def test_truncated_records_and_conversation_lines_are_tolerated(tmp_path):
    cid, rid, _ = one_turn(tmp_path)
    with (tmp_path / "chat" / "records.jsonl").open("ab") as handle:
        handle.write(b'{"request_id": "x\xc3')
    with (tmp_path / "chat" / "conversations" / f"{cid}.jsonl").open("ab") as handle:
        handle.write(b'{"role": "us')
    client = store_app(tmp_path)
    listed = client.get("/api/chat-store/conversations")
    assert listed.status_code == 200 and listed.json()[0]["n_turns"] == 2
    detail = client.get(f"/api/chat-store/conversations/{cid}").json()
    assert detail["corrupt_lines"] == 2 and [t["status"] for t in detail["turns"]] == ["ok", "ok"]
    assert client.get(f"/api/chat-store/requests/{rid}/bundle").status_code == 200
