"""Read-only chat store routes (no chat model) and typed chat routes in the OpenAPI export."""

import json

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
        "/api/walkthrough",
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


# ---- conversation titles and origins (2026-12-04) -----------------------------------------------


def _jsonl(path, rows):
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_title_is_the_first_user_message(tmp_path):
    cid, _, _ = one_turn(tmp_path)
    (summary,) = store_app(tmp_path).get("/api/chat-store/conversations").json()
    assert summary["title"] == "hola"
    assert summary["origin"] is None


def test_persona_and_agent_conversations_name_their_origin(tmp_path):
    cid, rid, _ = one_turn(tmp_path)
    _jsonl(
        tmp_path / "runs" / "persona-sessions" / "20261204T000000Z" / "personas.jsonl",
        [
            {"kind": "posted", "persona": "es-cocina", "request_id": rid},
            {
                "kind": "reply",
                "persona": "es-cocina",
                "request_id": rid,
                "record": {"conversation_id": cid, "status": "ok"},
            },
        ],
    )
    client = store_app(tmp_path)
    (summary,) = client.get("/api/chat-store/conversations").json()
    assert summary["origin"] == {
        "kind": "persona",
        "session": "20261204T000000Z",
        "label": "es-cocina",
    }
    assert summary["title"] == "Persona es-cocina: hola"
    detail = client.get(f"/api/chat-store/conversations/{cid}").json()
    assert detail["title"] == "Persona es-cocina: hola"


def test_agent_generate_names_the_agent_session(tmp_path):
    cid, rid, _ = one_turn(tmp_path)
    _jsonl(
        tmp_path / "runs" / "agent-sessions" / "20261204T000000Z-adhoc" / "transcript.jsonl",
        [
            {"kind": "start", "task": "compará dos umbrales"},
            {
                "kind": "tool_result",
                "tool": "generate",
                "result": {"request_id": rid, "conversation_id": cid},
            },
        ],
    )
    (summary,) = store_app(tmp_path).get("/api/chat-store/conversations").json()
    assert summary["origin"]["kind"] == "agent"
    assert summary["origin"]["session"] == "20261204T000000Z-adhoc"
    assert summary["title"] == "Agente: hola"


def test_long_first_message_is_shortened(tmp_path):
    from dllm_planners.api.chat_store import title_for

    assert title_for([{"role": "user", "content": "a" * 200}], None).endswith("…")
    assert len(title_for([{"role": "user", "content": "a" * 200}], None)) <= 81
    assert title_for([], None) == "Conversación vacía"


def test_a_conversation_names_the_planner_of_its_first_reply(tmp_path):
    one_turn(tmp_path)
    (run_dir,) = (tmp_path / "chat" / "runs").iterdir()
    planner = json.loads((run_dir / "manifest.json").read_text())["planner"]
    (summary,) = store_app(tmp_path).get("/api/chat-store/conversations").json()
    assert summary["planner_name"] == planner["name"]
    assert summary["planner_params"] == planner["count"]["params"]


def test_a_conversation_without_a_readable_run_has_no_planner(tmp_path):
    cid, _, _ = one_turn(tmp_path, FakeBackend(fail_on=frozenset({0})))
    (summary,) = store_app(tmp_path).get("/api/chat-store/conversations").json()
    assert summary["conversation_id"] == cid
    assert summary["planner_name"] is None and summary["planner_params"] == {}


def test_planner_stats_pool_replies_by_planner(tmp_path, monkeypatch):
    from dllm_planners.api import chat_store

    monkeypatch.setattr(chat_store, "_SCORES", {})
    one_turn(tmp_path)
    (stat,) = store_app(tmp_path).get("/api/chat-store/planner-stats").json()
    (run_dir,) = (tmp_path / "chat" / "runs").iterdir()
    planner = json.loads((run_dir / "manifest.json").read_text())["planner"]
    assert stat["planner_name"] == planner["name"] and stat["lang"] == "all"
    assert stat["n_replies"] == 1 and stat["n_conversations"] == 1
    assert stat["tokens_per_forward"] > 0
    # a manual chat has no language, so no broken words
    assert stat["n_scored"] == 0 and stat["broken_per_100"] is None


def test_planner_stats_score_a_persona_reply_in_its_language(tmp_path, monkeypatch):
    from dllm_planners.api import chat_store
    from dllm_planners.api.sessions import ConversationOrigin
    from dllm_planners.serving.store import ServerStore
    from tests.support.fake_lexicon import fake_lexicon

    monkeypatch.setattr(chat_store, "_SCORES", {})
    monkeypatch.setattr(chat_store, "_LEXICON", [fake_lexicon()])
    cid, _, _ = one_turn(tmp_path)
    origin = ConversationOrigin(kind="persona", session="s", label="es-cocina")
    stats = chat_store.planner_stats(ServerStore(tmp_path / "chat"), {cid: origin})
    by_lang = {s.lang: s for s in stats}
    assert set(by_lang) == {"all", "es"}
    assert by_lang["es"].n_scored == 1 and by_lang["es"].broken_per_100 is not None
    assert by_lang["all"].n_replies == by_lang["es"].n_replies == 1
