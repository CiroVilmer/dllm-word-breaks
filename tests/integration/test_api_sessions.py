"""Agent and persona session routes over real sessions written by the phase 4 and 5 code."""

import pytest
from fastapi.testclient import TestClient

from dllm_planners.api.app import create_app
from dllm_planners.api.errors import InvalidRequest
from dllm_planners.api.sessions import check_session_id
from tests.support.sessions import EVAL_TASK, make_agent_session, make_persona_session


def app_for(tmp_path):
    runs = tmp_path / "runs"
    return TestClient(create_app(runs)), runs / "agent-sessions", runs / "persona-sessions"


def all_concepts(events):
    return {c for e in events for c in e["concepts"]}


def test_agent_session_detail(tmp_path):
    client, agents, _ = app_for(tmp_path)
    sid = make_agent_session(agents, tmp_path)
    listed = client.get("/api/agent-sessions").json()
    assert [s["id"] for s in listed] == [sid] and listed[0]["kind"] == "adhoc"
    assert listed[0]["task"] == "Which planners?" and listed[0]["stop_reason"] == "answered"
    detail = client.get(f"/api/agent-sessions/{sid}").json()
    assert detail["plan"].startswith("Plan")
    kinds = [e["kind"] for e in detail["events"]]
    assert "model_input" not in kinds and "tool_call" in kinds and kinds[-1] == "end"
    assert detail["model_inputs"] >= 1 and detail["corrupt_lines"] == 0
    assert all(e["concepts"] for e in detail["events"])
    assert {"planning", "tool", "agent-loop"} <= all_concepts(detail["events"])
    assert "Listed." in detail["answer_md"]
    assert detail["grade"] is None and detail["summary"]["passed"] is None


def test_eval_session_has_its_grade(tmp_path):
    client, agents, _ = app_for(tmp_path)
    sid = make_agent_session(agents, tmp_path, eval=True)
    assert sid.endswith(f"-eval/{EVAL_TASK}")
    (summary,) = client.get("/api/agent-sessions").json()
    assert summary["id"] == sid and summary["kind"] == "eval" and summary["passed"] is True
    detail = client.get(f"/api/agent-sessions/{sid}").json()
    assert detail["grade"]["task_id"] == EVAL_TASK and detail["grade"]["passed"] is True


def test_denied_generate_is_tagged_human_in_the_loop(tmp_path):
    client, agents, _ = app_for(tmp_path)
    sid = make_agent_session(agents, tmp_path, deny=True)
    detail = client.get(f"/api/agent-sessions/{sid}").json()
    guards = [e for e in detail["events"] if e["kind"] == "guard" and "gate" in e["data"]]
    assert guards and guards[0]["data"]["approved"] is False
    assert "human-in-the-loop" in guards[0]["concepts"]


def test_truncated_line_is_skipped_and_counted(tmp_path):
    client, agents, _ = app_for(tmp_path)
    sid = make_agent_session(agents, tmp_path)
    with (agents / sid / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"kind": "tool_')
    detail = client.get(f"/api/agent-sessions/{sid}").json()
    assert detail["corrupt_lines"] == 1 and detail["events"][-1]["kind"] == "end"


def test_persona_threads(tmp_path):
    client, _, personas = app_for(tmp_path)
    sid, _ = make_persona_session(personas, tmp_path)
    (summary,) = client.get("/api/persona-sessions").json()
    assert summary["id"] == sid and summary["n_personas"] == 2
    assert summary["stop_reason"] == "all_ended" and summary["answered"] == 3
    assert summary["missing"] == 0
    detail = client.get(f"/api/persona-sessions/{sid}").json()
    assert [t["id"] for t in detail["threads"]] == ["a", "b"]
    a = detail["threads"][0]
    assert a["lang"] == "es" and a["ended"] == "max_turns"
    replies = [e for e in a["events"] if e["kind"] == "reply"]
    assert len(replies) == 2 and replies[0]["data"]["record"]["request_id"]
    assert [e["kind"] for e in detail["events"]][0] == "start"
    assert {e["kind"] for e in detail["events"]} <= {"start", "warning", "interrupt", "end"}
    assert (
        detail["load"]["requests"]["answered"] == 3 and detail["run"]["stop_reason"] == "all_ended"
    )
    assert "multi-agent" in all_concepts(a["events"])


@pytest.mark.parametrize("bad", ["..", "a/../b", "/etc", "a//b", "a/b/c", "", "a b"])
def test_bad_session_ids_are_refused(bad):
    with pytest.raises(InvalidRequest):
        check_session_id(bad, max_segments=2)


def test_bad_ids_are_400_on_the_routes(tmp_path):
    client, _, _ = app_for(tmp_path)
    assert client.get("/api/agent-sessions/a/b/c").status_code == 400
    assert client.get("/api/persona-sessions/a b").status_code == 400


def test_unknown_session_is_404(tmp_path):
    client, _, _ = app_for(tmp_path)
    assert client.get("/api/agent-sessions/20990101T0-adhoc").status_code == 404
    assert client.get("/api/persona-sessions/20990101T0").status_code == 404


def test_missing_roots_give_empty_lists(tmp_path):
    client, _, _ = app_for(tmp_path)
    assert client.get("/api/agent-sessions").json() == []
    assert client.get("/api/persona-sessions").json() == []
    concepts = client.get("/api/concepts").json()
    assert len(concepts) == 11 and all(c["examples"] == [] for c in concepts)


def test_concept_examples_link_sessions(tmp_path):
    client, agents, personas = app_for(tmp_path)
    aid = make_agent_session(agents, tmp_path)
    pid, _ = make_persona_session(personas, tmp_path)
    by_id = {c["id"]: c for c in client.get("/api/concepts").json()}
    assert by_id["planning"]["examples"] == [{"source": "agent", "session_id": aid, "n_events": 1}]
    assert by_id["multi-agent"]["examples"][0]["source"] == "persona"
    assert by_id["multi-agent"]["examples"][0]["session_id"] == pid
    assert by_id["mcp"]["examples"] == []
    assert by_id["observability"]["code"]


def test_sessions_are_not_listed_as_runs(tmp_path):
    client, agents, _ = app_for(tmp_path)
    make_agent_session(agents, tmp_path)
    assert client.get("/api/runs").json() == []


# ---- final review fixes ---------------------------------------------------------------------


def test_truncated_multibyte_line_is_skipped(tmp_path):
    client, agents, _ = app_for(tmp_path)
    sid = make_agent_session(agents, tmp_path)
    with (agents / sid / "transcript.jsonl").open("ab") as handle:
        handle.write(b'{"kind": "plan", "text": "\xc3')
    detail = client.get(f"/api/agent-sessions/{sid}")
    assert detail.status_code == 200 and detail.json()["corrupt_lines"] == 1
    assert client.get("/api/agent-sessions").status_code == 200
    assert client.get("/api/concepts").status_code == 200


def test_eval_sessions_are_evaluation_examples(tmp_path):
    client, agents, _ = app_for(tmp_path)
    sid = make_agent_session(agents, tmp_path, eval=True)
    by_id = {c["id"]: c for c in client.get("/api/concepts").json()}
    assert by_id["evaluation"]["examples"] == [
        {"source": "agent", "session_id": sid, "n_events": 1}
    ]
