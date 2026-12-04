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


def test_persona_failures_are_served_when_written(tmp_path):
    import json

    client, _, personas = app_for(tmp_path)
    sid, _ = make_persona_session(personas, tmp_path)
    (summary,) = client.get("/api/persona-sessions").json()
    assert summary["flagged"] is None and summary["scored"] is None
    assert client.get(f"/api/persona-sessions/{sid}").json()["failures"] is None
    failures = {"counts": {"flagged": 1, "scored": 3}, "replies": {"r": {"flags": []}}}
    (personas / sid / "failures.json").write_text(json.dumps(failures), encoding="utf-8")
    (summary,) = client.get("/api/persona-sessions").json()
    assert (summary["flagged"], summary["scored"]) == (1, 3)
    assert client.get(f"/api/persona-sessions/{sid}").json()["failures"] == failures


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


def test_a_session_symlinked_from_outside_the_root_is_not_listed(tmp_path):
    """The detail refuses a session whose real path is outside the sessions root (404), so the
    list must not offer it either (deferred minor of PR #35)."""
    client, agents, personas = app_for(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    sid = make_agent_session(elsewhere, tmp_path)
    agents.mkdir(parents=True)
    (agents / "20990101T000000Z-adhoc").symlink_to(elsewhere / sid, target_is_directory=True)
    psid, _ = make_persona_session(tmp_path / "elsewhere-p", tmp_path)
    personas.mkdir(parents=True)
    (personas / "20990101T000000Z").symlink_to(tmp_path / "elsewhere-p" / psid)
    assert client.get("/api/agent-sessions").json() == []
    assert client.get("/api/persona-sessions").json() == []


def test_a_malformed_grade_row_does_not_break_the_list(tmp_path):
    """One bad row in grades.json (here `passed` is not a bool) used to give 500 for the whole
    agent list (deferred minor of PR #35): it now reads as ungraded."""
    import json

    client, agents, _ = app_for(tmp_path)
    sid = make_agent_session(agents, tmp_path, eval=True)
    grades_path = agents / sid.split("/")[0] / "grades.json"
    grades = json.loads(grades_path.read_text())
    grades[0]["passed"] = "yes"
    grades_path.write_text(json.dumps(grades))
    resp = client.get("/api/agent-sessions")
    assert resp.status_code == 200 and resp.json()[0]["passed"] is None
    assert client.get(f"/api/agent-sessions/{sid}").status_code == 200


def test_malformed_end_counters_do_not_break_the_list(tmp_path):
    client, agents, _ = app_for(tmp_path)
    sid = make_agent_session(agents, tmp_path)
    path = agents / sid / "transcript.jsonl"
    with path.open("a") as f:
        f.write('{"kind": "end", "stop_reason": 3, "turns": "many", "generations": null}\n')
    resp = client.get("/api/agent-sessions")
    assert resp.status_code == 200
    assert resp.json()[0]["turns"] is None and resp.json()[0]["stop_reason"] is None


def test_summaries_say_which_models_ran_and_why_a_run_failed(tmp_path):
    import json

    client, agents, personas = app_for(tmp_path)
    sid, _ = make_persona_session(personas, tmp_path)
    (summary,) = client.get("/api/persona-sessions").json()
    assert summary["server_model"] == "fast-dllm-v2-1.5b" and summary["stub"] is False
    assert summary["persona_model"] == "ScriptedChatModel"
    assert summary["warnings"] == []
    bad = personas / "20991231T000000Z"
    bad.mkdir()
    (bad / "personas.jsonl").write_text(
        json.dumps({"kind": "warning", "message": "invalid decode settings: got 48"})
        + "\n"
        + json.dumps({"kind": "end", "stop_reason": "invalid_settings", "rounds": 0})
        + "\n",
        encoding="utf-8",
    )
    first = client.get("/api/persona-sessions").json()[0]
    assert first["id"] == "20991231T000000Z"
    assert first["warnings"] == ["invalid decode settings: got 48"]
    make_agent_session(agents, tmp_path)
    (agent,) = client.get("/api/agent-sessions").json()
    assert agent["model"] == "ScriptedChatModel"
