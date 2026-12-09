"""Walkthrough steps from a real agent session (written by the phase 4 loop over a fake backend)."""

import json

from dllm_planners.api.concepts import CONCEPTS
from dllm_planners.api.walkthrough import agent_scenario, concept_stops
from tests.support.sessions import make_agent_session

GATED_LABELS = [
    "Recibe la tarea",
    "Escribe un plan",
    "Llama a generate",
    "Genera con el dLLM",
    "Llama a generate",
    "Pide aprobación (web)",
    "Genera con el dLLM",
    "Responde",
    "Termina: answered",
]


def scenario(tmp_path, **kwargs):
    root = tmp_path / "agent-sessions"
    sid = make_agent_session(root, tmp_path, gated=True, **kwargs)
    return agent_scenario(root, sid, tmp_path / "chat", stand=True)


def test_agent_steps_follow_the_transcript(tmp_path):
    sc = scenario(tmp_path, approve="web")
    assert [s.label_es for s in sc.steps] == GATED_LABELS
    assert [s.index for s in sc.steps] == list(range(len(GATED_LABELS)))
    gate = sc.steps[5]
    assert gate.edge == ("tools", "human") and gate.ok is True
    assert "human-in-the-loop" in gate.concepts
    gens = [s for s in sc.steps if s.label_es == "Genera con el dLLM"]
    assert len(gens) == 2 and all(s.request_id for s in gens)
    assert "observability" in gens[0].concepts
    assert sc.source.href == f"/agents/{sc.source.session_id}" and sc.missing is None


def test_denied_gate_is_not_ok(tmp_path):
    sc = scenario(tmp_path, approve="web", approved=False)
    gate = next(s for s in sc.steps if s.label_es == "Pide aprobación (web)")
    assert gate.ok is False
    after = sc.steps[gate.index + 1]
    assert after.label_es == "Error en generate" and after.ok is False


def test_yes_flag_shows_no_human(tmp_path):
    sc = scenario(tmp_path, approve="yes-flag")
    assert any(s.label_es == "Aprobado por --yes (sin humano)" for s in sc.steps)
    assert not any(s.node == "human" or "human" in (s.edge or ()) for s in sc.steps)


def test_repeated_errors_merge_with_count(tmp_path):
    root = tmp_path / "agent-sessions"
    sid = make_agent_session(root, tmp_path)
    path = root / sid / "transcript.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    end = events.pop()
    error = {"kind": "tool_result", "t": 1.0, "tool": "compare", "result": {"error": "boom"}}
    events += [error] * 5 + [end]
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    sc = agent_scenario(root, sid, tmp_path / "chat", stand=False)
    errors = [s for s in sc.steps if s.label_es == "Error en compare"]
    assert len(errors) == 1 and errors[0].count == 5 and errors[0].ok is False
    assert [s.index for s in sc.steps] == list(range(len(sc.steps)))


def test_missing_session_is_reported_not_raised(tmp_path):
    sc = agent_scenario(tmp_path / "nope", "20990101T000000000000Z-ghost", tmp_path, stand=True)
    assert sc.steps == [] and "20990101T000000000000Z-ghost" in sc.missing
    root = tmp_path / "agent-sessions"
    root.mkdir()
    sc = agent_scenario(root, "20990101T000000000000Z-ghost", tmp_path, stand=True)
    assert sc.steps == [] and "20990101T000000000000Z-ghost" in sc.missing


def test_long_text_is_clipped(tmp_path):
    root = tmp_path / "agent-sessions"
    sid = make_agent_session(root, tmp_path)
    path = root / sid / "transcript.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    events[-1]["answer"] = "a" * 1000
    for e in events:
        if e["kind"] == "model_output" and not e["tool_calls"]:
            e["text"] = "a" * 1000
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    sc = agent_scenario(root, sid, tmp_path / "chat", stand=False)
    answer = next(s for s in sc.steps if s.label_es == "Responde")
    assert len(answer.text) == 281 and answer.text.endswith("…") and answer.truncated is True


def test_concept_stops_point_at_steps(tmp_path):
    sc = scenario(tmp_path, approve="web")
    stops = concept_stops([sc])
    assert [c.id for c in stops] == [c.id for c in CONCEPTS] and len(stops) == 11
    by_id = {c.id: c for c in stops}
    assert [(s.scenario, s.step) for s in by_id["planning"].stops] == [("agent", 1)]
    assert by_id["mcp"].stops == []
