"""Walkthrough steps from a real agent session (written by the phase 4 loop over a fake backend)."""

import json

from fastapi.testclient import TestClient

from dllm_planners.api.app import create_app
from dllm_planners.api.concepts import CONCEPTS
from dllm_planners.api.sessions import agent_session
from dllm_planners.api.walkthrough import (
    agent_scenario,
    concept_stops,
    mcp_scenario,
    persona_scenario,
)
from dllm_planners.models.fake import FakeTokenizer
from tests.support.sessions import make_agent_session, make_persona_session

GATED_LABELS = [
    "Recibe la tarea",
    "Escribe un plan",
    "Llama a generate",
    "Genera con el dLLM",
    "Llama a generate",
    "Pide aprobación (web)",
    "Genera con el dLLM",
    "Responde",
    "Termina: respondió",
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


def test_trim_guard_is_one_step(tmp_path):
    root = tmp_path / "agent-sessions"
    sid = make_agent_session(root, tmp_path)
    path = root / sid / "transcript.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    end = events.pop()
    trim = {
        "kind": "guard",
        "t": 1.0,
        "trimmed": [
            {"tool": "compare", "reason": "after-generate"},
            {"tool": "budget_status", "reason": "repeat"},
            {"tool": "budget_status", "reason": "repeat"},
            {"tool": "read_results", "reason": "cap"},
        ],
        "malformed_dropped": 1,
    }
    events += [trim, end]
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    sc = agent_scenario(root, sid, tmp_path / "chat", stand=False)
    (step,) = [s for s in sc.steps if s.label_es == "Recorta la respuesta"]
    assert step.node == "tools" and step.ok is True and "guardrails" in step.concepts
    assert step.text == (
        "No corre 4 llamadas: compare (pedida junto con generate, antes de tener sus ids), "
        "budget_status ×2 (repetida), read_results (pasa el límite por respuesta). "
        "Descarta 1 bloque mal formado."
    )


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


def _tokenizer(hf_id, revision, trust):
    return FakeTokenizer()


def _app(tmp_path, config_text=None):
    """The app with a walkthrough config in tmp_path (None: a path that does not exist)."""
    cfg = tmp_path / "walkthrough.yaml"
    if config_text is not None:
        cfg.write_text(config_text, encoding="utf-8")
    return TestClient(
        create_app(tmp_path / "runs", tokenizer_loader=_tokenizer, walkthrough_config=cfg)
    )


def _agent_config(tmp_path):
    root = tmp_path / "agent-sessions"
    sid = make_agent_session(root, tmp_path, gated=True, approve="web")
    chat_dir = tmp_path / "server" / "chat"
    text = (
        "agent:\n"
        f"  sessions_root: {root}\n"
        f"  session: {sid}\n"
        f"  chat_dir: {chat_dir}\n"
        "  stand: true\n"
    )
    return text


def test_route_serves_the_configured_agent_scenario(tmp_path):
    client = _app(tmp_path, _agent_config(tmp_path))
    r = client.get("/api/walkthrough")
    assert r.status_code == 200
    body = r.json()
    assert [s["id"] for s in body["scenarios"]] == ["agent", "personas", "mcp"]
    assert body["scenarios"][0]["steps"] and body["scenarios"][0]["missing"] is None
    assert "walkthrough.yaml" in body["scenarios"][1]["missing"]
    assert "chat_dir" not in body["scenarios"][0]
    assert len(body["concepts"]) == 11


def test_missing_config_file_is_not_an_error(tmp_path):
    r = _app(tmp_path).get("/api/walkthrough")
    assert r.status_code == 200
    scenarios = r.json()["scenarios"]
    assert len(scenarios) == 3
    assert all(s["missing"] and s["steps"] == [] for s in scenarios)


def test_bundle_only_for_request_ids_in_the_scenario(tmp_path):
    client = _app(tmp_path, _agent_config(tmp_path))
    steps = client.get("/api/walkthrough").json()["scenarios"][0]["steps"]
    rid = next(s["request_id"] for s in steps if s["request_id"])
    ok = client.get(f"/api/walkthrough/bundle/agent/{rid}")
    assert ok.status_code == 200 and ok.json()["steps"]
    assert client.get("/api/walkthrough/bundle/agent/ffffffffffff").status_code == 404
    assert client.get(f"/api/walkthrough/bundle/nope/{rid}").status_code in (404, 422)


def test_config_note_reaches_the_source(tmp_path):
    note = "Sesión de reemplazo: no tiene aprobación humana."
    client = _app(tmp_path, _agent_config(tmp_path) + f'  note_es: "{note}"\n')
    scenarios = client.get("/api/walkthrough").json()["scenarios"]
    assert scenarios[0]["source"]["note_es"] == note
    assert scenarios[1]["source"]["note_es"] is None


PERSONA_LABELS = [
    "Arranca la simulación",
    "La persona escribe",
    "Entra a la cola y al batch",
    "El dLLM responde",
    "La persona escribe",
    "Entra a la cola y al batch",
    "El dLLM responde",
    "La persona termina: llegó al máximo de turnos",
]


def persona_case(tmp_path, persona="a", peers=None):
    root = tmp_path / "persona-sessions"
    sid, chat = make_persona_session(root, tmp_path)
    if peers is not None:  # rewrite the first reply of persona a to name its batch peers
        path = root / sid / "personas.jsonl"
        lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        first = next(e for e in lines if e["kind"] == "reply" and e["persona"] == "a")
        first["record"]["batch_peers"] = peers(lines)
        path.write_text("\n".join(json.dumps(e) for e in lines) + "\n", encoding="utf-8")
    return persona_scenario(root, sid, persona, chat, stand=True), sid


def test_persona_thread_steps(tmp_path):
    sc, sid = persona_case(tmp_path)
    assert sc.missing is None
    assert [s.label_es for s in sc.steps] == PERSONA_LABELS
    assert [s.index for s in sc.steps] == list(range(len(sc.steps)))
    replies = [s for s in sc.steps if s.label_es == "El dLLM responde"]
    assert len(replies) == 2 and all(s.request_id for s in replies)
    assert sc.steps[0].text.startswith("2 personas")
    assert sc.source.href == f"/personas/{sid}/a"
    assert sc.id == "personas"


def test_batch_peers_name_other_personas(tmp_path):
    def peers(lines):
        return [
            next(e["request_id"] for e in lines if e["kind"] == "posted" and e["persona"] == "b")
        ]

    sc, _ = persona_case(tmp_path, peers=peers)
    posted = [s for s in sc.steps if s.label_es == "Entra a la cola y al batch"]
    assert posted[0].batch.size == 2 and posted[0].batch.peers == ["b"]
    assert posted[1].batch.size == 1 and posted[1].batch.peers == []


def test_unknown_persona_is_missing(tmp_path):
    sc, _ = persona_case(tmp_path, persona="nadie")
    assert sc.steps == [] and "nadie" in sc.missing


def mcp_case(tmp_path, with_result=True, extra=()):
    calls = tmp_path / "calls.jsonl"
    lines = [
        {"budget_reset": "2026-12-05T14:59:29+0000", "reason": "x"},
        {"tool": "budget_status", "input": {}, "duration_s": 0.1, "output": {"generations": {}}},
        {
            "tool": "generate",
            "input": {"prompt": "hola"},
            "duration_s": 2.0,
            "output": {"model": "fast-dllm-v2-1.5b", "request_id": "r1", "text": "Hola"},
        },
        {"tool": "_reconcile", "input": {}, "output": {}},
        *extra,
    ]
    calls.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    result = tmp_path / "result.json"
    if with_result:
        result.write_text(
            json.dumps({"result": "Listo", "num_turns": 8, "total_cost_usd": 0.19015}),
            encoding="utf-8",
        )
    return mcp_scenario(calls, result, tmp_path / "chat", "Tarea", "Nota de la tarea", stand=True)


def test_mcp_steps_from_the_claude_log(tmp_path):
    s = mcp_case(tmp_path)
    assert [x.label_es for x in s.steps] == [
        "Recibe la tarea",
        "Llama a budget_status por MCP",
        "Resultado de budget_status",
        "Llama a generate por MCP",
        "Genera con el dLLM",
        "Responde",
        "Fin",
    ]
    assert s.steps[4].request_id == "r1"
    assert s.steps[-1].text == "8 turnos · 0.19 USD"
    assert "sin marcas de tiempo" in s.source.note_es and "Nota de la tarea" in s.source.note_es
    assert s.source.recorded_at == "2026-12-05T14:59:29+0000"
    assert "fast-dllm-v2-1.5b" in s.source.models
    assert s.missing is None


def test_mcp_missing_result_file(tmp_path):
    s = mcp_case(tmp_path, with_result=False)
    assert s.steps[-1].label_es == "Genera con el dLLM"
    assert s.missing is None


def test_mcp_errors_are_not_ok_and_merge(tmp_path):
    bad = {"tool": "generate", "input": {}, "duration_s": 0.1, "error": "budget"}
    s = mcp_case(tmp_path, extra=[bad, bad])
    errs = [x for x in s.steps if not x.ok]
    assert any(x.count == 2 for x in errs)


def test_mcp_concept_has_stops(tmp_path):
    stops = {c.id: c.stops for c in concept_stops([mcp_case(tmp_path)])}
    assert stops["mcp"]


def test_generation_flag_marks_only_the_reveal_steps(tmp_path):
    agent = scenario(tmp_path / "a", approve="web")
    assert [s.label_es for s in agent.steps if s.generation] == ["Genera con el dLLM"] * 2
    sc, _ = persona_case(tmp_path / "p")
    assert [s.label_es for s in sc.steps if s.generation] == ["El dLLM responde"] * 2
    posted = [s for s in sc.steps if s.label_es == "Entra a la cola y al batch"]
    assert posted and all(s.request_id and not s.generation for s in posted)
    mcp = mcp_case(tmp_path)
    assert [s.label_es for s in mcp.steps if s.generation] == ["Genera con el dLLM"]


def test_agent_pill_and_blurb_claim_approval_only_with_a_human_gate(tmp_path):
    web = scenario(tmp_path / "web", approve="web")
    assert web.pill_es == "Agente con aprobación" and "aprobación humana" in web.blurb_es
    for i, approve in enumerate(["yes-flag", None]):
        sc = scenario(tmp_path / str(i), approve=approve)
        assert sc.pill_es == "Agente con herramientas"
        assert "aprobación" not in sc.blurb_es
    root = tmp_path / "plain"
    sid = make_agent_session(root, tmp_path / "plain-srv")  # --yes, no gate event
    sc = agent_scenario(root, sid, tmp_path / "chat", stand=False)
    assert sc.pill_es == "Agente con herramientas" and "aprobación" not in sc.blurb_es


def test_other_pills_and_personas_blurb(tmp_path):
    sc, _ = persona_case(tmp_path / "p")
    assert sc.pill_es == "Chat con personas" and "modelos chicos" not in sc.blurb_es
    assert mcp_case(tmp_path).pill_es == "Claude por MCP"


def test_graded_end_is_spanish(tmp_path):
    root = tmp_path / "agent-sessions"
    sid = make_agent_session(root, tmp_path, eval=True)
    detail = agent_session(root, sid)
    sc = agent_scenario(root, sid, tmp_path / "chat", stand=False)
    verdict = "pasó" if detail.grade.get("passed") else "no pasó"
    assert sc.steps[-1].label_es == f"Termina: respondió · evaluación: {verdict}"
    assert sc.steps[-1].node == "evaluation"


def test_plan_text_is_not_repeated_in_the_next_call(tmp_path):
    sc = scenario(tmp_path, approve="web")
    plan, call = sc.steps[1], sc.steps[2]
    assert plan.label_es == "Escribe un plan" and plan.text
    assert call.label_es == "Llama a generate" and call.text is None


def test_many_tools_are_counted_in_the_label(tmp_path):
    root = tmp_path / "agent-sessions"
    sid = make_agent_session(root, tmp_path)
    path = root / sid / "transcript.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    out = next(e for e in events if e["kind"] == "model_output" and e["tool_calls"])
    names = ["list_planners", "generate", "compare", "read_results", "generate"]
    out["tool_calls"] = [{"name": n, "arguments": {}} for n in names]
    out["text"] = ""
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    sc = agent_scenario(root, sid, tmp_path / "chat", stand=False)
    step = next(s for s in sc.steps if s.label_es.startswith("Llama a"))
    assert step.label_es == "Llama a 4 herramientas"
    assert step.text == "list_planners, generate, compare, read_results, generate"


def test_config_with_a_missing_key_reports_the_scenario(tmp_path):
    r = _app(tmp_path, "agent:\n  sessions_root: runs/x\n").get("/api/walkthrough")
    assert r.status_code == 200
    agent = r.json()["scenarios"][0]
    assert agent["steps"] == [] and agent["missing"].startswith("No se pudo leer: KeyError")
    assert agent["pill_es"] == "Agente con herramientas"


def test_config_with_a_yaml_error_is_not_a_500(tmp_path):
    r = _app(tmp_path, "agent: [unclosed\n  : :\n").get("/api/walkthrough")
    assert r.status_code == 200
    assert all(s["missing"] and s["steps"] == [] for s in r.json()["scenarios"])
