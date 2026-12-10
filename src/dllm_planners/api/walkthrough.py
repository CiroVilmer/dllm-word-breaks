"""Walkthrough of the "Cómo funciona" page: recorded sessions turned into ordered steps over the
system diagram (spec: vault/10-research/investigations/2026-12-09-how-it-works-page.md).

Read-only and recorded data only: a step exists because an event of the session exists, never
because the flow "should" have one. Domain logic (event to step, concepts) lives here; the web
only orders, labels and draws."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import APIRouter
from pydantic import BaseModel, Field

from dllm_planners.api.chat_store import bundle
from dllm_planners.api.concepts import CONCEPTS
from dllm_planners.api.errors import NotFound
from dllm_planners.api.models import SampleBundle
from dllm_planners.api.routes import BAD_REQUEST, NOT_FOUND, _errors
from dllm_planners.api.sessions import SessionEvent, agent_session, persona_session
from dllm_planners.api.tokenizers import TokenizerCache
from dllm_planners.serving.store import ServerStore
from dllm_planners.trace.manifest import ROOT

NodeId = Literal[
    "persona",
    "agent",
    "claude",
    "mcp_server",
    "tools",
    "human",
    "chat_server",
    "dllm",
    "traces",
    "evaluation",
]
ScenarioId = Literal["agent", "personas", "mcp"]

CLIP_LIMIT = 280
_ORDER = {c.id: i for i, c in enumerate(CONCEPTS)}
# A model reply that calls more distinct tools than this gets a count as its label.
MAX_NAMED_TOOLS = 3

# Stop and end reasons written by the agent loop (agents/loop.py), the persona orchestrator and
# the personas (agents/orchestrator.py, agents/personas.py), in Spanish; an unknown one is shown
# as recorded.
REASONS_ES = {
    "answered": "respondió",
    "max_turns": "llegó al máximo de turnos",
    "max_agent_tokens": "llegó al máximo de tokens del agente",
    "max_prompt_tokens": "llegó al máximo de tokens del prompt",
    "interrupted": "se interrumpió",
    "all_ended": "terminaron todas las personas",
    "max_rounds": "llegó al máximo de rondas",
    "max_turns_total": "llegó al máximo de turnos en total",
    "persona_token_limit": "llegó al máximo de tokens de las personas",
    "max_wall_s": "llegó al tiempo máximo",
    "ended": "dio por terminada la conversación",
    "prompt_limit": "llegó al límite del prompt",
    "error": "error",
}


def reason_es(reason: Any) -> str:
    """A recorded stop reason in Spanish (the raw value when it is not a known one)."""
    return REASONS_ES.get(reason, str(reason)) if isinstance(reason, str) else str(reason)


class StepBatch(BaseModel):
    size: int
    peers: list[str]


class WalkStep(BaseModel):
    index: int
    actor: NodeId
    node: NodeId
    edge: tuple[NodeId, NodeId] | None
    label_es: str
    text: str | None
    truncated: bool
    concepts: list[str]
    request_id: str | None
    # True only on the steps whose recorded reply the page reveals token by token (the dLLM's
    # generation); `request_id` alone also marks steps that only link to a request.
    generation: bool = False
    ok: bool
    count: int = 1
    batch: StepBatch | None = None
    source_index: int | None


class ScenarioSource(BaseModel):
    kind: ScenarioId
    session_id: str | None
    href: str | None
    recorded_at: str | None
    models: list[str]
    note_es: str | None


class Scenario(BaseModel):
    id: ScenarioId
    title_es: str
    pill_es: str
    blurb_es: str
    source: ScenarioSource
    steps: list[WalkStep]
    missing: str | None
    stand: bool
    chat_dir: Path = Field(exclude=True)


class ConceptStop(BaseModel):
    scenario: ScenarioId
    step: int


class ConceptStops(BaseModel):
    id: str
    name_es: str
    definition_es: str
    stops: list[ConceptStop]


class Walkthrough(BaseModel):
    scenarios: list[Scenario]
    concepts: list[ConceptStops]


def clip(text: str | None, limit: int = CLIP_LIMIT) -> tuple[str | None, bool]:
    """`text` cut to `limit` characters plus an ellipsis, and whether it was cut."""
    if text is None or len(text) <= limit:
        return text, False
    return text[:limit] + "…", True


def _sorted_concepts(ids: Any) -> list[str]:
    return sorted({i for i in ids if i in _ORDER}, key=_ORDER.__getitem__)


def _step(
    node: str,
    label: str,
    event: SessionEvent,
    *,
    edge: tuple[str, str] | None = None,
    actor: str | None = None,
    text: str | None = None,
    ok: bool = True,
    concepts: Any = None,
    request_id: str | None = None,
    generation: bool = False,
) -> WalkStep:
    shown, truncated = clip(text)
    return WalkStep(
        index=0,
        actor=actor or (edge[0] if edge else node),
        node=edge[1] if edge else node,
        edge=edge,
        label_es=label,
        text=shown,
        truncated=truncated,
        concepts=_sorted_concepts(event.concepts if concepts is None else concepts),
        request_id=request_id,
        generation=generation,
        ok=ok,
        source_index=event.index,
    )


def merge_repeats(steps: list[WalkStep]) -> list[WalkStep]:
    """Identical consecutive failed steps become one step with `count`; indexes are renumbered."""
    merged: list[WalkStep] = []
    for step in steps:
        last = merged[-1] if merged else None
        if (
            last is not None
            and not step.ok
            and not last.ok
            and (last.label_es, last.text, last.node, last.edge, last.request_id)
            == (step.label_es, step.text, step.node, step.edge, step.request_id)
        ):
            last.count += step.count
        else:
            merged.append(step.model_copy())
    for i, step in enumerate(merged):
        step.index = i
    return merged


def _error_of(data: dict) -> str | None:
    result = data.get("result")
    error = result.get("error") if isinstance(result, dict) else None
    if isinstance(error, str):
        return error
    malformed = data.get("malformed")
    return str(malformed) if malformed else None


_TRIM_REASONS_ES = {
    "after-generate": "pedida junto con generate, antes de tener sus ids",
    "repeat": "repetida",
    "cap": "pasa el límite por respuesta",
}


def _trim_text(data: dict) -> str:
    """One line for a reply the loop trimmed (`agents.loop.trim_calls`): which calls did not run
    and why, repeats of the same tool and reason counted."""
    groups: dict[tuple[str, str], int] = {}
    for item in data["trimmed"]:
        if isinstance(item, dict):
            key = (str(item.get("tool")), str(item.get("reason")))
            groups[key] = groups.get(key, 0) + 1
    parts = [
        f"{tool}{f' ×{n}' if n > 1 else ''} ({_TRIM_REASONS_ES.get(reason, reason)})"
        for (tool, reason), n in groups.items()
    ]
    total = sum(groups.values())
    text = f"No corre {total} llamada{'s' if total != 1 else ''}: " + ", ".join(parts) + "."
    dropped = data.get("malformed_dropped")
    if isinstance(dropped, int) and dropped > 0:
        text += f" Descarta {dropped} bloque{'s' if dropped != 1 else ''} mal formado"
        text += "s." if dropped != 1 else "."
    return text


def _guard_step(event: SessionEvent, approve: str | None) -> WalkStep | None:
    data = event.data
    if "gate" in data:
        approved = data.get("approved") is True
        if approve in ("web", "cli"):
            how = "web" if approve == "web" else "terminal"
            return _step(
                "human",
                f"Pide aprobación ({how})",
                event,
                edge=("tools", "human"),
                ok=approved,
                text=f"Generación n.º {data.get('number')}: "
                + ("aprobada" if approved else "rechazada"),
            )
        # No human is shown unless the session recorded one asking (web or cli).
        rest = [c for c in event.concepts if c != "human-in-the-loop"]
        if approve == "yes-flag":
            return _step("tools", "Aprobado por --yes (sin humano)", event, concepts=["guardrails"])
        return _step(
            "tools", "Control de generaciones (sin canal de aprobación registrado)", event,
            ok=approved, concepts=rest,
        )  # fmt: skip
    if isinstance(data.get("trimmed"), list):
        return _step("tools", "Recorta la respuesta", event, text=_trim_text(data))
    if "stop_reason" in data:
        reason = data["stop_reason"]
        return _step("agent", f"Límite: {reason_es(reason)}", event, ok=False, text=str(reason))
    return None


def _tool_result_step(event: SessionEvent) -> WalkStep:
    data = event.data
    tool = data.get("tool") or "llamada mal formada"
    error = _error_of(data)
    result = data.get("result") if isinstance(data.get("result"), dict) else {}
    request_id = result.get("request_id")
    if error is None and tool == "generate" and isinstance(request_id, str):
        return _step(
            "dllm",
            "Genera con el dLLM",
            event,
            edge=("tools", "dllm"),
            text=result.get("text") if isinstance(result.get("text"), str) else None,
            concepts=[*event.concepts, "observability"],
            request_id=request_id,
            generation=True,
        )
    if error is not None:
        return _step(
            "agent", f"Error en {tool}", event, edge=("tools", "agent"), ok=False, text=error
        )
    body = result.get("text") if isinstance(result.get("text"), str) else None
    return _step("agent", f"Resultado de {tool}", event, edge=("tools", "agent"), text=body)


def _models(detail: Any) -> list[str]:
    names: list[str] = []
    start = detail.start or {}
    model = start.get("model")
    found = [model.get("model_key")] if isinstance(model, dict) else []
    for event in detail.events:
        result = event.data.get("result")
        if event.kind == "tool_result" and isinstance(result, dict):
            found.append(result.get("model"))
    for name in found:
        if isinstance(name, str) and name not in names:
            names.append(name)
    return names


def _recorded_at(events: list[SessionEvent]) -> str | None:
    t = events[0].t if events else None
    return datetime.fromtimestamp(t, UTC).isoformat(timespec="seconds") if t else None


def has_human_gate(detail: Any) -> bool:
    """Whether the session recorded a human being asked: an approval channel (web or cli) in the
    start event and at least one `guard` event with a `gate`."""
    approve = (detail.start or {}).get("approve")
    return approve in ("web", "cli") and any(
        e.kind == "guard" and "gate" in e.data for e in detail.events
    )


def _calls_step(event: SessionEvent) -> WalkStep:
    """A model reply with tool calls. More than `MAX_NAMED_TOOLS` distinct tools: the label
    counts them and the text lists every call (after the reply's own text, if any)."""
    data = event.data
    names = [str(c.get("name")) if isinstance(c, dict) else "?" for c in data["tool_calls"]]
    distinct = list(dict.fromkeys(names))
    text = data.get("text") or None
    if len(distinct) > MAX_NAMED_TOOLS:
        label = f"Llama a {len(distinct)} herramientas"
        listed = ", ".join(names)
        text = f"{text}\n\n{listed}" if text else listed
    else:
        label = f"Llama a {', '.join(names)}"
    return _step(
        "tools", label, event, edge=("agent", "tools"), ok=not data.get("malformed"), text=text
    )


def _drop_plan_text(step: WalkStep, plan: Any) -> None:
    """The plan is the text of the reply just before it: once the plan step shows it, the reply
    keeps only what is not the plan (the call list of a many-tools label, or nothing)."""
    if not isinstance(plan, str) or not plan:
        return
    shown, _ = clip(plan)
    if step.text == shown:
        step.text, step.truncated = None, False
    elif step.text and step.text.startswith(plan + "\n\n"):
        step.text, step.truncated = clip(step.text[len(plan) + 2 :])


def _agent_steps(detail: Any) -> list[WalkStep]:
    approve = (detail.start or {}).get("approve")
    graded = detail.grade is not None
    steps: list[WalkStep] = []
    for event in detail.events:
        data, kind = event.data, event.kind
        step: WalkStep | None = None
        if kind == "start":
            step = _step("agent", "Recibe la tarea", event, text=data.get("task"))
        elif kind == "plan":
            step = _step("agent", "Escribe un plan", event, text=data.get("text"))
            # The loop records the plan right after the reply that holds it; it reads first.
            if steps and steps[-1].label_es.startswith(("Llama a", "Responde")):
                _drop_plan_text(steps[-1], data.get("text"))
                steps.insert(len(steps) - 1, step)
                step = None
        elif kind == "model_output":
            if data.get("tool_calls"):
                step = _calls_step(event)
            else:
                step = _step("agent", "Responde", event, text=data.get("text"))
        elif kind == "guard":
            step = _guard_step(event, approve)
        elif kind == "tool_result":
            step = _tool_result_step(event)
        elif kind == "end":
            label = f"Termina: {reason_es(data.get('stop_reason'))}"
            ok = True
            if graded:
                ok = bool(detail.grade.get("passed"))
                label += " · evaluación: " + ("pasó" if ok else "no pasó")
            step = _step(
                "evaluation" if graded else "agent",
                label,
                event,
                actor="agent",
                text=data.get("answer"),
                ok=ok,
                concepts=[*event.concepts, *(["evaluation"] if graded else [])],
            )
        if step is not None:
            steps.append(step)
    return merge_repeats(steps)


# Copy that claims a human approval only when the session recorded one (`has_human_gate`).
_AGENT_PILL = "Agente con herramientas"
_AGENT_BLURB = "Un agente local llama a nuestras herramientas y responde con lo que midió."
_AGENT_GATED_PILL = "Agente con aprobación"
_AGENT_GATED_BLURB = (
    "Un agente local llama a nuestras herramientas, pide aprobación humana para generar con el "
    "dLLM y responde con lo que midió."
)


def agent_scenario(root: Path, session_id: str, chat_dir: Path, *, stand: bool) -> Scenario:
    """The agent scenario: one recorded agent session as steps. A missing session (or root)
    gives no steps and a `missing` text, never an exception."""
    title = _PLACEHOLDERS["agent"][0]
    try:
        detail = agent_session(Path(root), session_id)
    except NotFound:
        return Scenario(
            id="agent",
            title_es=title,
            pill_es=_AGENT_PILL,
            blurb_es=_AGENT_BLURB,
            source=ScenarioSource(
                kind="agent", session_id=session_id, href=None, recorded_at=None,
                models=[], note_es=None,
            ),
            steps=[],
            missing=f"No se encontró la sesión {session_id} en {root}",
            stand=stand,
            chat_dir=chat_dir,
        )  # fmt: skip
    gated = has_human_gate(detail)
    return Scenario(
        id="agent",
        title_es=title,
        pill_es=_AGENT_GATED_PILL if gated else _AGENT_PILL,
        blurb_es=_AGENT_GATED_BLURB if gated else _AGENT_BLURB,
        source=ScenarioSource(
            kind="agent",
            session_id=session_id,
            href=f"/agents/{session_id}",
            recorded_at=_recorded_at(detail.events),
            models=_models(detail),
            note_es=None,
        ),
        steps=_agent_steps(detail),
        missing=None,
        stand=stand,
        chat_dir=chat_dir,
    )


_PERSONAS_TITLE = "Personas simuladas conversando con el dLLM"
_PERSONAS_PILL = "Chat con personas"
_PERSONAS_BLURB = "Usuarios simulados por un modelo local conversan con el servidor de chat."


def _persona_models(detail: Any) -> list[str]:
    start = next((e for e in detail.events if e.kind == "start"), None)
    info = start.data.get("info") if start else None
    persona_model = (detail.run or {}).get("persona_model")
    found = [
        persona_model.get("model_key") if isinstance(persona_model, dict) else None,
        info.get("model_key") if isinstance(info, dict) else None,
    ]
    return list(dict.fromkeys(n for n in found if isinstance(n, str)))


def _persona_steps(detail: Any, persona: str, thread: Any) -> list[WalkStep]:
    owner = {  # request id -> persona id, from every thread's `posted` events
        e.data["request_id"]: t.id
        for t in detail.threads
        for e in t.events
        if e.kind == "posted" and isinstance(e.data.get("request_id"), str)
    }
    records = {
        e.data["request_id"]: e.data.get("record")
        for e in thread.events
        if e.kind == "reply" and isinstance(e.data.get("request_id"), str)
    }
    steps: list[WalkStep] = []
    for event in detail.events:
        if event.kind == "start":
            n = len(event.data.get("personas") or [])
            model = (event.data.get("info") or {}).get("model_key")
            steps.append(
                _step("chat_server", "Arranca la simulación", event,
                      text=f"{n} personas" + (f", {model}" if model else ""))
            )  # fmt: skip
    for event in thread.events:
        data, kind = event.data, event.kind
        rid = data.get("request_id") if isinstance(data.get("request_id"), str) else None
        if kind == "message":
            steps.append(
                _step("chat_server", "La persona escribe", event,
                      edge=("persona", "chat_server"), text=data.get("text"))
            )  # fmt: skip
        elif kind == "posted":
            step = _step(
                "dllm", "Entra a la cola y al batch", event,
                edge=("chat_server", "dllm"), request_id=rid,
            )  # fmt: skip
            record = records.get(rid)
            peers = record.get("batch_peers") if isinstance(record, dict) else None
            if isinstance(peers, list):
                others = [p for p in dict.fromkeys(peers) if p != rid]
                names = [owner[p] for p in others if p in owner]
                step.batch = StepBatch(size=len(others) + 1, peers=names)
            steps.append(step)
        elif kind == "reply":
            record = data.get("record")
            status = record.get("status") if isinstance(record, dict) else None
            steps.append(
                _step("persona", "El dLLM responde", event,
                      edge=("dllm", "persona"), text=data.get("text"),
                      ok=status in (None, "ok"), request_id=rid, generation=rid is not None)
            )  # fmt: skip
        elif kind == "persona_end":
            steps.append(
                _step("persona", f"La persona termina: {reason_es(data.get('reason'))}", event)
            )  # fmt: skip
    for i, step in enumerate(steps):
        step.index = i
    return steps


def persona_scenario(
    root: Path, session_id: str, persona: str, chat_dir: Path, *, stand: bool
) -> Scenario:
    """The persona scenario: one persona's thread of a recorded simulated-users session. A missing
    session or persona gives no steps and a `missing` text, never an exception."""

    def scenario(source: ScenarioSource, steps: list[WalkStep], missing: str | None) -> Scenario:
        return Scenario(
            id="personas", title_es=_PERSONAS_TITLE, pill_es=_PERSONAS_PILL,
            blurb_es=_PERSONAS_BLURB, source=source,
            steps=steps, missing=missing, stand=stand, chat_dir=chat_dir,
        )  # fmt: skip

    blank = ScenarioSource(
        kind="personas", session_id=session_id, href=None, recorded_at=None, models=[], note_es=None
    )
    try:
        detail = persona_session(Path(root), session_id)
    except NotFound:
        return scenario(blank, [], f"No se encontró la sesión {session_id} en {root}")
    thread = next((t for t in detail.threads if t.id == persona and t.events), None)
    if thread is None:
        return scenario(blank, [], f"La sesión {session_id} no tiene la persona {persona}")
    source = ScenarioSource(
        kind="personas",
        session_id=session_id,
        href=f"/personas/{session_id}/{persona}",
        recorded_at=_recorded_at(detail.events or thread.events),
        models=_persona_models(detail),
        note_es=None,
    )
    return scenario(source, _persona_steps(detail, persona, thread), None)


_MCP_TITLE = "Claude usando nuestras herramientas por MCP"
_MCP_PILL = "Claude por MCP"
_MCP_BLURB = "Claude Code llama a las herramientas del servidor MCP y compara lo medido."
_MCP_NOTE = (
    "El registro de llamadas es sin marcas de tiempo: los pasos van en el orden del archivo."
)


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _mcp_step(
    label: str,
    edge: tuple[str, str],
    source_index: int,
    *,
    text: str | None = None,
    ok: bool = True,
    concepts: Any = (),
    request_id: str | None = None,
    generation: bool = False,
) -> WalkStep:
    shown, truncated = clip(text)
    return WalkStep(
        index=0, actor=edge[0], node=edge[1], edge=edge, label_es=label, text=shown,
        truncated=truncated, concepts=_sorted_concepts(concepts), request_id=request_id,
        generation=generation, ok=ok, source_index=source_index,
    )  # fmt: skip


def _read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def mcp_scenario(
    calls: Path,
    result: Path,
    chat_dir: Path,
    task_es: str,
    task_note_es: str,
    *,
    stand: bool,
) -> Scenario:
    """The MCP scenario: Claude Code's recorded tool-call log (ToolBox format) as steps, then the
    final answer from the `claude -p` JSON result when it exists. Budget and reconcile lines are
    skipped. A missing log gives no steps and a `missing` text; a missing result only drops the
    last two steps."""
    models: list[str] = []
    recorded_at: str | None = None
    steps: list[WalkStep] = []
    note = f"{_MCP_NOTE} {task_note_es.strip()}".strip()

    def scenario(missing: str | None) -> Scenario:
        source = ScenarioSource(
            kind="mcp", session_id=None, href=None, recorded_at=recorded_at, models=models,
            note_es=note,
        )  # fmt: skip
        return Scenario(
            id="mcp", title_es=_MCP_TITLE, pill_es=_MCP_PILL, blurb_es=_MCP_BLURB, source=source,
            steps=merge_repeats(steps), missing=missing, stand=stand, chat_dir=chat_dir,
        )  # fmt: skip

    try:
        lines = Path(calls).read_text(encoding="utf-8").splitlines()
    except OSError:
        return scenario(f"No se encontró el registro de llamadas {calls}")
    steps.append(
        _mcp_step("Recibe la tarea", ("claude", "claude"), 0, text=task_es, concepts=["agent-loop"])
    )
    steps[0].edge = None
    for i, line in enumerate(lines):
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        if "budget_reset" in entry:
            if recorded_at is None and isinstance(entry["budget_reset"], str):
                recorded_at = entry["budget_reset"]
            continue
        tool = entry.get("tool")
        if not isinstance(tool, str) or tool == "_reconcile":
            continue
        call = ("claude", "mcp_server")
        if "error" in entry:
            steps.append(
                _mcp_step(f"Llama a {tool} por MCP", call, i, text=str(entry["error"]),
                          ok=False, concepts=["mcp", "tool"])
            )  # fmt: skip
            continue
        out = entry.get("output")
        steps.append(
            _mcp_step(f"Llama a {tool} por MCP", call, i, text=_json_text(entry.get("input")),
                      concepts=["mcp", "tool"])
        )  # fmt: skip
        if tool == "generate" and isinstance(out, dict):
            model = out.get("model")
            if isinstance(model, str) and model not in models:
                models.append(model)
            rid = out.get("request_id")
            steps.append(
                _mcp_step("Genera con el dLLM", ("tools", "dllm"), i, text=out.get("text"),
                          concepts=["tool", "observability"],
                          request_id=rid if isinstance(rid, str) else None,
                          generation=isinstance(rid, str))
            )  # fmt: skip
        else:
            steps.append(
                _mcp_step(f"Resultado de {tool}", ("tools", "claude"), i,
                          text=_json_text(out), concepts=["tool"])
            )  # fmt: skip
    final = _read_json(result)
    if isinstance(final, dict):
        key = len(lines)
        if isinstance(final.get("result"), str):
            steps.append(_mcp_step("Responde", ("claude", "claude"), key, text=final["result"]))
            steps[-1].edge = None
        usage = final.get("modelUsage")
        for name in usage if isinstance(usage, dict) else []:
            if isinstance(name, str) and name not in models:
                models.append(name)
        turns, cost = final.get("num_turns"), final.get("total_cost_usd")
        if isinstance(turns, int) and isinstance(cost, (int, float)):
            steps.append(
                _mcp_step("Fin", ("claude", "claude"), key, text=f"{turns} turnos · {cost:.2f} USD")
            )
            steps[-1].edge = None
    if not any("claude" in m for m in models):
        models.append("claude (Claude Code headless)")
    return scenario(None)


def concept_stops(scenarios: list[Scenario]) -> list[ConceptStops]:
    """For every concept (in `CONCEPTS` order), the first step of each scenario that shows it."""
    out = []
    for concept in CONCEPTS:
        stops = []
        for scenario in scenarios:
            hit = next((s for s in scenario.steps if concept.id in s.concepts), None)
            if hit is not None:
                stops.append(ConceptStop(scenario=scenario.id, step=hit.index))
        out.append(
            ConceptStops(
                id=concept.id,
                name_es=concept.name_es,
                definition_es=concept.definition_es,
                stops=stops,
            )
        )
    return out


_NOT_CONFIGURED = "No está configurado en configs/walkthrough.yaml"
# Title, pill and blurb of a scenario that has no session to read (the agent's are the ones
# without an approval claim).
_PLACEHOLDERS: dict[str, tuple[str, str, str]] = {
    "agent": ("Un agente que usa nuestras herramientas", _AGENT_PILL, _AGENT_BLURB),
    "personas": (_PERSONAS_TITLE, _PERSONAS_PILL, _PERSONAS_BLURB),
    "mcp": (_MCP_TITLE, _MCP_PILL, _MCP_BLURB),
}


def load_walkthrough_config(path: Path) -> dict:
    """The walkthrough config; a missing, empty or unparsable file is an empty config (the page
    then lists every scenario as not configured instead of failing)."""
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        return {}
    return data if isinstance(data, dict) else {}


def _placeholder(kind: ScenarioId, root: Path, missing: str = _NOT_CONFIGURED) -> Scenario:
    title, pill, blurb = _PLACEHOLDERS[kind]
    return Scenario(
        id=kind,
        title_es=title,
        pill_es=pill,
        blurb_es=blurb,
        source=ScenarioSource(
            kind=kind, session_id=None, href=None, recorded_at=None, models=[], note_es=None
        ),
        steps=[],
        missing=missing,
        stand=False,
        chat_dir=Path(root) / "runs/chat",
    )


def _build_one(kind: ScenarioId, entry: dict, root: Path) -> Scenario:
    chat_dir = root / entry.get("chat_dir", "runs/chat")
    stand = bool(entry.get("stand", False))
    if kind == "agent":
        return agent_scenario(
            root / entry["sessions_root"], str(entry["session"]), chat_dir, stand=stand
        )
    if kind == "personas":
        return persona_scenario(
            root / entry["sessions_root"],
            str(entry["session"]),
            str(entry["persona"]),
            chat_dir,
            stand=stand,
        )
    return mcp_scenario(
        root / entry["calls"],
        root / entry["result"],
        chat_dir,
        str(entry.get("task_es", "")),
        str(entry.get("task_note_es", "")),
        stand=stand,
    )


def build_walkthrough(config: dict, root: Path = ROOT) -> Walkthrough:
    """The three scenarios in fixed order (agent, personas, mcp); one that is not in the config,
    or whose block cannot be read, is listed with a `missing` text so the page can say so."""
    root = Path(root)
    scenarios: list[Scenario] = []
    kinds: tuple[ScenarioId, ...] = ("agent", "personas", "mcp")
    for kind in kinds:
        entry = config.get(kind)
        if not isinstance(entry, dict):
            scenarios.append(_placeholder(kind, root))
            continue
        try:
            scenarios.append(_build_one(kind, entry, root))
        except Exception as exc:  # one broken block must not take the whole page down
            missing = f"No se pudo leer: {type(exc).__name__}: {exc}"
            scenarios.append(_placeholder(kind, root, missing))
    for scenario in scenarios:
        _apply_config_note(scenario, config.get(scenario.id))
    return Walkthrough(scenarios=scenarios, concepts=concept_stops(scenarios))


def _apply_config_note(scenario: Scenario, entry: Any) -> None:
    """A scenario block's optional `note_es` (for example, that the session is a stand-in) goes
    into `source.note_es`, after any note the scenario already has."""
    note = entry.get("note_es") if isinstance(entry, dict) else None
    if not isinstance(note, str) or not note.strip():
        return
    current = scenario.source.note_es
    scenario.source.note_es = f"{current} {note.strip()}" if current else note.strip()


def build_walkthrough_router(config_path: Path, tokenizers: TokenizerCache) -> APIRouter:
    router = APIRouter(prefix="/api/walkthrough")

    def current() -> Walkthrough:
        # rebuilt per request: the files are small and a new session shows up without a restart
        return build_walkthrough(load_walkthrough_config(config_path))

    @router.get("", response_model=Walkthrough)
    def get_walkthrough() -> Walkthrough:
        return current()

    @router.get(
        "/bundle/{scenario}/{request_id}",
        response_model=SampleBundle,
        responses=_errors(BAD_REQUEST, NOT_FOUND),
    )
    def get_bundle(scenario: ScenarioId, request_id: str) -> SampleBundle:
        # only request ids that a step of this scenario shows; everything else is a 404
        sc = next(s for s in current().scenarios if s.id == scenario)
        if request_id not in {s.request_id for s in sc.steps}:
            raise NotFound(f"request {request_id!r} is not in the {scenario} walkthrough")
        return bundle(ServerStore(sc.chat_dir), request_id, tokenizers)

    return router
