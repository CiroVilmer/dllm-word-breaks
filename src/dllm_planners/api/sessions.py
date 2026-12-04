"""Read-only readers of agent sessions (phase 4) and simulated-users sessions (phase 5).

Layout, as the CLIs write it:
- agent sessions root (`scripts/agent.py`): `<stamp>-adhoc/` and `<stamp>-eval/<task>/`, each with
  `transcript.jsonl` and `answer.md`; an eval folder also has `grades.json`;
- persona sessions root (`scripts/personas.py`): `<stamp>/` with `personas.jsonl`, `run.json`,
  `load.json`.

A session id is its path under its root (one segment, or two for an eval task). Every event
carries the concept ids of `api.concepts`. A line that does not parse (a session killed mid-write)
is skipped and counted in `corrupt_lines`; it never fails the whole session. `model_input` events
are not sent (each repeats the whole history): the detail gives their count instead."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from dllm_planners.api.concepts import CONCEPTS, Source, concepts_for
from dllm_planners.api.errors import InvalidRequest, NotFound
from dllm_planners.api.jsonl import read_jsonl
from dllm_planners.api.paths import check_run_id, is_inside

AGENT_FILE = "transcript.jsonl"
PERSONA_FILE = "personas.jsonl"
MAX_EXAMPLES = 5
THREAD_KINDS = frozenset({"message", "posted", "reply", "persona_end"})


class SessionEvent(BaseModel):
    index: int
    kind: str
    t: float | None
    concepts: list[str]
    data: dict[str, Any]


class AgentSessionSummary(BaseModel):
    id: str
    kind: Literal["adhoc", "eval"]
    task: str | None
    stop_reason: str | None
    turns: int | None
    agent_tokens: int | None
    generations: int | None
    passed: bool | None
    model: str | None = None  # the agent's model (its `start` event)


class AgentSessionDetail(BaseModel):
    summary: AgentSessionSummary
    start: dict[str, Any] | None
    plan: str | None
    events: list[SessionEvent]
    answer_md: str | None
    grade: dict[str, Any] | None
    model_inputs: int
    last_prompt_tokens: int | None
    corrupt_lines: int


class PersonaThread(BaseModel):
    id: str
    lang: str | None
    topic: str | None
    ended: str | None
    events: list[SessionEvent]


class PersonaSessionSummary(BaseModel):
    id: str
    stop_reason: str | None
    rounds: int | None
    n_personas: int
    answered: int | None
    missing: int | None
    server_model: str | None = None
    stub: bool = False  # the server ran `--chat-stub`: noise text, never data
    persona_model: str | None = None
    warnings: list[str] = []  # the run's warning messages, in order (why it stopped early)
    # replies flagged / scored by `personas.py failures` (automatic detectors), None if not run
    flagged: int | None = None
    scored: int | None = None


class PersonaSessionDetail(BaseModel):
    summary: PersonaSessionSummary
    run: dict[str, Any] | None
    load: dict[str, Any] | None
    failures: dict[str, Any] | None = None  # failures.json (`personas.py failures`), if written
    threads: list[PersonaThread]
    events: list[SessionEvent]
    corrupt_lines: int


class ConceptExample(BaseModel):
    source: Literal["agent", "persona"]
    session_id: str
    n_events: int


class ConceptOut(BaseModel):
    id: str
    name_es: str
    name_en: str
    definition_es: str
    code: list[str]
    examples: list[ConceptExample]


# ---- ids and files ----------------------------------------------------------------------------


def check_session_id(session_id: str, *, max_segments: int) -> list[str]:
    segments = session_id.split("/")
    if not session_id or len(segments) > max_segments:
        raise InvalidRequest(f"invalid session id {session_id!r}")
    for segment in segments:
        try:
            check_run_id(segment)
        except InvalidRequest as exc:
            raise InvalidRequest(f"invalid session id {session_id!r}") from exc
    return segments


def _session_dir(root: Path, session_id: str, max_segments: int, filename: str) -> Path:
    path = Path(root).joinpath(*check_session_id(session_id, max_segments=max_segments))
    if not is_inside(Path(root), path) or not (path / filename).is_file():
        raise NotFound(f"session {session_id!r} not found")
    return path


def _read_events(path: Path) -> tuple[list[dict], int]:
    rows, corrupt = read_jsonl(path)
    events = [r for r in rows if isinstance(r.get("kind"), str)]
    return events, corrupt + len(rows) - len(events)


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None


def _event(source: Source, index: int, event: dict) -> SessionEvent:
    t = event.get("t")
    return SessionEvent(
        index=index,
        kind=event["kind"],
        t=float(t) if isinstance(t, int | float) else None,
        concepts=concepts_for(source, event),
        data={k: v for k, v in event.items() if k not in ("kind", "t")},
    )


def _int(value: Any) -> int | None:
    """A counter read from a session file, or None when the file holds something else: one bad
    value must not turn a whole list into a 500 (it reads as unknown instead)."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _last(events: list[dict], kind: str) -> dict | None:
    return next((e for e in reversed(events) if e["kind"] == kind), None)


def _stamp(session_id: str) -> str:
    return session_id.split("/", 1)[0].split("-", 1)[0]


# ---- agent sessions ---------------------------------------------------------------------------


def _agent_ids(root: Path) -> list[str]:
    root = Path(root)
    if not root.is_dir():
        return []
    ids: list[str] = []
    for path in sorted(root.iterdir(), key=lambda p: p.name, reverse=True):
        # the detail refuses a real path outside the root (a symlink out), so the list skips it
        if not path.is_dir() or not is_inside(root, path):
            continue
        if path.name.endswith("-eval"):
            ids += [
                f"{path.name}/{sub.name}"
                for sub in sorted(path.iterdir(), key=lambda p: p.name)
                if sub.is_dir() and is_inside(root, sub) and (sub / AGENT_FILE).is_file()
            ]
        elif (path / AGENT_FILE).is_file():
            ids.append(path.name)
    return ids


def _grade(session_dir: Path, session_id: str) -> dict | None:
    if "/" not in session_id:
        return None
    grades = _read_json(session_dir.parent / "grades.json")
    if not isinstance(grades, list):
        return None
    return next(
        (g for g in grades if isinstance(g, dict) and g.get("task_id") == session_dir.name), None
    )


def _agent_summary(session_id: str, events: list[dict], grade: dict | None) -> AgentSessionSummary:
    start = _last(events, "start") or {}
    end = _last(events, "end") or {}
    return AgentSessionSummary(
        id=session_id,
        kind="eval" if "/" in session_id else "adhoc",
        task=_str(start.get("task")),
        stop_reason=_str(end.get("stop_reason")),
        turns=_int(end.get("turns")),
        agent_tokens=_int(end.get("agent_tokens")),
        generations=_int(end.get("generations")),
        passed=_bool(grade.get("passed")) if grade else None,
        model=_str(start.get("model")),
    )


def list_agent_sessions(root: Path) -> list[AgentSessionSummary]:
    out = []
    for session_id in _agent_ids(root):
        path = Path(root).joinpath(*session_id.split("/"))
        events, _ = _read_events(path / AGENT_FILE)
        out.append(_agent_summary(session_id, events, _grade(path, session_id)))
    return out


def agent_session(root: Path, session_id: str) -> AgentSessionDetail:
    path = _session_dir(root, session_id, 2, AGENT_FILE)
    events, corrupt = _read_events(path / AGENT_FILE)
    grade = _grade(path, session_id)
    shown = [e for e in events if e["kind"] != "model_input"]
    plan = _last(events, "plan")
    output = _last(events, "model_output")
    answer = path / "answer.md"
    return AgentSessionDetail(
        summary=_agent_summary(session_id, events, grade),
        start=_last(events, "start"),
        plan=plan.get("text") if plan else None,
        events=[_event("agent", i, e) for i, e in enumerate(shown)],
        answer_md=answer.read_text(encoding="utf-8") if answer.is_file() else None,
        grade=grade,
        model_inputs=sum(1 for e in events if e["kind"] == "model_input"),
        last_prompt_tokens=output.get("prompt_tokens") if output else None,
        corrupt_lines=corrupt,
    )


# ---- persona sessions -------------------------------------------------------------------------


def _persona_ids(root: Path) -> list[str]:
    root = Path(root)
    if not root.is_dir():
        return []
    return [
        p.name
        for p in sorted(root.iterdir(), key=lambda p: p.name, reverse=True)
        if p.is_dir() and is_inside(root, p) and (p / PERSONA_FILE).is_file()
    ]


def _failure_counts(failures: Any) -> tuple[int | None, int | None]:
    counts = failures.get("counts") if isinstance(failures, dict) else None
    if not isinstance(counts, dict):
        return None, None
    return _int(counts.get("flagged")), _int(counts.get("scored"))


def _persona_summary(
    session_id: str,
    events: list[dict],
    run: dict | None,
    load: dict | None,
    failures: Any = None,
) -> PersonaSessionSummary:
    end = _last(events, "end") or {}
    start = _last(events, "start") or {}
    run = run if isinstance(run, dict) else {}
    requests = (load if isinstance(load, dict) else {}).get("requests") or {}
    personas = run.get("personas") or start.get("personas") or []
    server = run.get("server") or start.get("info") or {}
    server = server if isinstance(server, dict) else {}
    persona_model = run.get("persona_model")
    persona_model = persona_model if isinstance(persona_model, dict) else {}
    flagged, scored = _failure_counts(failures)
    return PersonaSessionSummary(
        id=session_id,
        stop_reason=_str(run.get("stop_reason", end.get("stop_reason"))),
        rounds=_int(run.get("rounds", end.get("rounds"))),
        n_personas=len(personas) if isinstance(personas, list) else 0,
        answered=_int(requests.get("answered")) if isinstance(requests, dict) else None,
        missing=_int(requests.get("missing")) if isinstance(requests, dict) else None,
        server_model=_str(server.get("model_key")),
        stub=server.get("stub") is True,
        persona_model=_str(persona_model.get("model_key")),
        warnings=[m for e in events if e["kind"] == "warning" and (m := _str(e.get("message")))],
        flagged=flagged,
        scored=scored,
    )


def list_persona_sessions(root: Path) -> list[PersonaSessionSummary]:
    out = []
    for session_id in _persona_ids(root):
        path = Path(root) / session_id
        events, _ = _read_events(path / PERSONA_FILE)
        out.append(
            _persona_summary(
                session_id,
                events,
                _read_json(path / "run.json"),
                _read_json(path / "load.json"),
                _read_json(path / "failures.json"),
            )
        )
    return out


def persona_session(root: Path, session_id: str) -> PersonaSessionDetail:
    path = _session_dir(root, session_id, 1, PERSONA_FILE)
    events, corrupt = _read_events(path / PERSONA_FILE)
    run = _read_json(path / "run.json")
    load = _read_json(path / "load.json")
    failures = _read_json(path / "failures.json")
    failures = failures if isinstance(failures, dict) else None
    start = _last(events, "start") or {}
    personas = start.get("personas") or (run or {}).get("personas") or []
    threads: dict[str, PersonaThread] = {}
    for p in personas:
        if isinstance(p, dict) and "id" in p:
            threads[p["id"]] = PersonaThread(
                id=p["id"], lang=p.get("lang"), topic=p.get("topic"), ended=None, events=[]
            )
    run_events: list[SessionEvent] = []
    for i, e in enumerate(events):
        out = _event("persona", i, e)
        persona = e.get("persona")
        if e["kind"] in THREAD_KINDS and isinstance(persona, str):
            thread = threads.setdefault(
                persona, PersonaThread(id=persona, lang=None, topic=None, ended=None, events=[])
            )
            thread.events.append(out)
            if e["kind"] == "persona_end":
                thread.ended = e.get("reason")
        else:
            run_events.append(out)
    return PersonaSessionDetail(
        summary=_persona_summary(session_id, events, run, load, failures),
        run=run if isinstance(run, dict) else None,
        load=load if isinstance(load, dict) else None,
        failures=failures,
        threads=list(threads.values()),
        events=run_events,
        corrupt_lines=corrupt,
    )


# ---- which session a chat-store conversation came from -----------------------------------------


class ConversationOrigin(BaseModel):
    kind: Literal["persona", "agent"]
    session: str  # the session id under its root
    label: str  # the persona id, or the agent's task


def conversation_origins(
    agent_root: Path | None, persona_root: Path | None
) -> dict[str, ConversationOrigin]:
    """conversation id -> the persona or agent session that wrote it: a persona reply's record
    names its conversation; an agent's `generate` result does too. Unreadable lines are skipped."""
    out: dict[str, ConversationOrigin] = {}
    for sid in _persona_ids(persona_root) if persona_root is not None else []:
        events, _ = _read_events(Path(persona_root) / sid / PERSONA_FILE)
        for e in events:
            record = e.get("record")
            cid = record.get("conversation_id") if isinstance(record, dict) else None
            persona = e.get("persona")
            if e["kind"] == "reply" and isinstance(cid, str) and isinstance(persona, str):
                out.setdefault(cid, ConversationOrigin(kind="persona", session=sid, label=persona))
    for sid in _agent_ids(agent_root) if agent_root is not None else []:
        events, _ = _read_events(Path(agent_root) / sid / AGENT_FILE)
        task = _str((_last(events, "start") or {}).get("task")) or sid
        for e in events:
            result = e.get("result")
            cid = result.get("conversation_id") if isinstance(result, dict) else None
            if e["kind"] == "tool_result" and isinstance(cid, str):
                out.setdefault(cid, ConversationOrigin(kind="agent", session=sid, label=task))
    return out


# ---- concept map ------------------------------------------------------------------------------


def _counts(source: Source, events: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for e in events:
        if e["kind"] == "model_input":
            continue
        for concept in concepts_for(source, e):
            counts[concept] = counts.get(concept, 0) + 1
    return counts


def concept_map(agent_root: Path, persona_root: Path) -> list[ConceptOut]:
    sessions: list[tuple[str, Source, dict[str, int]]] = []
    for session_id in _agent_ids(agent_root):
        path = Path(agent_root).joinpath(*session_id.split("/"))
        events, _ = _read_events(path / AGENT_FILE)
        counts = _counts("agent", events)
        if _grade(path, session_id) is not None:  # a graded eval task shows evaluation
            counts["evaluation"] = counts.get("evaluation", 0) + 1
        sessions.append((session_id, "agent", counts))
    for session_id in _persona_ids(persona_root):
        events, _ = _read_events(Path(persona_root) / session_id / PERSONA_FILE)
        sessions.append((session_id, "persona", _counts("persona", events)))
    sessions.sort(key=lambda s: _stamp(s[0]), reverse=True)
    out = []
    for concept in CONCEPTS:
        examples = [
            ConceptExample(source=source, session_id=sid, n_events=counts[concept.id])
            for sid, source, counts in sessions
            if counts.get(concept.id)
        ][:MAX_EXAMPLES]
        out.append(
            ConceptOut(
                id=concept.id,
                name_es=concept.name_es,
                name_en=concept.name_en,
                definition_es=concept.definition_es,
                code=list(concept.code),
                examples=examples,
            )
        )
    return out
