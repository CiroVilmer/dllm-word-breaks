"""Read-only routes over agent sessions, simulated-users sessions and the concept map
(engineering project phase 2). GET only; they load no model."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter

from dllm_planners.api.routes import BAD_REQUEST, NOT_FOUND, _errors
from dllm_planners.api.sessions import (
    AgentSessionDetail,
    AgentSessionSummary,
    ConceptOut,
    PersonaSessionDetail,
    PersonaSessionSummary,
    agent_session,
    concept_map,
    list_agent_sessions,
    list_persona_sessions,
    persona_session,
)


def build_session_router(agent_root: Path, persona_root: Path) -> APIRouter:
    router = APIRouter()

    @router.get("/api/agent-sessions", response_model=list[AgentSessionSummary])
    def agent_sessions() -> list[AgentSessionSummary]:
        return list_agent_sessions(agent_root)

    @router.get(
        "/api/agent-sessions/{session_id:path}",
        response_model=AgentSessionDetail,
        responses=_errors(BAD_REQUEST, NOT_FOUND),
    )
    def get_agent_session(session_id: str) -> AgentSessionDetail:
        return agent_session(agent_root, session_id)

    @router.get("/api/persona-sessions", response_model=list[PersonaSessionSummary])
    def persona_sessions() -> list[PersonaSessionSummary]:
        return list_persona_sessions(persona_root)

    @router.get(
        "/api/persona-sessions/{session_id}",
        response_model=PersonaSessionDetail,
        responses=_errors(BAD_REQUEST, NOT_FOUND),
    )
    def get_persona_session(session_id: str) -> PersonaSessionDetail:
        return persona_session(persona_root, session_id)

    @router.get("/api/concepts", response_model=list[ConceptOut])
    def concepts() -> list[ConceptOut]:
        return concept_map(agent_root, persona_root)

    return router
