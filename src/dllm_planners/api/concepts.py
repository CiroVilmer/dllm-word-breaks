"""The agentic-AI concepts the engineering project teaches, and which session events show them.

One table, the single source for the web's concept map and for the concept tags on every session
event (engineering project phase 2, spec goal G7). The starting list is section 3 of
`specs/engineering_project/2026-11-25-dllm-agent-server-design.md`; whether it matches the course
syllabus is unverified, so edit this table to add or rename a concept.

`concepts_for` maps one transcript event to concept ids by its kind and a few field rules (a
guard about an approval is human in the loop; a guard about a limit is a guardrail)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Source = Literal["agent", "persona"]


@dataclass(frozen=True)
class Concept:
    id: str
    name_es: str
    name_en: str
    definition_es: str
    code: tuple[str, ...]  # repo paths where it lives


CONCEPTS: tuple[Concept, ...] = (
    Concept(
        "tool",
        "Tool",
        "Tool",
        "Una función con nombre, descripción y esquema JSON de entrada que el modelo puede pedir "
        "llamar; la ejecuta el harness, no el modelo.",
        ("src/dllm_planners/agents/tools.py",),
    ),
    Concept(
        "agent-loop",
        "Loop de agente",
        "Agent loop",
        "El modelo pide una tool, el harness la ejecuta, el resultado vuelve al modelo, y se "
        "repite hasta que responde sin pedir tools. Es de la familia ReAct, pero sin un paso de "
        "razonamiento explícito obligatorio entre acciones.",
        ("src/dllm_planners/agents/loop.py", "src/dllm_planners/agents/qwen_format.py"),
    ),
    Concept(
        "harness",
        "Harness",
        "Harness",
        "El programa alrededor del modelo: ejecuta las tools, guarda el historial y aplica los "
        "límites.",
        ("src/dllm_planners/agents/loop.py", "src/dllm_planners/agents/orchestrator.py"),
    ),
    Concept(
        "mcp",
        "MCP",
        "MCP",
        "Model Context Protocol: una forma estándar de exponer tools a cualquier cliente de "
        "agente. Probado el 2026-12-05 con Fast-dLLM v2 1.5B real y Claude Code como agente "
        "(vault/30-experiments/2026-12-05-mcp-real-model.md).",
        ("src/dllm_planners/agents/mcp_server.py", "scripts/mcp_server.py"),
    ),
    Concept(
        "memory-state",
        "Memoria / estado",
        "Memory / state",
        "Lo que persiste entre pasos de una sesión: el historial de la conversación y los "
        "resultados de las tools. Los transcripts se guardan, pero ningún agente los relee: no "
        "hay memoria entre sesiones.",
        ("src/dllm_planners/agents/loop.py", "src/dllm_planners/agents/personas.py"),
    ),
    Concept(
        "guardrails",
        "Guardrails",
        "Guardrails",
        "Límites duros que aplica el harness en código: presupuestos, tools permitidas, turnos "
        "máximos.",
        (
            "src/dllm_planners/agents/guards.py",
            "src/dllm_planners/agents/tools.py",
            "src/dllm_planners/agents/orchestrator.py",
        ),
    ),
    Concept(
        "human-in-the-loop",
        "Humano en el loop",
        "Human in the loop",
        "El agente propone una acción cara (una generación en GPU) y una persona la aprueba o la "
        "rechaza; también la persona que corta una corrida.",
        ("src/dllm_planners/agents/guards.py", "src/dllm_planners/agents/loop.py"),
    ),
    Concept(
        "planning",
        "Planificación",
        "Planning",
        "El agente escribe un plan antes de actuar, y el plan queda registrado. Implementación "
        "mínima: el prompt lo pide y el loop guarda el texto del primer turno; nada obliga a "
        "seguirlo.",
        ("src/dllm_planners/agents/loop.py",),
    ),
    Concept(
        "evaluation",
        "Evaluación",
        "Evaluation",
        "Medir si el agente hizo bien la tarea: tareas con respuesta conocida, calificadas por "
        "conclusión, trazabilidad (incluye que las tools que cita hayan respondido sin error) y "
        "presupuesto.",
        ("src/dllm_planners/agents/evaluation.py", "configs/agent_eval/tasks.yaml"),
    ),
    Concept(
        "multi-agent",
        "Multiagente",
        "Multi-agent",
        "Varios agentes con roles (personas) que interactúan con un mismo entorno, coordinados por "
        "un orquestador.",
        ("src/dllm_planners/agents/orchestrator.py", "src/dllm_planners/agents/personas.py"),
    ),
    Concept(
        "observability",
        "Observabilidad",
        "Observability",
        "El registro completo de cada llamada al modelo y a las tools, con tokens y costo.",
        (
            "src/dllm_planners/agents/transcript.py",
            "src/dllm_planners/agents/load.py",
        ),
    ),
)

_ORDER = {c.id: i for i, c in enumerate(CONCEPTS)}

_AGENT_KINDS: dict[str, tuple[str, ...]] = {
    "start": ("harness", "observability"),
    "plan": ("planning",),
    "tool_call": ("tool",),
    "end": ("observability",),
    "model_input": ("memory-state",),
}

_PERSONA_KINDS: dict[str, tuple[str, ...]] = {
    "start": ("multi-agent", "harness"),
    "message": ("multi-agent", "memory-state"),
    "posted": ("multi-agent",),
    "reply": ("multi-agent", "observability"),
    "persona_end": ("multi-agent",),
    "warning": ("guardrails",),
    "interrupt": ("human-in-the-loop", "guardrails"),
    "end": ("observability",),
}


def _agent(event: dict) -> list[str]:
    kind = event.get("kind")
    if kind in _AGENT_KINDS:
        return list(_AGENT_KINDS[kind])
    if kind == "model_output":
        return ["agent-loop", "tool"] if event.get("tool_calls") else ["agent-loop"]
    if kind == "tool_result":
        out = ["tool", "memory-state"]
        result = event.get("result")
        error = result.get("error") if isinstance(result, dict) else None
        if isinstance(error, str):
            if "is not allowed" in error:
                out.append("guardrails")
            if "denied by the human operator" in error:
                out.append("human-in-the-loop")
        return out
    if kind == "guard":
        if "gate" in event:
            return ["human-in-the-loop", "guardrails"]
        return ["guardrails"]
    return []


def concepts_for(source: Source, event: dict) -> list[str]:
    """Concept ids shown by one transcript event, ordered as in `CONCEPTS`, no duplicates."""
    if source == "agent":
        ids = _agent(event)
    else:
        ids = list(_PERSONA_KINDS.get(event.get("kind"), ()))
    return sorted(set(ids), key=_ORDER.__getitem__)
