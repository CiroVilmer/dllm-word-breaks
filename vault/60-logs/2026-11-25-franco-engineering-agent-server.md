---
type: log
status: active
created: 2026-11-25
updated: 2026-11-25
author: franco
written_by: claude-code
tags: [log, engineering-project, serving, agents, mcp]
stage: both
branch: "fs/feat-agent-tools"
prompt: "[[2026-11-25-franco-engineering-phase4-agent-loop]]"
related: ["[[2026-11-25-dllm-agent-server]]", "[[ADR-0015-interactive-server-and-agent-tools]]", "[[ADR-0012-trace-viewer-architecture]]", "[[open-questions]]"]
---

# 2026-11-25 Proyecto de ingeniería: servidor de dLLMs con agentes (fases 0, 1 y 3)

> Archivo: `60-logs/YYYY-MM-DD-<author>-<topic>.md`. Un log por sesión; no se edita el de otra persona.

## Objetivo de la sesión

Arrancar el proyecto de ingeniería (entrega de la materia, separada del paper) que tiene que aplicar conceptos de agentic AI. La idea base es de Juan: un servidor de inferencia de dLLMs con muchas conversaciones, planner elegible por pedido, palabras rotas visibles y sin perder datos. Encima de eso van agentes. Además se analizó el issue #30 de Juan (Nemotron) solo para entenderlo, sin trabajo derivado.

## Qué se hizo

- **Issue #30 (Nemotron).** Se leyó y se verificaron sus cifras contra el repo: 1.76 / 2.25 tokens por forward de revelado en `results/cp4-dllm-mgsm/report.json` [medido: 50522/28671 y 49159/21853]. Los 50 pares `r50s0` están dentro del `-main` de cp4 [medido]. Lo que no dice el issue: en Nemotron la brecha de PARD es de +3 % y en Fast-dLLM v2 de +28 % [fuente: issue #30 y report.json]. Que eso se explique por la falta de español en la adaptación de Fast-dLLM v2 es una `[hipótesis]`. No se comentó en el issue.
- **Diseño** (aprobado por Franco): `specs/engineering_project/2026-11-25-dllm-agent-server-design.md`, en 5 fases.
  1. Servidor.
  2. Observador en vivo y página web.
  3. Tools y MCP.
  4. Agente propio.
  5. Usuarios simulados.
- **Fase 0.** Nota [[2026-11-25-dllm-agent-server]] y [[ADR-0015-interactive-server-and-agent-tools]] (`proposed`).
- **Fase 1** (PR #31, rama `fs/feat-serving-core`): `src/dllm_planners/serving/`.
  - Cola, micro-batching por configuración y `isolated`.
  - Un hilo de GPU.
  - Una corrida trace v0 por generación, escrita antes que su registro.
  - Replay por SSE y rutas `/api/chat`, con `serve.py --chat-model`.
  - Una revisión final por agente encontró 0 problemas críticos y 4 importantes; los 4 se corrigieron con tests que fallaban primero.
- **Fase 3** (rama `fs/feat-agent-tools`, apilada sobre #31): `src/dllm_planners/agents/`.
  - Cliente HTTP.
  - 7 tools con presupuesto aplicado en el código: `list_planners`, `generate`, `get_trace_summary`, `score_broken_words`, `compare`, `read_results` y `budget_status`.
  - Log de llamadas y servidor MCP (`scripts/mcp_server.py`).
  - Una revisión final por agente encontró 0 críticos y 5 importantes; los 5 se corrigieron con tests que fallaban primero.
- Suite completa después de la fase 3: 3241 passed, 65 skipped, 89 deselected, 3 xfailed [medido: `uv run pytest`, 2026-11-25, CPU].

## Decisiones

- Enfoque A (el agente usa el servidor como tools) más B como fase 5 (usuarios simulados). C (un agente router dentro del servidor) se descartó porque reglas simples hacen lo mismo. Decidió Franco.
- **Sin API paga** (Franco): Claude Code por MCP para desarrollo y demos, y un loop propio con un modelo abierto local para la fase 4. Candidato: `qwen2.5-7b-instruct-ar`, ya fijado en el registro.
- Streaming por replay en la fase 1, y observador en vivo en la fase 2 como PR propio, porque toca un contrato central (Franco).
- Desarrollo en CPU con adaptador falso y stub. GPU solo para demos con Fast-dLLM v2 1.5B en la 4090, avisando al grupo (Franco).
- Fase 3 antes que la fase 2, porque es donde empieza lo agéntico que evalúa la materia (Claude, aceptado por Franco).
- Desvíos del spec en la fase 3, registrados en el plan de esa fase:
  - `compare` sin intervalos de confianza: n chico, y usa el cociente agrupado de los reportes;
  - un solo scorer, `broken_words@1`;
  - sin `list_models`;
  - `budget_status` en generaciones y segundos de GPU, sin tokens del agente.
- Las corridas del chat no van en `runs/`, porque `bench/plan.py` junta el `wall_s` de todo lo que haya ahí. Se leen por `/api/chat/requests/{rid}/bundle`.
- Los rulings menores de implementación están en los PR y en `docs/plans/2026-11-25-engineering-phase{1,3}-*.md`.
- No se mergea a `main` hasta que el equipo acepte el ADR-0015. Franco leyó el PR #31 y lo aprobó; falta la revisión de otra persona del equipo.

## Hallazgos

- El ADR-0012 (aceptado) ya prevé una etapa 2 de la API local que decodifica a pedido. Por eso el ADR-0015 solo la amplía, no la reemplaza [fuente: ADR-0012, "Decisión"].
- La composición del batch puede cambiar los tokens de una fila, por la regla de refresco `.any()`. Por eso el registro del servidor guarda quién compartió el batch [medido en el stub de CPU, docstring de `decoding/batch_records.py`].
- FastAPI 0.159 rechaza con 422 un cuerpo que no es JSON, aunque no tenga Content-Type. La revisión sugería que una página externa podía encolar decodificaciones; no se puede [medido: test con la corrección quitada].
- El SDK de MCP valida los argumentos con un modelo que ignora campos desconocidos. Sin un parche, `kk` en lugar de `k` se descartaba en silencio [medido].
- `read_results("cp4-dllm-mgsm")` reproduce desde los datos commiteados 50522/28671 (es) y 49159/21853 (en) [medido: `tests/integration/agents/test_read_results_cp4.py`].
- Ninguna conclusión de esta sesión tuvo revisión humana fuera de la de Franco: el diseño, ADR-0015, el código de las fases 1 y 3 y los hallazgos de arriba.

## Archivos y ramas tocados

- Ramas:
  - `fs/docs-engineering-project-spec`: spec y fase 0, incluida en #31.
  - `fs/feat-serving-core`: fase 1, PR #31.
  - `fs/feat-agent-tools`: fase 3, PR apilado.
- Commits: de `6a57f21` a `02a5e57`, más este log.
- PR: #31 (fase 1). El de la fase 3 se abre después de este log.
- Dependencia nueva: `mcp==2.3.0`, aprobada por Franco.
- Vault: [[2026-11-25-dllm-agent-server]], [[ADR-0015-interactive-server-and-agent-tools]], [[project-overview]] y [[open-questions]].

## Problemas / bloqueos

- ADR-0015 en `proposed`: bloquea el merge de #31 y de la fase 3.
- Nada corrió en GPU. `tests/gpu/test_serving_gpu.py` está escrito y nadie lo corrió. Claude Code por MCP no se probó contra un modelo real.
- No se sabe qué pide la materia (Q2 en [[open-questions]]).
- No está medido si el 7B del agente entra en la 4090 junto al dLLM de 1.5B.
- No se pudo borrar la carpeta temporal `.superpowers/sdd/` (permiso denegado). Está en gitignore.

## Próximos pasos

- Que el equipo revise el ADR-0015 y los PR.
- Correr el test de GPU con el 1.5B, a cargo de una persona y avisando al grupo.
- Fase 4: el loop propio con el modelo local. Ver el prompt [[2026-11-25-franco-engineering-phase4-agent-loop]].
- Menores pendientes de las dos revisiones (listados en los PR).
