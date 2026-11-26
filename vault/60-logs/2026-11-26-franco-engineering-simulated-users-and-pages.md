---
type: log
status: active
created: 2026-11-26
updated: 2026-11-26
author: franco
written_by: claude-code
tags: [log, engineering-project, agents, web, multi-agent]
stage: both
branch: "fs/feat-simulated-users, fs/feat-agent-pages"
prompt: "[[2026-11-26-franco-engineering-gpu-validation]]"
related: ["[[2026-11-26-simulated-users]]", "[[2026-11-26-chat-and-agent-pages]]", "[[2026-11-26-franco-engineering-agent-loop]]", "[[2026-11-25-dllm-agent-server]]"]
---

# 2026-11-26 Proyecto de ingeniería: fase 5, fase 2 y merge de las fases 1 a 5

> Continúa la sesión de [[2026-11-26-franco-engineering-agent-loop]], que cubrió la fase 4. Este log empieza después del PR #33.

## Objetivo de la sesión

Construir dos fases más del proyecto de ingeniería de la materia, que es aparte del paper:
- **fase 5:** usuarios simulados, el concepto multiagente;
- **fase 2:** páginas web con el chat en replay, las sesiones de agentes y un mapa de los conceptos de agentic AI, porque el entregable tiene que mostrar los contenidos de la materia.

Después, mergear los PRs del proyecto en `main`.

## Qué se hizo

- **Fase 5** (PR #34):
  - diseño, revisado por un agente "constructor";
  - nota [[2026-11-26-simulated-users]];
  - plan y TDD.

  El código es `agents/personas.py`, `orchestrator.py` (por rondas, enfoque A) y `load.py`, más `scripts/personas.py run|load` y `configs/personas/starter.yaml`. La revisión final encontró 2 problemas importantes; subí 2 menores a importantes y los 4 se arreglaron con tests que primero fallaron.
- **Fase 2** (PR #35):
  - diseño con builder check;
  - nota [[2026-11-26-chat-and-agent-pages]];
  - plan y TDD.

  En la API, todo de solo lectura y sin modelo:
  - `api/concepts.py`: la tabla de 11 conceptos más `concepts_for`;
  - `api/sessions.py` y `session_routes.py`;
  - `api/chat_store.py`;
  - `api/jsonl.py`.

  Las rutas de chat quedaron tipadas, sin cambio de comportamiento, y entran en `web/openapi.json`. En la web, las páginas son `/chat` (replay), `/agents`, `/personas` y `/concepts`. La revisión final encontró 5 problemas importantes; subí 1 menor a importante y los 6 se arreglaron.
- **Node:** se instaló con nvm (Node 22.23.5, pnpm 10.33.0), con aprobación de Franco. Antes no había Node en la máquina.
- **Merge:** #31 a #35 entraron en `main` en orden, con merge commit (91f5fbb). Franco lo pidió sin esperar la revisión del equipo, con la condición de que no tocaran el código de research.
- **Suite en `main`:** 3388 passed, 59 skipped, 100 deselected, 3 xfailed; ruff limpio [medido, en CPU]. En la web pasan `test` (267), `lint`, `check:types` y `build` [medido].

## Decisiones

- Las conversaciones de la fase 5 no son para el paper, así que no hay protocolo prerregistrado. Lo decidió Franco.
- La fase 5 usa el enfoque A, por rondas, para que los turnos de una ronda compartan batch. Lo eligió Franco.
- La fase 2 usa el alcance C: chat en replay más páginas de sesiones. El observador en vivo se difiere porque toca el núcleo de decodificación y no enseña ningún concepto. Lo eligió Franco.
- Las sesiones llegan a la web por rutas de Python, y la página de chat muestra el estado por SSE y después el bundle en `RunViewer`. Lo eligió Franco.
- El chat store se lee sin modelo, para que los links de las sesiones funcionen offline. Decisión de Claude, aprobada en el diseño.
- `serving/` solo recibió `response_model`s. El revisor comprobó que el JSON que devuelve es idéntico antes y después [medido].
- Se mergearon #31 a #35 sin revisión del equipo, por pedido explícito de Franco. ADR-0015 sigue en `proposed`.

## Hallazgos

- [medido, en CPU] En el servidor real con el backend falso, los turnos de una misma ronda comparten `batch_id` cuando el `window_s` del worker les da tiempo (`tests/integration/agents/test_personas_scripted.py`).
- [medido, en CPU] En la prueba de humo, con sesiones reales escritas por el código de las fases 4 y 5 con modelos con guion, las 8 páginas de solo lectura respondieron 200. Un turno de chat posteado a través del rewrite de Next quedó en 202 mientras corría, terminó en ok y su bundle se abrió en el visor.
- [medido] Fast-dLLM v2 rechaza `max_new_tokens` que no sea múltiplo de 32 (el servidor responde 422).
- [medido] `pnpm build` se cortó la primera vez con un aviso de Next.js 16.4.2 sobre una vulnerabilidad de seguridad conocida, y en el segundo intento compiló. No se actualizó; está anotado en `open-questions.md`.
- [hipótesis] La lista de conceptos coincide con el programa de la materia. No está verificado.
- **Sin revisión humana del equipo:**
  - todo el código de las fases 1 a 5, ya en `main`;
  - las tareas de evaluación;
  - la lista de conceptos;
  - todas las conclusiones de este log.

## Archivos y ramas tocados

- Ramas: `fs/feat-simulated-users` (fase 5) y `fs/feat-agent-pages` (fase 2), ambas mergeadas en `main`. El log va en `fs/docs-engineering-session-log`.
- Commits:
  - fase 5: 02f2f87..269d9d6, más 40c52d1 (el log de la fase 4);
  - fase 2: b00d09a..8769742.
- PRs: #34 (fase 5) y #35 (fase 2). #31 a #35 están mergeados en `main`; el último merge es 91f5fbb.

## Problemas / bloqueos

- Nada corrió en GPU ni con un modelo real. El JavaScript del chat nunca se ejecutó en un navegador.
- El snapshot parcial de Qwen2.5-1.5B-Instruct sigue en la caché HF de Franco y hace fallar `test_ar_prompt_parity`, así que en la suite se lo deselecciona. Me negaron el permiso para borrarlo: lo tiene que borrar Franco.
- Me negaron un `rm -rf` dentro del scratchpad; usé un directorio nuevo en su lugar.
- Los menores diferidos están listados en los PRs #33, #34 y #35.

## Próximos pasos

- La prueba en GPU la corre una persona, preguntando antes: está en el prompt [[2026-11-26-franco-engineering-gpu-validation]].
- Contrastar la lista de conceptos con el programa de la materia.
- Escribir el entregable con evidencia real.
- Que el equipo revise ADR-0015 y el código ya mergeado.
- Decidir si se actualiza Next.js.
