---
type: research
status: draft
created: 2026-11-26
updated: 2026-11-26
author: franco
written_by: claude-code
tags: [research, engineering-project, agents, multi-agent]
stage: both
related: ["[[2026-11-25-dllm-agent-server]]", "[[2026-11-25-agent-loop-local-model]]"]
---

# Usuarios simulados sobre el servidor de chat (proyecto de ingeniería, fase 5)

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]), escrita antes del código. Ninguna persona la revisó todavía. Diseño: `specs/engineering_project/2026-11-26-phase5-simulated-users-design.md`, aprobado por Franco el 2026-11-26.

## Pregunta

¿Cómo hacemos que N personas, movidas por un modelo instruct local, conversen al mismo tiempo con el servidor dLLM? Lo que buscamos es medir la carga (espera en cola, tamaño de batch, throughput) y guardar las conversaciones. No es para el paper: Franco lo decidió el 2026-11-26.

## Qué existe (leído en el repo el 2026-11-26)

- **Servidor de chat** (`serving/`). El scheduler (`scheduler.next_batch`) agrupa los pedidos pendientes que tienen el mismo `DecodeSettings.batch_key()`, que es todo menos la semilla. El pedido más viejo espera hasta `window_s` a que se llene el batch.
  - Cada pedido terminado deja un `ServerRecord` con `batch_id`, `batch_peers`, `submitted_at`, `started_at`, `finished_at` y `status` (`serving/store.py`, `serving/worker.py`). Las métricas de carga salen de ahí sin tocar el servidor.
  - `/api/chat/info` devuelve `model_key` y `max_batch`.
- **Cliente HTTP** (`agents/client.py`, fase 3): `new_conversation`, `post_turn`, `wait_record` (hace polling mientras el servidor responde 202) y `bundle`. En el bundle, el texto y los tokens están en `result.output_text` y `result.totals.n_generated` (`trace/sample.py`).
- **Interfaz de modelo** (`agents/chat.py`, fase 4): `ChatModel.chat(messages, tools)` y el `count_tokens` opcional. `HFChatModel` carga desde la caché local y genera greedy [medido en los tests de la fase 4, en CPU con un loader falso].
- **Tests:** `tests/support/agent_fakes.make_server` levanta el servidor real sobre `FakeBackend`, sin modelo. `ScriptedChatModel` simula el modelo de chat.

## Reusar vs construir

- **Reusar:** el servidor sin cambios, `ServerClient`, `ChatModel`/`HFChatModel`, `Transcript` y los fakes de test.
- **Construir:**
  - personas: config YAML, prompt de sistema, roles invertidos y cierre con `[END]`;
  - orquestador por rondas con presupuesto;
  - cálculo de las métricas de carga a partir de los eventos de la sesión;
  - CLI `scripts/personas.py`.

## Enfoque elegido

Elegimos el enfoque A del diseño: **rondas**. En cada ronda, el modelo de personas escribe el mensaje de cada persona activa. Después se postean todos juntos y se esperan las respuestas. El servidor recibe hasta N pedidos a la vez y los batches de Fast-dLLM v2 se pueden llenar.

El planner es uno solo para toda la corrida, porque si cada persona usara otro, `batch_key()` partiría los batches.

## Fuentes externas

No hizo falta ninguna. Los roles invertidos solo cambian qué mensajes van como `user` y cuáles como `assistant` en el chat template de Qwen2.5, que ya medimos en [[2026-11-25-agent-loop-local-model]].

[hipótesis] Un modelo de 1.5B sostiene una persona durante pocos turnos antes de repetirse o salirse del rol. No está medido. Como la calidad de las conversaciones no se evalúa, la corrida no depende de eso.

## Preguntas abiertas

- ¿Entran juntos en la 4090 el modelo de personas de 1.5B y Fast-dLLM v2? No está medido, y lo tiene que correr una persona.

## Resultado (2026-11-26)

Implementado en la rama `fs/feat-simulated-users` según el plan `docs/plans/2026-11-26-engineering-phase5-simulated-users.md`:
- `agents/personas.py`, `agents/orchestrator.py` y `agents/load.py`;
- `scripts/personas.py run|load`;
- `configs/personas/starter.yaml`, con 4 personas (2 es, 2 en).

[medido, en CPU] Esto corre con un modelo con guion sobre el servidor real y el backend falso. Dos turnos de una misma ronda comparten `batch_id` cuando el `window_s` del worker les deja tiempo (`tests/integration/agents/test_personas_scripted.py`).

No se corrió en GPU ni con un modelo real. Ninguna persona lo revisó.
