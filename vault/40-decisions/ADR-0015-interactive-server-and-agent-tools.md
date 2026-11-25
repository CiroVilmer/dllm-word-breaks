---
type: decision
status: proposed
created: 2026-11-25
updated: 2026-11-25
author: franco
written_by: claude-code
tags: [adr, api, serving, agents, mcp, engineering-project]
stage: both
supersedes: ""
related: ["[[ADR-0012-trace-viewer-architecture]]", "[[ADR-0013-api-read-scope-results]]", "[[2026-11-25-dllm-agent-server]]"]
---

# ADR-0015: La etapa 2 de la API local agrupa pedidos concurrentes, guarda conversaciones y expone tools para agentes

> Un ADR `accepted` no se edita. Si cambia la decisión, se crea un ADR nuevo con `supersedes` y el viejo pasa a `superseded`.

## Contexto

[[ADR-0012-trace-viewer-architecture]] (aceptado) define una etapa 2 de la API local: endpoints que crean pedidos multi-planner y los ejecutan en un único hilo de GPU, con trabajos serializados y un solo modelo residente cargado a pedido, en `127.0.0.1`. El proyecto de ingeniería (diseño en `specs/engineering_project/2026-11-25-dllm-agent-server-design.md`, investigación en [[2026-11-25-dllm-agent-server]]) necesita tres cosas que el ADR-0012 no dice:

1. varias conversaciones a la vez, con pedidos compatibles agrupados en una sola llamada a `decode_batch()` (Fast-dLLM v2);
2. conversaciones de varios turnos guardadas junto a las trazas;
3. una superficie de tools para agentes (HTTP y MCP), que usa un agente desde otro proceso: Claude Code por MCP, o un loop propio con un modelo abierto local (sin API paga).

## Opciones consideradas

1. **Ampliar la etapa 2 del ADR-0012** con esas tres cosas, mismo proceso y mismas reglas (local, sin auth, un hilo de GPU, modelo cargado a pedido). Pros: un solo servidor y un solo contrato; reutiliza `api/` y la traza. Contras: la app crece y deja de ser solo de lectura.
2. **Un servidor aparte para el proyecto de ingeniería**, sin tocar `api/`. Pros: el visor no cambia. Contras: dos servidores que cargan modelos y dos contratos sobre los mismos `runs/`.
3. **Usar un motor externo (SGLang, dInfer).** Contras: ninguno confirma Fast-dLLM v2 con planners intercambiables [fuente: [[2026-11-25-dllm-agent-server]]], y rompe la invariante "un loop dueño de los forwards".

## Decisión

Opción 1, propuesta por Franco.

- Un **batch es un trabajo serializado**: el único hilo de GPU corre un batch por vez. El scheduler junta pedidos con el mismo modelo, planner y `max_new_tokens`. Un pedido con `isolated: true` corre solo, a batch 1.
- Cada generación es una corrida normal (traza v0 y manifest). El registro del servidor guarda además conversación, turno, espera en cola e ids de los otros pedidos del batch, porque la composición del batch puede cambiar los tokens (regla de refresco `.any()`).
- Las tools se exponen por HTTP y por MCP, solo en `127.0.0.1`. Ningún número del servidor es resultado del paper: los resultados siguen saliendo de `scripts/bench.py` y `speed/`.
- Sin auth, sin acceso desde otra máquina. Ninguna escritura fuera de la carpeta de corridas del servidor.

## Consecuencias

- `ARCHITECTURE.md` ("No user-facing serving", invariantes de `api/`) y `web/AGENTS.md` describen el alcance nuevo.
- Dependencia nueva, a aprobar según `AGENTS.md`: `mcp` (tools por MCP). Sin SDK de API paga. La fase 1 no agrega ninguna.
- Un batch con más pedidos tarda más y bloquea el hilo de GPU mientras corre.
- La GPU sigue retenida mientras haya un modelo cargado. En la 4090 compartida el servidor se prende a mano para demos y se apaga después.
- `[hipótesis]` Que el 1.5B entre con batches útiles en la 4090 compartida no está medido.

## Estado

`proposed`, 2026-11-25. Franco aprobó escribirlo en el diseño del proyecto; falta la revisión del equipo.
