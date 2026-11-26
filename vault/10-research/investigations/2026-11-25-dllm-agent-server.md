---
type: research
status: draft
created: 2026-11-25
updated: 2026-11-25
author: franco
written_by: claude-code
tags: [research, engineering-project, serving, agents, mcp, api]
stage: both
related: ["[[ADR-0012-trace-viewer-architecture]]", "[[ADR-0013-api-read-scope-results]]", "[[ADR-0015-interactive-server-and-agent-tools]]", "[[project-overview]]", "[[open-questions]]"]
---

# Servidor de inferencia de dLLMs con agentes (proyecto de ingeniería)

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Se escribe antes de cualquier código del proyecto de ingeniería. Ninguna persona revisó esta nota.

## Pregunta

Cómo construir, sobre el harness existente, un servidor local de inferencia de dLLMs que atienda muchas conversaciones a la vez, deje elegir el planner por pedido, muestre el revelado paso a paso con palabras rotas y no pierda datos, y sobre él una capa de tools (también por MCP) que use un agente investigador y, más adelante, usuarios simulados. Diseño aprobado por Franco: `specs/engineering_project/2026-11-25-dllm-agent-server-design.md`.

## Notas del vault y código existente consultados

- **Decisiones:** [[ADR-0012-trace-viewer-architecture]] (aceptado) ya prevé una **etapa 2** de la API local: "endpoints que crean pedidos multi-planner y los ejecutan en un único hilo de GPU (trabajos serializados) con un solo modelo residente, cargado a pedido y nunca al arrancar", en `127.0.0.1` [fuente: ADR-0012, "Decisión"]. [[ADR-0013-api-read-scope-results]] es el precedente de cómo ampliar una línea de alcance sin reemplazar el ADR-0012.
- **Consecuencia:** el diseño decía que el servidor chocaba con "No user-facing serving" (`ARCHITECTURE.md`). Leído el ADR-0012, el choque es menor: decodificar a pedido en local ya está aceptado. Lo nuevo es (1) agrupar pedidos concurrentes en un mismo trabajo de GPU, (2) conversaciones de varios turnos y (3) una superficie de tools/MCP para agentes. Eso va en [[ADR-0015-interactive-server-and-agent-tools]] (`proposed`).
- **Código (leído el 2026-11-25):**
  - `decoding/loop.py` `decode()` (batch 1, todos los modelos) y `decoding/batch_loop.py` `decode_batch()` (Fast-dLLM v2, batch estático, un planner y un `max_new_tokens` por llamada). Ninguno de los dos tiene callback por paso: devuelven el resultado al final.
  - La regla de refresco de la caché del sub-bloque es de todo el batch (`.any()`): los otros pedidos del batch pueden cambiar los tokens de uno [medido en el stub de CPU, docstring de `decoding/batch_records.py`].
  - `api/` (FastAPI 0.159.1, Starlette 1.9.0, uvicorn 0.54.0 en `uv.lock`; Python 3.11 en `.python-version`), `trace/` (traza v0), `metrics/broken_words.py`, `models/fake.py` y el stub del loop batched en `tests/integration/test_batch_loop_planner.py`.
  - `specs/comparison_experiment/worker/`: un agente autónomo (Claude) ya corrió el checkpoint 4; sirve de antecedente de límites y logs.
- **Búsqueda en el repo:** "inference server", "servidor de inferencia", "proyecto de ingeniería", "agentic" en `vault/`, `docs/`, `specs/`: sin resultados previos.

## Fuentes externas

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| SGLang, soporte de dLLMs (blog LMSYS, 2025-12-19) | https://lmsys.org/blog/2025-12-19-diffusion-llm | Bloques de difusión sobre chunked prefill; streaming **por bloque** (32 tokens por vez); `--dllm-algorithm` para estrategias de decodificación; batching "reviewing" en el roadmap; Fast-dLLM v2 como integración futura [fuente: secciones "Architecture" y roadmap, leído por un subagente] |
| dInfer (arXiv 2510.08666) | https://arxiv.org/abs/2510.08666 | Separa modelo, gestor de iteraciones de difusión, estrategia de decodificación y gestor de KV cache; estrategia enchufable. Repo: https://github.com/inclusionAI/dInfer [fuente: abstract solamente] |
| BlockServe (arXiv 2607.08930) | https://arxiv.org/abs/2607.08930 | Batching continuo a nivel de bloque: saca pedidos terminados en los bordes de bloque; orientado a inferencia offline [fuente: abstract solamente] |
| dLLM-Serve (arXiv 2512.17077) | https://arxiv.org/abs/2512.17077 | Memoria en serving de dLLMs; presupuesto de activaciones de logits; evaluado en RTX 4090. Repo: https://github.com/chosen-ox/dLLM-Serve [fuente: abstract solamente] |
| MCP Python SDK (docs v2) | https://py.sdk.modelcontextprotocol.io/ | `mcp` 2.3.0 en PyPI (2026-10-02); `MCPServer` + `@mcp.tool()`, esquema desde type hints/pydantic, salida estructurada por la anotación de retorno; transportes stdio y streamable HTTP (`/mcp`); montaje en Starlette con `mcp.session_manager.run()` en el lifespan; test en memoria con `mcp.Client(server)`; alta en Claude Code con `claude mcp add` [fuente: páginas tools, structured-output, run/asgi, testing, real-host, leídas por un subagente] |
| Claude API, tool use (docs de la skill `claude-api`, caché 2026-11-03) | https://platform.claude.com/docs | Loop: si `stop_reason == "tool_use"`, ejecutar las tools y devolver **todos** los `tool_result` en un solo mensaje de usuario; `strict: true` en las tools; `claude-opus-5-5` sin `budget_tokens` ni `tool_choice` forzado; Tool Runner del SDK como alternativa al loop manual [fuente: README Python y tabla de pitfalls de la skill] |

Lo leído de los papers es solo el abstract: cualquier detalle de su scheduling viene del texto completo, que no leímos.

## Qué existe

- **Reutilizar:** los loops (`decode()`, `decode_batch()`), los planners, la traza v0 y su writer, las métricas de palabras rotas, la app FastAPI de `api/` (patrón de rutas, validación de ids, OpenAPI) y el visor de `web/`, que ya anima trazas paso a paso.
- **No reutilizar un motor externo:** ninguno de los cuatro confirma Fast-dLLM v2 en código publicado ni planners intercambiables como los nuestros [fuente: tabla de arriba]; meter uno rompería la invariante "un loop dueño de los forwards".
- **Construir:** cola de pedidos, scheduler de micro-batches, conversaciones, persistencia del registro del servidor, stream de eventos (replay), capa de tools, servidor MCP, harness del agente.

## Enfoque elegido

- Fase 1 en `src/dllm_planners/serving/`: un worker de GPU único (un hilo, un modelo residente cargado a pedido, como pide el ADR-0012), una cola, y un scheduler que agrupa pedidos compatibles (mismo modelo, planner y `max_new_tokens`) en una llamada a `decode_batch()`. Un batch es un trabajo serializado más. `isolated: true` corre a batch 1.
- Streaming por **replay** (decisión de Franco): se decodifica completo y después se emiten los pasos grabados por SSE (`StreamingResponse` de Starlette con `text/event-stream`; no hace falta dependencia nueva [hipótesis: no probado en este repo]).
- Borde de bloque como punto natural para devolver filas terminadas: es la idea de BlockServe y la que habilitaría batching continuo más adelante [hipótesis: no evaluado para Fast-dLLM v2].
- Tools definidas una vez (pydantic) y expuestas por HTTP al agente y por MCP (`mcp` v2, streamable HTTP montado en la misma app o aparte).
- Agente (decisión de Franco, 2026-11-25: sin API paga): Claude Code conectado por MCP para desarrollo y demos, sin costo extra, y un loop propio contra una interfaz de modelo genérica, corrido con un modelo abierto local (candidato: `qwen2.5-7b-instruct-ar`, ya fijado en `configs/models.yaml`). La fuente de la API de Claude de la tabla queda como referencia del patrón del loop, no como dependencia.
- Dependencias nuevas a aprobar: `mcp` (fase 3). La fase 1 no agrega ninguna.

Descartados: adoptar SGLang o dInfer (no sirven Fast-dLLM v2 con nuestros planners), batching continuo en la fase 1 (`decode_batch()` no admite filas nuevas a mitad de corrida) y streaming en vivo en la fase 1 (cambia el contrato de los loops; va a la fase 2 en un PR propio).

## Preguntas abiertas

- ¿El equipo acepta [[ADR-0015-interactive-server-and-agent-tools]]?
- ¿Qué pide la materia (entregables, fecha, criterios)?
- ¿El modelo del agente (un 7B instruct) entra en la 4090 junto al servidor de dLLMs? Sin medir.
- Memoria: ¿qué batch entra con Fast-dLLM v2 1.5B en la 4090 con otros usando la GPU? Solo hay medición del 7B en la L4 (checkpoint 0) [hipótesis: el 1.5B entra con más margen].

## Fase 3: tools y servidor MCP (agregado el 2026-11-25)

- Plan: `docs/plans/2026-11-25-engineering-phase3-agent-tools.md`, corregido después de la revisión de Franco (`read_results` por idioma, `compare` con el cociente agrupado de los reportes, desvíos del spec registrados en el plan).
- Dependencia agregada con aprobación de Franco: `mcp==2.3.0`. Resolvió sin conflictos con el entorno [medido: `uv add`, 2026-11-25].
- API del SDK, leída en el código instalado y no en la doc: `MCPServer.add_tool(fn, name=, description=, structured_output=)`. El esquema sale de la firma de `fn`. En la v2 los campos del resultado van en snake_case (`input_schema`, `is_error`, `structured_content`) [medido: tests de `tests/unit/agents/test_mcp_server.py`].
- Los argumentos inválidos llegan por MCP con un error legible del SDK (por ejemplo, `Input should be 'threshold', 'topk' or 'threshold-prefix'`), pero el SDK los rechaza antes de llegar a `ToolBox`, así que no quedan en el log de llamadas [medido].
- Límites de Claude Code para una tool MCP: unas 28 h de reloj por defecto, `MCP_TOOL_TIMEOUT`, y 30 min de inactividad para servidores stdio [fuente: code.claude.com/docs/en/mcp, "Time limits on MCP tool calls", leído a través de un resumen; hay que volver a confirmarlo].
- Hallazgo: `bench/plan.py` `measured_wall_times` junta el `wall_s` de todas las corridas de `runs/` por clave de configuración. Por eso las corridas del chat no van en `runs/` y se leen por `/api/chat/requests/{rid}/bundle` [medido: lectura de `bench/plan.py:213`].
- `read_results("cp4-dllm-mgsm")` reproduce desde los datos commiteados 50522/28671 (es) y 49159/21853 (en) en `ptau0.9-b16` [medido: `tests/integration/agents/test_read_results_cp4.py`].
