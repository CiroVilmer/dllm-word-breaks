---
type: map
status: active
created: 2026-12-05
updated: 2026-12-12
author: franco
written_by: claude-code
tags: [map, engineering-project, agents, mcp, personas, demo]
stage: both
related: ["[[project-overview]]", "[[2026-12-05-mcp-real-model]]", "[[2026-12-04-s004-demo-run]]", "[[2026-11-25-dllm-agent-server]]", "[[2026-12-09-how-it-works-page]]", "[[2026-12-09-benchmarks-overview]]", "[[2026-12-10-franco-ai-fest-prep]]", "[[2026-12-10-stand-comparator-and-viewer]]"]
---

# Proyecto de ingeniería: servidor de dLLMs con agentes (cierre, 2026-12-05)

> Mapa de contenido. Resume qué se construyó, qué se probó con modelos reales, qué encontró la inspección automática y qué queda abierto. Todo es exploratorio y nunca dato del paper. Ninguna conclusión de este mapa fue revisada por una persona: lo escribió Claude Code a pedido de Franco.

## Qué cubre

El entregable de la materia de IA agéntica: un servidor local de dLLMs (Fast-dLLM v2) con trazas, herramientas para agentes expuestas por MCP y por un loop propio, usuarios simulados (personas), evaluación y una web que muestra todo. El proyecto de investigación no se modificó: el código de investigación (decodificación, runner, trace, bench, métricas) solo se importa `[medido: git log, inspección del 2026-12-05]`.

## Fases y notas

| Fase | Qué es | Diseño / investigación | Log |
|---|---|---|---|
| 1 | Servidor de chat sobre el harness (`serve.py --chat-model`), store de chat, batching | [[2026-11-25-dllm-agent-server]], ADR-0015 (propuesto) | [[2026-11-25-franco-engineering-agent-server]] |
| 2 | Páginas Chat, Agentes, Personas, Conceptos | [[2026-11-26-chat-and-agent-pages]] | [[2026-11-26-franco-engineering-simulated-users-and-pages]] |
| 3 | Herramientas (`agents/tools.py`) y servidor MCP (`scripts/mcp_server.py`) | [[2026-11-25-dllm-agent-server]] | [[2026-11-25-franco-engineering-agent-server]] |
| 4 | Loop de agente propio con Qwen2.5-7B, aprobación humana, límites, evaluación | [[2026-11-25-agent-loop-local-model]] | [[2026-11-26-franco-engineering-agent-loop]] |
| 5 | Usuarios simulados (personas), orquestador, `--swap-models` | [[2026-11-26-simulated-users]] | [[2026-11-26-franco-engineering-simulated-users-and-pages]] |
| Demo | Corridas en s004, repetición de conversaciones, marcas de fallas | [[2026-12-04-s004-demo-replay]], [[2026-12-04-reply-failure-flags]] | log del 2026-12-04 (rama `fs/docs-vault-s004-session`) |

## Pruebas con modelos reales `[medido]`

- **Personas en s004** (RTX 4090, 2026-12-04, [[2026-12-04-s004-demo-run]]): servidor Fast-dLLM v2 7B y personas Qwen2.5-7B, turnándose la GPU con `--swap-models`. Cuatro corridas (8 + 93 + 90 + 91 respuestas) sin errores ni respuestas faltantes. Pico de 18,4 GB con tope 256 y 20,5 GB con tope 512.
- **Agente propio en s004** (2026-12-04): Qwen2.5-7B contra el servidor 1.5B, `agent.py eval --yes`. Con el evaluador original pasaba 2 de 3; con el corregido pasa **1 de 3**: `new-run-tau` afirmaba resultados de `compare` cuando todas sus llamadas habían fallado.
- **MCP con modelo real** (laptop RTX 4060, 2026-12-05, [[2026-12-05-mcp-real-model]]): `scripts/mcp_server.py` por stdio contra Fast-dLLM v2 1.5B.
  - Un cliente scriptado ejercitó las 7 herramientas, el esquema estricto, los ids, el presupuesto y `--reset-budget`.
  - Claude Code headless como agente resolvió `new-run-tau` y **el evaluador del proyecto lo aprueba**.
  - Esa prueba encontró un bug, ya corregido: los errores de las herramientas no llegaban como `is_error`.
- **Marcas de fallas** (tope 512): 56 de 91 respuestas con alguna marca, más 10 de 93 mensajes de persona que copian al modelo. Las marcas vienen de detectores automáticos, sin anotación humana: no son una tasa de error.

## Conceptos de IA agéntica

Fuente: `src/dllm_planners/api/concepts.py` (página `/concepts`). Las definiciones se corrigieron el 2026-12-05 para no afirmar más de lo que hay.

| Concepto | Estado | Evidencia |
|---|---|---|
| Tool / function calling | implementado y usado con modelos reales | `agents/tools.py`; s004, MCP |
| Loop de agente | implementado; es de la familia ReAct, sin razonamiento explícito obligatorio | `agents/loop.py`; s004 |
| Harness | implementado | `loop.py`, `orchestrator.py` |
| MCP | implementado y **probado con modelo real y con Claude Code como agente** | [[2026-12-05-mcp-real-model]] |
| Memoria / estado | solo dentro de la sesión; no hay memoria entre sesiones | `loop.py` |
| Guardrails | en código: presupuestos con lock, límites de turnos y tokens, herramientas permitidas | `guards.py`, `tools.py` |
| Humano en el loop | implementado y testeado en CPU; **no aparece en ninguna sesión real grabada** (s004 corrió con `--yes`) | `guards.py`, `serving/approvals.py` |
| Planificación | mínima: el prompt la pide y se guarda el primer turno; 0 eventos `plan` en s004 | `loop.py` |
| Evaluación | 3 tareas; verifica conclusión, trazabilidad (que las herramientas citadas hayan respondido sin error) y presupuesto | `evaluation.py`, `configs/agent_eval/tasks.yaml` |
| Multiagente / usuarios simulados | orquestador con N personas sobre un mismo servidor (las personas no interactúan entre sí) | `orchestrator.py`; s004 |
| Observabilidad | transcripts, log de llamadas, trazas paso a paso, métricas de carga | `transcript.py`, `load.py`, la web |

## Inspección automática y correcciones (2026-12-05)

Un subagente inspector (solo lectura) revisó el proyecto. Todos sus hallazgos se corrigieron en la rama `fs/fix-agent-review-bugs` (commits `8d927a2`, `2a3a06f`, más el commit de documentación):

1. La evaluación aprobaba una afirmación falsa → `must_call` y el chequeo de herramientas acreditadas.
2. El agente confundía `run_id` con `request_id` → las herramientas de lectura aceptan los dos.
3. Un timeout gastaba todo el presupuesto de GPU → se cobra provisoriamente y se corrige al tiempo real; la espera por defecto bajó de 600 a 300 s.
4. El presupuesto del MCP no se reiniciaba nunca → `scripts/mcp_server.py --reset-budget`.
5. Carrera en la aprobación web → se lee el estado del servidor después del plazo; el veredicto de la cola manda.
6. La etiqueta de bucles no coincidía con el resaltado → reporta la unidad repetida y une las repeticiones solapadas.
7. Un corte con `--swap-models` dejaba el modelo cargado → toda corrida termina con los dos modelos liberados, y mientras la persona usa la GPU el servidor rechaza trabajos en vez de recargar (`POST /api/chat/model/release?hold=`).
8. (Prueba MCP) Los errores de las herramientas llegaban como éxito → `is_error = True`.

## Página "Cómo funciona" (2026-12-09, actualizada 2026-12-10)

La web tiene `/how-it-works` (barra lateral, sección "Proyecto"): repite paso a paso tres sesiones grabadas sobre un diagrama del sistema, con los conceptos de cada paso y la revelación del dLLM por forward pass. `?auto=1` es el modo stand (loop automático; tras un clic se reanuda solo a los 60 s sin actividad, reintenta generaciones fallidas y se recarga si la API no responde). Diseño y decisiones: [[2026-12-09-how-it-works-page]].

- Agente: sesión `20261210T024932718581Z-eval/new-run-tau` (s004 labo-20, Qwen2.5-7B + Fast-dLLM v2 1.5B), regrabada con el loop que recorta respuestas (`5030ff4`); 3 llamadas, 0 errores `[medido: n = 1, sin revisión humana]`. Reemplaza a `20261210T010003055036Z-eval` (34 errores de 39 llamadas). Aprobación humana real, escrita por Franco en la terminal (`--approve-via cli`): la red del laboratorio no deja que la web llegue a s004 (el gateway rechaza el reenvío de puertos y la VPN no enruta del laboratorio al cliente) `[medido: log [[2026-12-10-franco-ai-fest-prep]]]`. Evaluación: pasó. El agente no escribió un plan; la nota del escenario lo dice.
- Chat con personas: sesión del 2026-12-04 en s004.
- Claude por MCP: solo las llamadas reales del log de Claude del 2026-12-05.
- Revisión final de toda la rama (12 hallazgos corregidos, re-revisión limpia) hecha por subagentes; Franco vio la página en el navegador el 2026-12-10 y le gustó (no es revisión del código).

## Benchmarks en formato paper (2026-12-09)

`/benchmarks` muestra los resultados de los experimentos como en un paper (tablas y figuras numeradas, fuente al pie). Si falta el dataset local (FLORES+ es gated), la API cae a los `report.json` commiteados. Franco aprobó los resultados mostrados ("todo esto esta aprobado por humanos", 2026-12-09); el registro vive en `src/dllm_planners/api/approvals.yaml` y no toca ningún `HUMAN_APPROVED`. Diseño: [[2026-12-09-benchmarks-overview]].

## Nemotron 3B y el LoRA español en la demo (2026-12-12)

Archivo de demo v3.1 (`~/Downloads/dllm-demo-runs-20261212-v3.1.tar.gz` en el laptop de Ciro, con su guía): corridas grabadas de Nemotron con y sin LoRA (M0/M1/M2) en MGSM y en prosa, y palabras rotas con top-k k = 4. Funciona sobre `main` sin cambios de código. La rama `cv/feat-nemotron-demo` suma comparar base y LoRA en la misma línea de tiempo (no está en `main`). Investigación: [[2026-12-11-nemotron-demo]]; sesión: [[2026-12-12-ciro-nemotron-demo]]. Sin revisión humana.

## Qué queda abierto

- Nadie revisó todavía el código, las notas ni los conteos del proyecto de ingeniería.
- La lista de conceptos nunca se comparó con el programa de la materia (ver [[open-questions]]).
- El modo stand sin internet no se probó; el stand del AI Fest tiene internet (Franco, 2026-12-10), así que no bloquea.
- La sesión del agente no tiene evento `plan` (Qwen 7B ignora la instrucción en las dos grabaciones del 10-dic).
- labo-s004-18 conserva `/scratch/fsandri/dllm` (pesos del 10-dic): el gateway no volvió a asignar ese nodo para borrarlo.
- La primera generación se cobra la carga del modelo (69 s con el 1.5B en la laptop).
- Elegir con Ciro las conversaciones para la demo del 2026-12-12 ([[2026-12-04-franco-demo-selection-and-review]]).
- `runs/s004/` y `runs/mcp-test/` existen solo en la laptop de Franco; respaldo del 2026-12-10 en `~/backups/dllm-demo-runs-20261210.tar.gz` (17 MB, copia en Descargas de Windows), falta subirlo a un lugar compartido.

## Cómo mostrarlo

- Repeticiones: `uv run python scripts/serve.py --runs-dir runs/s004/chat/runs --chat-dir runs/s004/chat --persona-sessions-dir runs/s004/persona-sessions --agent-sessions-dir runs/s004/agent-sessions` y `pnpm --dir web dev`, después `/personas` o `/compare`. Sin `--runs-dir`, Corridas y Comparar no muestran las corridas de s004.
- En el stand conviene la versión de producción (`pnpm --dir web build` y `pnpm --dir web start` en lugar de `dev`): no muestra el ícono ni los avisos de desarrollo de Next.
- Comparar lista las preguntas y abre un planner por columna, con el mismo tope de tokens ([[2026-12-10-stand-comparator-and-viewer]]).
- MCP en vivo: `uv run python scripts/serve.py --chat-model fast-dllm-v2-1.5b`, después `claude mcp add dllm-tools -- uv run python scripts/mcp_server.py` (o `--mcp-config` para una sola corrida, como en [[2026-12-05-mcp-real-model]]).
