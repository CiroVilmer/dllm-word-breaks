---
type: research
status: draft
created: 2026-12-09
updated: 2026-12-09
author: franco
written_by: claude-code
tags: [research, engineering, web, agents, demo]
stage: engineering
related: ["[[engineering-project]]", "[[2026-12-04-s004-demo-run]]", "[[2026-12-05-mcp-real-model]]", "[[open-questions]]"]
---

# Página "Cómo funciona": el flujo agéntico animado sobre un diagrama

> Diseño y nota de "research before doing" ([[ADR-0004-research-before-doing]]) para una página nueva de la web, pensada para el AI Fest. Franco eligió el enfoque y la lista de conceptos el 2026-12-09. **Nada de esta nota tiene revisión humana.** Lo marcado «(decisión de Claude)» lo puede corregir Franco.

## Para qué

En el AI Fest (stand y presentación) hay que explicar qué hicimos en la parte agéntica del proyecto a gente que no conoce el código. Hoy la web muestra los chats, las sesiones de agentes y una lista de conceptos (`/concepts`), pero no hay nada que cuente el sistema de punta a punta. La idea de Franco es una sección que muestre el flujo con un diagrama con flechas y una simulación de un chat, con el diseño de la web.

Éxito: alguien que mira la pantalla 1-2 minutos ve qué partes tiene el sistema, cómo viaja un mensaje y dónde aparece cada concepto de **nuestra lista** (Franco, 2026-12-09: "lo importante es la lista de conceptos nuestros"; no hace falta mapear el programa de la materia).

## Objetivos, no-objetivos, anti-objetivos

- Objetivos: un diagrama único del sistema; tres escenarios reproducibles paso a paso con datos **grabados reales**; los 11 conceptos de `src/dllm_planners/api/concepts.py` (tool, agent-loop, harness, mcp, memory-state, guardrails, human-in-the-loop, planning, evaluation, multi-agent, observability) ubicados en los pasos; funciona sin GPU ni internet (solo `serve.py` local).
- No-objetivos: correr modelos en vivo; un archivo de video (si Franco lo quiere, se graba la pantalla de esta página aparte); mapear el programa de la materia; rediseñar las otras páginas.
- Anti-objetivos (aunque "funcione" sería un fracaso): pasos inventados o datos de mentira presentados como reales; mostrar una aprobación humana que no ocurrió; esconder errores o respuestas malas (lo grabado se muestra tal cual, como en la demo del 12-04); lógica de dominio reimplementada en TypeScript (web/AGENTS.md).

## Restricciones

- Código de investigación solo se importa, nunca se edita (memoria [[engineering-project]]). Se puede tocar `src/dllm_planners/api/`, `web/`, tests de API y web, y un config nuevo de ingeniería.
- API de solo lectura, no carga modelos. Tipos de la web generados desde `web/openapi.json` (`export_openapi.py` + `pnpm gen:types`).
- Diseño: tokens de `web/src/app/globals.css` (tema violeta oscuro OKLCH, Geist), "Dirección visual" de [[2026-10-20-trace-viewer-design]], transiciones 140-200 ms con `--ease-out-quint`, siempre con `prefers-reduced-motion`.
- UI en castellano. Branch `fs/feat-how-it-works`.

## Qué existe (relevado 2026-12-09)

- Sesiones de agente: `transcript.jsonl` con eventos `start, model_input, model_output, plan, tool_call, tool_result, guard, end` (`agents/transcript.py`, `agents/loop.py`). La aprobación humana aparece como `guard {gate: "generate", number, approved}`; un rechazo además como `tool_result` con "denied by the human operator". `start.approve` dice qué puerta se usó. API: `/api/agent-sessions/{id}` (`api/sessions.py`, `session_routes.py`); ya etiqueta cada evento con conceptos (`concepts_for`).
- Sesiones de personas: `personas.jsonl` (`message, posted, reply, persona_end, swap, start, end`); cada `reply` tiene `request_id`, que lleva a la traza (`/api/chat-store/requests/{rid}/bundle`). Libs puras reutilizables: `lib/personas/replay.ts` (`buildTurns`), `lib/chat/live.ts` (`replayEvents`, `liveReduce`), `lib/chat/generation.ts` (`generationSummary`). Un bundle pesa ~0,5 MB.
- MCP: `runs/mcp-test/claude-calls.jsonl` (log de `ToolBox`: `{tool, input, duration_s, output|error, charged_gpu_s}` y líneas `budget_reset`/`_reconcile`, sin turnos ni timestamps), `runs/mcp-test/claude_mcp_run.json` (resultado final de `claude -p`: texto, `num_turns`, `total_cost_usd`; copiado desde el scratchpad el 2026-12-09), y su chat store en `runs/mcp-test/chat/`. Nada de esto lo sirve la API hoy; el concepto `mcp` no tiene ejemplos.
- Web: no hay componente de diagrama; el sidebar (`shell/Sidebar.tsx`) tiene "Explorar" y "Laboratorio"; `/concepts` no está en el sidebar a propósito.
- Huecos: ninguna sesión de agente grabada tiene `plan` ni aprobación (las de s004 usaron `--yes`). La sesión con aprobación por la web se graba en s004 el 2026-12-09 (ver [[engineering-project]]).

## Enfoques considerados

- **A. Un diagrama con tres escenarios (elegido por Franco).** Un solo diagrama del sistema; botones «Chat con personas», «Agente con aprobación», «Claude por MCP»; cada uno reproduce una sesión real encendiendo nodos y flechas, con burbujas de chat al costado y los conceptos del paso; abajo, los 11 conceptos con salto al paso donde aparecen. Cubre los 11 conceptos y cuenta el sistema completo; es el más trabajoso.
- B. Un solo escenario (el agente). Más rápido, pero deja afuera multiagente y MCP.
- C. Mini diagrama por tarjeta en `/concepts`. Se pierde la historia de punta a punta.

## Diseño

### Datos: un endpoint que arma los escenarios (Python)

`GET /api/walkthrough` devuelve `Walkthrough{scenarios: [Scenario], concepts: [ConceptRef]}`. La lógica de qué paso es cuál vive en Python (nuevo `src/dllm_planners/api/walkthrough.py`), que **lee** las sesiones con los lectores que ya existen y no inventa contenido:

- `Scenario{id, title_es, blurb_es, source{kind, session_id, path, recorded_at, model}, steps: [Step], missing: str|null}`.
- `Step{index, actor, edge: [from_node, to_node] | null, node, label_es, text|null, concepts: [id], request_id|null, ok: bool, raw_ref}`: `text` es lo que se ve en la burbuja (mensaje de la persona, plan, argumentos resumidos, respuesta); `request_id` permite animar la generación; `ok=false` marca errores y rechazos; `raw_ref` es el índice del evento original (para enlazar a la página de la sesión).
- Mapeo de eventos a pasos (decisión de Claude, ajustable):
  - Personas: `message` → persona→servidor de chat; `posted` → servidor→cola; `reply` → dLLM→servidor→persona (con `request_id`); `persona_end` → fin. Conceptos: los de `concepts_for`. Se muestra **un hilo** (una persona), no los 20.
  - Agente: `plan` → agente (nodo); `model_output` con tool_calls → agente→herramientas; `guard` con gate → herramientas→aprobación humana→herramientas (`approved` decide ok); `tool_result` de `generate` → herramientas→servidor→dLLM y vuelta (con `request_id`); `end` → evaluación si hay grade. Se omiten `model_input` (repite el historial).
  - MCP: cada línea del log → Claude→servidor MCP→herramientas (y →servidor→dLLM si es `generate`); errores con `ok=false`; el resultado final de `claude_mcp_run.json` como último paso (texto, turnos, costo). Conceptos: `mcp` + `tool` (+ `guardrails` si el error es de presupuesto o validación). Como el log no tiene turnos ni tiempos, los pasos van en orden de archivo y sin tiempos (se dice en `blurb_es`).
- Qué sesión usa cada escenario: un archivo nuevo `configs/walkthrough.yaml` (de ingeniería, no de investigación) con `persona: {session, persona}`, `agent: {session}`, `mcp: {calls, result, chat_dir}`. Rutas relativas a `--runs-dir`/dirs que ya recibe `serve.py`; para MCP, un flag nuevo `serve.py --walkthrough-config` (default `configs/walkthrough.yaml`). Si una sesión no está en disco, el escenario sale con `steps: []` y `missing` explicando qué falta; la página lo muestra, no se cae.
- Bundles de generación: el endpoint no los incluye (pesan). La página los pide al reproducir el paso, por `/api/chat-store/requests/{rid}/bundle`. Para MCP el chat store está en `runs/mcp-test/chat`: el endpoint de bundle hoy lee un solo chat dir; **pregunta abierta para el builder**: agregar un segundo chat dir de solo lectura o servir el bundle MCP por una ruta de walkthrough (`/api/walkthrough/bundle/{scenario}/{rid}`). Recomendado lo segundo (no cambia el chat store).
- Conceptos: `concepts` lista los 11 con, por concepto, los `(scenario, step)` donde aparece (calculado en Python).

### Página `/how-it-works` («Cómo funciona»)

- Server Component que carga `/api/walkthrough` y pasa los datos a un client component `WalkthroughPlayer`.
- Arriba: título, una línea de qué es, y los tres botones de escenario (pills grandes). Cada escenario muestra su fuente: «Sesión grabada el 4-dic en s004 · Qwen 7B + Fast-dLLM v2 1.5B · ver sesión completa →».
- Centro, dos columnas (en pantalla angosta, una):
  - Izquierda: **diagrama SVG** fijo con ~9 nodos: Persona simulada, Nuestro agente (Qwen), Claude, Servidor MCP, Herramientas + presupuesto, Aprobación humana (web), Servidor de chat (cola y batches), dLLM (Fast-dLLM v2), Trazas, Evaluación. Los nodos que el escenario no usa quedan atenuados. El paso actual enciende su nodo o flecha con un pulso que viaja por la flecha (CSS, `stroke-dashoffset`); con reduced motion, solo cambia el color.
  - Derecha: **chat simulado**: burbujas que aparecen paso a paso (persona/agente/Claude/herramienta/humano con estilos distintos). En un paso con `request_id` la burbuja de respuesta se arma revelando tokens por forward pass con `replayEvents` + `liveReduce` (reuso de `lib/chat/live.ts`), con un contador «forward pass N · k tokens en este paso».
- Abajo del reproductor: controles Reproducir/Pausa, Anterior/Siguiente, velocidad (0,5×-4×), barra de pasos clicable; y la descripción del paso actual con sus **chips de conceptos**.
- Sección final: los 11 conceptos como tarjetas compactas (nombre, definición corta de la API, botón «verlo en el flujo» que elige escenario y salta al paso). Un concepto sin pasos lo dice ("todavía no hay una sesión grabada que lo muestre").
- Modo stand (decisión de Claude): `?auto=1` reproduce en loop los tres escenarios uno tras otro, para dejarlo corriendo en una pantalla.
- Sidebar: nueva entrada «Cómo funciona» arriba de todo, en una sección «Proyecto» (decisión de Claude: es la puerta de entrada en el AI Fest).

### Tests

- Python: `tests/unit/test_api_walkthrough.py` con sesiones fixture chicas (persona, agente con `plan` + `guard` aprobado y uno rechazado, log MCP con error de presupuesto): pasos, aristas, conceptos, `ok`, escenario faltante.
- Web: lógica pura del reproductor (`lib/walkthrough/player.ts`: siguiente paso, salto por concepto, nodos activos del paso, loop del modo stand) con `node --test`.
- Verificación manual en el navegador con los datos de `runs/s004/` y `runs/mcp-test/`.

## Decisiones tras la revisión del builder (decisión de Claude, 2026-12-09)

- **MCP = solo el log de Claude** (`runs/mcp-test/claude-calls.jsonl`, 6 llamadas sin error). `calls.jsonl` es de un cliente scriptado: no se usa, porque presentarlo como Claude sería un dato falso. En el escenario MCP no aparece `guardrails` (sí en el del agente). El primer paso es la tarea, guardada en `configs/walkthrough.yaml` y mostrada como «Tarea (resumida de la nota del 2026-12-05)», porque el prompt literal no quedó guardado.
- **Selección de pasos**: cada evento real es un paso, salvo los errores idénticos consecutivos (misma herramienta y mismo mensaje), que se juntan en un paso con conteo («5 llamadas no ejecutadas: más de 4 por respuesta»). No se esconde ninguno. De las personas se muestra un hilo completo. La revelación de tokens va acelerada (todo el hilo en ~1 minuto a 1×) y la velocidad se puede ajustar.
- **Rutas**: `configs/walkthrough.yaml` tiene, para cada escenario, la sesión y su chat dir, con rutas relativas a la raíz del repo. Todos los bundles se sirven por `/api/walkthrough/bundle/{scenario}/{request_id}`, que lee el chat dir del escenario. Así no depende de con qué flags se levantó `serve.py`, ni de si tiene `--chat-model`.
- **Batches / multiagente**: cada paso de respuesta del dLLM trae `batch_peers` (cantidad y personas), sacado del record. El diagrama lo muestra en el nodo del servidor de chat («generado junto con 3 personas más»). El `Step` suma el campo opcional `batch: {size, peers: [persona]}`.
- **Si la sesión de agente con aprobación no sale bien**: el escenario apunta a la sesión del 12-04 y lo dice, pero queda afuera del loop del modo stand. La sesión nueva se copia a `runs/s004/agent-sessions/`.
- **Fuentes sin internet**: `next/font/google` baja Geist cuando arranca el servidor. Antes del evento hay que verificar que la página cargue con la red cortada; si no anda, se sirven las fuentes localmente con `next/font/local`.

## Fecha y máquina (Franco, 2026-12-09)

- El AI Fest es esta semana, antes del 13-12. El orden de entrega va por prioridad, y cada parte tiene que poder mostrarse sola:
  1. endpoint, diagrama, reproductor y escenario del agente;
  2. tarjetas de conceptos con salto al paso;
  3. escenario de personas, con la revelación de tokens y los batches;
  4. escenario MCP;
  5. modo stand (`?auto=1`) y la entrada en el sidebar.
- Corre en la laptop de Franco, que tiene los datos en `runs/s004/` y `runs/mcp-test/`.

## Lo que queda al builder

Coordenadas y estética del diagrama; nombres exactos de componentes y clases; tiempos de la animación; cómo resumir argumentos largos en una burbuja; si el reproductor precarga el bundle del paso siguiente.

## Preguntas abiertas

- La sesión de agente con aprobación por la web todavía no existe (se graba el 2026-12-09 en s004). Hasta entonces el escenario apunta a `20261204T191029693336Z-eval/new-run-tau` (sin plan ni aprobación), y la página lo dice.
- Si la sesión grabada sale mala (el agente no llega a pedir la segunda generación), hay que repetirla: el escenario no debe fingir la aprobación.
