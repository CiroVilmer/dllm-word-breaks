---
type: research
status: draft
created: 2026-11-25
updated: 2026-11-26
author: franco
written_by: claude-code
tags: [research, engineering-project, agents, tool-calling, qwen]
stage: both
related: ["[[2026-11-25-dllm-agent-server]]", "[[ADR-0015-interactive-server-and-agent-tools]]", "[[2026-10-27-ar-baselines-harness]]"]
---

# Loop de agente propio con un modelo local (proyecto de ingeniería, fase 4)

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Se escribió antes del código de la fase 4, y ninguna persona la revisó todavía.

## Pregunta

¿Cómo hacemos que un modelo abierto local (sin API paga) use las tools de la fase 3 (`ToolBox.call`) en un loop explícito, con guardrails en código, transcript completo y evaluación con respuestas conocidas? Concretamente:
- ¿cómo escribe las tool calls el modelo?
- ¿cómo las parseamos sin romper el loop?
- ¿qué modelo usamos si el 7B no entra en la GPU?

## Notas y código consultados

- Diseño: `specs/engineering_project/2026-11-25-dllm-agent-server-design.md`, "Phase 4". Fija:
  - la interfaz `chat(messages, tools)`;
  - el loop explícito;
  - guardrails de turnos, tokens, presupuesto, lista de tools y aprobación humana después de una cuota gratis;
  - plan inicial y reporte final con run ids;
  - transcript;
  - evaluación.
- Fase 3: `src/dllm_planners/agents/tools.py`.
  - `TOOLS` trae nombre, descripción y modelo pydantic (`json_schema()`) de cada tool.
  - `ToolBox.call(name, arguments)` devuelve siempre un dict; los errores vuelven como `{"error": ...}`.
  - El presupuesto se cobra de forma atómica.
- Carga AR: `src/dllm_planners/models/ar.py` `load_ar()` usa `AutoTokenizer` y `AutoModelForCausalLM` en el revision fijado de `configs/models.yaml`, y devuelve un modelo del harness de trazas. Para chat libre alcanza con el tokenizer, el modelo y `generate`.

## Fuentes y mediciones

| Qué | Fuente | Resultado |
|-----|--------|-----------|
| Formato de tools en el prompt | `chat_template` de `Qwen/Qwen2.5-7B-Instruct` en el revision `a09a354…`, leído de la caché local | Las tools van en el system como JSON dentro de `<tools></tools>`. El modelo tiene que responder con `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>`, una por call. El resultado vuelve como turno `user` con `<tool_response>…</tool_response>`. Varias respuestas seguidas se juntan en un mismo turno `user`. [medido: render con `apply_chat_template(tools=...)`, transformers 4.57.6] |
| Historial con tool calls | el mismo render | `arguments` tiene que ser un **dict**. Si es string, el template lo vuelve a codificar (`"arguments": "{\"experiment\":...}"`) y el modelo ve un formato distinto del que se le pide. [medido] |
| Token de fin | el mismo tokenizer | `<|im_end|>` = 151645 = `eos_token_id` [medido] |
| Fallback chico | `chat_template` de `Qwen/Qwen2.5-1.5B-Instruct` en el revision `989aa79…` (`qwen2.5-1.5b-instruct-ar`) | Template **idéntico** al del 7B [medido: comparación de strings], así que el parser y el render sirven para los dos. |
| Fiabilidad y parseo | Qwen docs, "Function Calling" (https://qwen.readthedocs.io/en/latest/framework/function_call.html), secciones "vLLM > Tool Calls and Tool Results" y "Finally" (leída por un subagente; la página trata de Qwen3, no de Qwen2.5) | Recomienda el formato estilo Hermes y avisa que puede haber "corner cases where tool calls are generated but they are malformed and cannot be parsed", por lo que conviene parsear uno mismo. Hay que estar preparado para que el modelo no siga el protocolo. Admite varias tool calls por turno, que se ejecutan en el orden generado. La página no trae ningún parser ni regex. [fuente] |

Pesos: en la caché local hay solo el tokenizer del 7B (11 MB). Los pesos del 7B (unos 15 GB en bf16) y los del 1.5B (unos 3 GB) hay que bajarlos, y los dos pasan el umbral de 2 GB de `AGENTS.md`, así que se pide permiso antes. [hipótesis: tamaños estimados por número de parámetros, no medidos]

## Qué existe y qué construimos

- **Reutilizamos:**
  - `ToolBox` (validación, presupuesto, log de llamadas);
  - `TOOLS`, para armar las definiciones del prompt;
  - el registro de modelos y el patrón de `load_ar` (revision fijado, dtype).
- **No reutilizamos:**
  - Qwen-Agent ni vLLM, que son dependencias nuevas y esconden el loop que queremos mostrar;
  - el Tool Runner de la API de Claude, que es pago.
- **Construimos:**
  - el parser de `<tool_call>`;
  - un backend HF con `generate` greedy;
  - el loop;
  - los guardrails;
  - la puerta de aprobación por CLI;
  - el transcript;
  - la evaluación;
  - un modelo guionado para testear en CPU.

## Enfoque elegido

- Parser propio, tolerante a fallas:
  - busca los bloques `<tool_call>…</tool_call>` con una regex no codiciosa;
  - hace `json.loads` de cada uno;
  - exige `name` string y `arguments` objeto.
- Un bloque roto (JSON inválido, sin cierre, campos que faltan) no corta el loop: vuelve al modelo como `{"error": "malformed tool call: ..."}` para que corrija. Es el mismo principio de la fase 3, errores como datos.
- Decodificación greedy y determinista, con semilla registrada, como pide el repo. [hipótesis: greedy puede caer en repeticiones; Qwen muestra temperature 0.7 en su ejemplo, pero no lo presenta como recomendación]
- El modelo del agente corre en su propio proceso, separado de `serve.py`. Que el 7B y Fast-dLLM v2 1.5B entren juntos en la 4090 no está medido. El fallback es el 1.5B, o correrlos en tiempos distintos.

## Preguntas abiertas

- ¿Elige bien las tools un 7B? ¿Y un 1.5B? [hipótesis: peor que un modelo de frontera; se mide con la evaluación]
- ¿Entran los dos modelos en la 4090 compartida? Sin medir.
- ¿Cuántas generaciones gratis antes de pedir aprobación? El spec dice "una cuota chica" sin número.

## Resultado (agregado el 2026-11-26)

- Plan: `docs/plans/2026-11-25-engineering-phase4-agent-loop.md` (aprobado por Franco, con sus desvíos del spec registrados). Rama `fs/feat-agent-loop`, apilada sobre `fs/feat-agent-tools`.
- Construido en `src/dllm_planners/agents/`: `chat.py`, `qwen_format.py`, `hf_chat.py`, `guards.py`, `loop.py`, `transcript.py` y `evaluation.py`. Se lanza con `scripts/agent.py run|eval`; las tareas están en `configs/agent_eval/tasks.yaml`.
- `hf_chat.py` genera con `models.ar.generate_greedy`, para que no se cuele el `generation_config.json` del repo del modelo (la fuga medida en `tests/oracle/test_ar_tiny_parity.py`).
- Un agente guionado resuelve la tarea 1 sobre los resultados commiteados de `cp4-dllm-mgsm`, y el evaluador la aprueba en las tres dimensiones. [medido: `tests/integration/agents/test_eval_scripted.py`, CPU, modelo guionado, no un modelo real]
- **Sin medir:** cómo se porta un modelo real. El test de GPU (`tests/gpu/test_agent_hf_gpu.py`) quedó escrito y nadie lo corrió.
