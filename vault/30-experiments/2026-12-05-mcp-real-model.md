---
type: experiment
status: draft
created: 2026-12-05
updated: 2026-12-05
author: franco
written_by: claude-code
tags: [experiment, gpu, engineering, mcp, agents, laptop]
stage: engineering
hypothesis: "ninguna (prueba de integración del servidor MCP del proyecto de ingeniería; nunca datos del paper)"
model: "servidor fast-dllm-v2-1.5b (revisión pineada en configs/models.yaml) en la RTX 4060 Laptop de Franco (8 GB); agentes: un cliente MCP scriptado y Claude Code headless (claude -p)"
planner: "threshold-prefix × co-reveal, τ = 0,9 y 1,0, max_new_tokens 64 (32 en un caso)"
dataset: "tarea new-run-tau de configs/agent_eval/tasks.yaml"
commit: "8d927a2 + el arreglo de is_error (rama fs/fix-agent-review-bugs)"
result: "scripts/mcp_server.py funciona por stdio contra un modelo real: las 7 herramientas, el esquema estricto, run_id aceptado, presupuesto y --reset-budget. Claude Code como agente sobre el MCP resolvió new-run-tau y el evaluador corregido lo aprueba. Exploratorio, n = 1, sin revisión humana."
---

# 2026-12-05 Servidor MCP contra un modelo real

## Por qué

El inspector automático (2026-12-05) marcó el MCP como "parcial": nunca se había probado contra un modelo real, solo con el backend falso de los tests (ver [[2026-11-25-franco-engineering-agent-server]]). Franco pidió probarlo.

## Montaje

- `serve.py --chat-model fast-dllm-v2-1.5b --port 8001` con un chat store aparte (`runs/mcp-test/`, gitignored), en la laptop. El servidor de solo lectura del 8000 no se tocó.
- Cliente 1: script en Python con el SDK `mcp` 2.3.0 por stdio, que lanza `scripts/mcp_server.py --max-generations 3 --max-gpu-s 120 --reset-budget`.
- Cliente 2: `claude -p` con `--mcp-config` (solo para esa corrida, sin registrar el servidor en la configuración de Franco), `--strict-mcp-config` y solo las herramientas `mcp__dllm-tools__*`. Prompt: la tarea `new-run-tau` más "usá solo esas herramientas, max_new_tokens 64, decí de qué herramienta sale cada número, terminá con ANSWER:".

## Resultados `[medido]`

Cliente scriptado (`runs/mcp-test/calls.jsonl`):
- `list_tools` devuelve las 7 herramientas; `list_planners` informa el modelo real.
- `generate` τ 0,9 y τ 1,0: texto idéntico, 64 tokens, cortado por longitud. Un token por paso (`reveals_per_step {1: 65}`, confianza media 0,67): a este largo el 1.5B no co-revela con τ 0,9.
- `get_trace_summary` con el **run_id** y `compare` con dos run_ids: funcionan (arreglo del 2026-12-05).
- Un id inexistente devuelve el error con la pista de qué id pasar.
- `generate` con un campo mal escrito (`kk`) se rechaza por el esquema estricto y no se cobra.
- `read_results` lee `cp4-dllm-mgsm`.
- La cuarta generación con cupo 3 se rechaza: "budget spent: 3 of 3 generations (a person can restart the MCP server with --reset-budget)".
- **Problema encontrado y corregido:** los errores de las herramientas (presupuesto, 404) llegaban al cliente MCP como resultados exitosos (`is_error = False` con `{"error": ...}` adentro). Ahora son `is_error = True` con el mensaje.
- **Problema encontrado, sin corregir:** la primera generación se cobró 69 s de GPU porque el servidor carga el modelo dentro de ese trabajo (carga diferida). Con el presupuesto por defecto (600 s) no bloquea, pero infla `batch_gpu_s`. Ver [[open-questions]].

Claude Code como agente (sesión headless, 8 turnos, ~0,19 USD según su salida):
- Llamó a `budget_status`, `generate` ×2, `compare` y `get_trace_summary` ×2, todas sin error.
- Respuesta: ambos τ dan 1,0 tokens por forward de revelado, diferencia 0, texto idéntico; lo explica por la confianza media 0,67 < 0,9 y aclara que n = 1 y que los IC no sirven a n = 1.
- El evaluador del proyecto (corregido) sobre el log de llamadas: **pasa** (conclusión, trazabilidad y presupuesto).

## Límites

- n = 1 por configuración, un solo prompt, modelo 1.5B, 64 tokens. Nada de esto dice cómo co-revela el 7B ni sirve como dato del paper.
- La sesión de Claude Code se evaluó convirtiendo el log del MCP en eventos; no pasó por `agent.py eval`.
- No se probó la aprobación humana: el MCP la delega en el cliente (Claude Code pide permiso por herramienta; acá se autorizaron con `--allowedTools`).
- Sin revisión humana.
