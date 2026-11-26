---
type: log
status: active
created: 2026-11-26
updated: 2026-11-26
author: franco
written_by: claude-code
tags: [log, engineering-project, agents]
stage: both
branch: "fs/feat-agent-loop"
prompt: ""
related: ["[[2026-11-25-agent-loop-local-model]]", "[[2026-11-25-franco-engineering-phase4-agent-loop]]", "[[2026-11-25-dllm-agent-server]]"]
---

# 2026-11-26 Proyecto de ingeniería, fase 4: loop de agente propio

> Sesión que consumió el prompt [[2026-11-25-franco-engineering-phase4-agent-loop]].

## Objetivo de la sesión

Fase 4 del proyecto de ingeniería (spec `specs/engineering_project/2026-11-25-dllm-agent-server-design.md`). Es nuestro propio loop de agente sobre un modelo instruct local, y no usa API paga. Tiene que incluir guardrails en código, un gate de aprobación humana, transcripts y una evaluación sobre tareas con respuesta conocida.

## Qué se hizo

- Nota de investigación [[2026-11-25-agent-loop-local-model]], que describe el formato de tool calls de Qwen2.5 [medido: chat template del tokenizer, revisión a09a354].
- Plan aprobado por Franco: `docs/plans/2026-11-25-engineering-phase4-agent-loop.md`. Se ejecutó en la sesión, con TDD y una revisión final de un agente nuevo.
- Código en `src/dllm_planners/agents/`:
  - `chat.py`: interfaz `ChatModel`;
  - `qwen_format.py`: parser de `<tool_call>`;
  - `guards.py`: límites y gate CLI;
  - `transcript.py`: JSONL;
  - `loop.py`: loop ReAct explícito;
  - `hf_chat.py`: backend transformers, con carga solo desde la caché local salvo `--allow-download`;
  - `evaluation.py`: grader de conclusión, trazabilidad y presupuesto.
- CLI y tareas: `scripts/agent.py run|eval` y `configs/agent_eval/tasks.yaml` (3 tareas).
- La revisión final encontró 0 críticos y 6 importantes. Subí a importante un menor más, el de la coma decimal. Los 7 se arreglaron, cada uno con un test que primero falló. El detalle está en el PR #33.
- Suite: 3294 passed, 63 skipped, 92 deselected, 3 xfailed. `ruff check src scripts tests` da limpio [medido, en CPU].

## Decisiones

- Cuota gratis de 3 `generate`; después decide el gate humano, donde solo `y`/`yes` aprueba. Lo aprobó Franco.
- Los guardrails viven en `AgentLoop._execute`, para que el loop se lea fácil en la materia.
- La generación usa `models.ar.generate_greedy`, para evitar la fuga del `generation_config` que ya habíamos medido.
- La conclusión se evalúa con una línea final `ANSWER:`. Si solo se buscaran los números, una respuesta con la conclusión al revés aprobaría.
- Los números esperados tienen que aparecer en algún resultado de tool. Un número sin tool detrás cuenta como alucinación.
- Los 2 tests `test_ar_prompt_parity` se deseleccionaron, por un snapshot parcial de la caché HF que creó esta sesión. Ver "Problemas".

## Hallazgos

- El template de Qwen2.5 empareja las respuestas de las tools con las calls solo por posición, sin ids [medido: template]. Por eso los errores de bloques mal formados van después de los resultados válidos.
- En el historial, `arguments` tiene que ser un dict: si es un string, el template lo codifica dos veces [medido: template].
- No hay ningún resultado con un modelo real. Si el loop funciona con Qwen2.5-7B es [hipótesis] sin probar.

## Archivos y ramas tocados

- Rama: `fs/feat-agent-loop`, apilada sobre `fs/feat-agent-tools` (#32), que a su vez va sobre #31.
- Commits: 6d21eee..8663035 (9 commits).
- PR: #33.

## Problemas / bloqueos

- En la caché HF de Franco quedó un snapshot parcial de Qwen2.5-1.5B-Instruct, con solo `tokenizer_config.json`. Hace fallar 2 tests de paridad. Me negaron el permiso para borrarlo, así que lo tiene que borrar Franco: `rm -rf ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct`.
- Nada corrió en GPU. `tests/gpu/test_agent_hf_gpu.py` necesita los pesos, que pesan más de 2 GB, así que hay que preguntar antes de bajarlos.
- **Sin revisión humana del equipo:**
  - el código;
  - las tareas de evaluación;
  - la cuota de 3;
  - todas las conclusiones de esta sesión.

## Próximos pasos

- Fase 5: usuarios simulados (multiagente), según la sección 7 del spec.
- Revisión del equipo: ADR-0015 y los PRs #31, #32 y #33.
- Correr el eval con un modelo real en GPU. Lo corre un humano, preguntando antes.
