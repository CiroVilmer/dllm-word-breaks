---
type: log
status: draft
created: 2026-10-20
updated: 2026-10-20
author: ciro
written_by: claude-code
tags: [log, harness, parity, fast-dllm-v2, fp16]
stage: 1
branch: "cv/feat-harness-core"
prompt: ""
related: ["[[fast-dllm-v2]]", "[[nfe]]", "[[open-questions]]", "[[H-001-co-reveal-broken-words]]", "[[2026-10-19-ciro-fast-dllm-v2-first-runs]]", "[[count-rule]]", "[[grouping-rule]]"]
---

# 2026-10-20 Paridad en GPU del harness contra el generate() oficial de Fast-dLLM v2

> Conclusiones sin revisión humana. Los tests y el smoke los corrió Ciro en su PC; el texto de esta nota lo redactó un agente a partir de lo que Ciro reportó. Nada de esto alimenta decisiones ni el paper todavía.

## Objetivo de la sesión

Cerrar la implementación del harness core y comprobar, en GPU, que reproduce el `generate()` oficial de [[fast-dllm-v2]] token por token y con el mismo NFE.

## Qué se hizo

- Se implementó el harness core según el plan `docs/plans/2026-10-19-harness-core.md` (10 tareas, rama `cv/feat-harness-core`). Suite de CPU: 278 tests.
- Ciro corrió en su RTX 2060 (fp16, Windows) el test de paridad `tests/gpu/test_parity_gpu.py` y un smoke de `scripts/run.py`.

## Resultados

### Test de paridad en GPU

Condiciones: n = 14 casos de generación (7 prompts × 2 valores de tau), greedy, fp16, `Fast_dLLM_v2_1.5B` @ `25093b6f63300adfd57f72145083c8a528fe4f16`. Resultado de pytest: 15 passed in 69.56 s. [medido: `tests/gpu/test_parity_gpu.py`, corrida de Ciro 2026-10-20]

"NFE harness" = forwards del harness por rol (prefill / decode / commit). "Forwards oficial" = llamadas a `forward` durante el `generate()` oficial.

| Caso | tau | n_prompt | Generados | stopped_by | NFE harness (por rol) | Forwards oficial |
|------|-----|----------|-----------|------------|-----------------------|------------------|
| chat-es-short | 1.0 | 27 | 15 | stop_token | decode 14, commit 1 | 15 |
| chat-es-short | 0.5 | 27 | 38 | length | decode 22, commit 2 | 24 |
| chat-es-medium | 1.0 | 32 | 72 | stop_token | decode 70, commit 2 | 72 |
| chat-es-medium | 0.5 | 32 | 81 | stop_token | decode 41, commit 2 | 43 |
| chat-en-long | 1.0 | 28 | 37 | length | decode 35, commit 2 | 37 |
| chat-en-long | 0.5 | 28 | 37 | length | decode 25, commit 2 | 27 |
| raw-20 | 1.0 | 20 | 45 | length | decode 43, commit 2 | 45 |
| raw-20 | 0.5 | 20 | 45 | length | decode 32, commit 2 | 34 |
| raw-32 | 1.0 | 32 | 65 | length | decode 63, commit 2 | 65 |
| raw-32 | 0.5 | 32 | 65 | length | decode 32, commit 2 | 34 |
| raw-40 | 1.0 | 40 | 1 | stop_token | prefill 1, decode 1 | 2 |
| raw-40 | 0.5 | 40 | 1 | stop_token | prefill 1, decode 1 | 2 |
| raw-64 | 1.0 | 64 | 65 | length | prefill 1, decode 62, commit 2 | 65 |
| raw-64 | 0.5 | 64 | 65 | length | prefill 1, decode 9, commit 2 | 12 |

En los 14 casos: los ids de salida del harness son iguales a los del `generate()` oficial token por token, y el NFE total del harness es igual a las llamadas a forward del oficial. [medido: ídem]

### Smoke de `scripts/run.py`

Condiciones: prompt "¿Por qué el cielo es azul? Respondeme en español", `--chat`, threshold 0.9, `--max-new-tokens 256`, fp16, n = 1. [medido: corrida de Ciro 2026-10-20]

- Prompt de 33 tokens, 95 tokens generados, NFE {prefill 1, decode 90, commit 2} = 93, 4.28 s de reloj, `stopped_by = stop_token`.
- El texto es idéntico al de la corrida manual fp16 del 2026-10-19 (incluido "azazul"), y el NFE total 93 coincide con el del diagnóstico manual a th=0.9 (sus 3 forwards sin máscara son el prefill más los 2 commits). Ver [[2026-10-19-ciro-fast-dllm-v2-first-runs]].
- Directorio de la corrida: `runs/20261020-010222-fast-dllm-v2-1.5b-threshold-0.9` (gitignored, local a la PC de Ciro). Es la primera traza completa utilizable para [[H-001-co-reveal-broken-words]].

## Decisiones

- Ninguna.

## Hallazgos

1. Paridad exacta en fp16 en la 2060: ids idénticos y mismo NFE en los 14 casos. [medido: ver tabla]
2. τ = 0.5 reduce el NFE respecto de τ = 1.0 con el mismo prompt (por ejemplo raw-64: 65 forwards contra 12). [medido: ver tabla, n = 1 por celda, greedy]
3. La rareza de los 32 tokens ocurre con un prompt de chat real: `chat-es-medium` tiene `n_prompt = 32` y no hay forward de prefill. [medido: ver tabla] Que eso afecte la calidad de la salida sigue siendo [hipótesis]. Ver la entrada correspondiente en [[open-questions]].
4. `raw-40`, sin chat template, emite `<|im_end|>` de inmediato (1 token generado); el código oficial hace lo mismo. [medido: ver tabla]

## Lo que NO prueba

- No se probó paridad en bf16.
- No se probó en otras GPUs ni con otros kernels (posibles casi-empates que cambien el argmax).
- Solo el planner nativo (threshold × co-reveal) tiene un oráculo oficial contra el cual comparar; los demás planners no tienen referencia.
- n = 14 casos de generación, un modelo, un revision.

## Archivos y ramas tocados

- Rama: `cv/feat-harness-core`.
- Commits: este log, [[open-questions]] y [[H-001-co-reveal-broken-words]] (línea de datos disponibles).
- PR: ninguno todavía.

## Problemas / bloqueos

- Ninguno.

## Próximos pasos

- Revisión final de la rama.
- Push y PR (pendiente del OK de Ciro).
- Paridad en bf16 en la 4090.
- Analizar la traza para [[H-001-co-reveal-broken-words]].
- Adapter de Qwen3-mdlm.
- Guía de uso y descarga de modelos en el README (pedida por Ciro, después del harness).
