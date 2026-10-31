---
type: log
status: active
created: 2026-10-31
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [log, ar-baseline, literature, paper-summaries, benchmarks, harness, flops]
stage: both
branch: "cv/docs-wrapup-cost-metrics-models"
prompt: "[[2026-10-31-ciro-cost-metrics-and-new-models]]"
related: ["[[2026-10-27-ar-baselines-harness]]", "[[runbook-ar-baselines]]", "[[2026-10-28-ar-laptop-smoke]]", "[[2026-10-31-harness-cost-metrics-audit]]", "[[2026-10-31-dllm-candidates-for-harness]]", "[[2026-10-31-bilingual-benchmarks]]", "[[2026-10-28-franco-issues-12-14-handoff]]"]
---

# 2026-10-31 Baselines AR, literatura, resúmenes de papers y auditoría de métricas de costo

## Objetivo de la sesión

Responder al feedback del profesor: baselines AR del mismo tamaño por familia, solo benchmarks estándar, carpeta de papers con contexto limpio, y medir calidad vs velocidad (issue #12) y OOV antes de comparar planners. Después: investigar benchmarks EN/ES, qué dLLMs agregar y si el harness mide el costo como piden los papers.

## Qué se hizo

- `literature/`: índice de papers de dLLMs, `scripts/fetch_literature.py`, PDFs fuera de git (84 tras la poda).
- Baselines AR en el harness (PR #15, mergeado): `qwen3-0.6b-ar`, `qwen2.5-1.5b-instruct-ar`, `qwen2.5-7b-instruct-ar`, `llama-3-8b-instruct-ar`; `scripts/speed_ar.py`; [[runbook-ar-baselines]]. Resultado de laptop en [[2026-10-28-ar-laptop-smoke]].
- `literature/paper-summaries/`: 7 resúmenes de estudio en inglés con figuras (Kim 2510.04146, Peng 2510.18480, Fayyaz 2610.25835, Fast-dLLM 2505.22618, DUS 2506.19037, ParallelBench 2510.04767, Sakurai 2610.31576), cada uno revisado contra el PDF por un segundo agente (Sonnet, high) y con sus correcciones aplicadas.
- Tres investigaciones en paralelo con subagentes de solo lectura, guardadas como [[2026-10-31-bilingual-benchmarks]], [[2026-10-31-dllm-candidates-for-harness]] y [[2026-10-31-harness-cost-metrics-audit]].

## Decisiones

- Figuras de papers con licencia NC/ND se incluyen en los resúmenes porque el repo es privado; si se hace público, se borran esas carpetas `figures/` (decisión del humano; anotado en `literature/paper-summaries/README.md`).
- Benchmarks EN/ES: MGSM, IFEval/IFEval_es, MMLU-ProX lite, FLORES+ en↔es (el humano: "Si, vamos con eso"). Instrucciones en el idioma nativo de cada condición: propuesto, no confirmado.
- Próxima sesión: adaptar el harness para medir el costo que haga falta y agregar SDAR y/o Nemotron-Diffusion, después de re-verificar con subagentes que cada agregado valga la pena (pedido del humano).
- Sin ADR para el protocolo de velocidad por ahora (el humano: "no aún").
- Regla de conteo de tokens y referencia AR: sin decidir (propuestas en [[2026-10-31-harness-cost-metrics-audit]]).

## Hallazgos

- El harness cuenta NFE en el loop, pero no tiene tiempo real válido para dLLMs, ni batch para dLLMs, ni FLOPs. `[fuente: auditoría de código del subagente; sin revisión humana]`
- `FlopCounterMode` no cuenta la atención con SDPA en CPU (0.749 a 512 tokens); con eager coincide exacto con la fórmula analítica. `[medido: subagente, CPU, modelo aleatorio chico]`
- El punto 5 del issue #12 exagera a Peng et al. (p. 4: FLOPs por token es una sugerencia). `[fuente: Peng p. 4, vía subagente]`
- Nemotron-Labs-Diffusion-8B: difusión por bloques de 32, AR y auto-especulación con los mismos pesos, requiere transformers ≥ 5.0. `[fuente: config.json y model card en HF]`
- Los jueces de los resúmenes encontraron errores reales (lecturas de gráficos, sobre-afirmaciones, un link de código que el resumen decía que no existía); todo corregido.

Sin revisión humana: las tres notas de investigación, los 7 resúmenes de papers y las propuestas de decisión de este log.

## Archivos y ramas tocados

- Rama: `cv/docs-wrapup-cost-metrics-models` (este cierre); antes `cv/feat-ar-baselines` (PR #15) y `cv/docs-paper-summaries-2`, ambas en `main`.
- Commits en `main` de esta sesión, entre otros: `71afe0d`, `08cd543`, `6483fae`, `15f16fb`, `061c608`.
- PR: #15 (mergeado).

## Problemas / bloqueos

- Un hook impide a los subagentes escribir archivos de resumen: el controlador escribe los archivos con lo que devuelven.
- El MCP de GitHub falló por autenticación; `gh` funciona.
- Nemotron pide transformers ≥ 5.0 y el repo fija 4.57.6. SDAR importa `flash_attn` sí o sí.
- El prompt de Franco [[2026-10-28-franco-issues-12-14-handoff]] sigue `open`; esta sesión trabajó sobre el issue #12 pero no partió de ese prompt, así que no se marca consumido.

## Próximos pasos

- Seguir [[2026-10-31-ciro-cost-metrics-and-new-models]].
- Revisión humana de los resúmenes de `literature/paper-summaries/` y de las tres notas de investigación.
- Corregir `ARCHITECTURE.md:3` (caché de Fast-dLLM v2) y el punto 5 del issue #12.
