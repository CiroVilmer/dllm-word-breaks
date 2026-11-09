---
type: log
status: active
created: 2026-11-08
updated: 2026-11-09
author: ciro
written_by: claude-code
tags: [log, harness, launch-readiness, checkpoint-0, launcher, statistics, vm]
stage: both
branch: "main (ramas por tarea cv/feat-*, cv/fix-flores-cut, cv/docs-launch-readiness, integradas por fast-forward)"
prompt: "[[2026-11-09-ciro-checkpoint0-launch]]"
related: ["[[2026-11-08-ciro-harness-launch-readiness]]", "[[2026-11-08-launch-readiness]]", "[[2026-11-09-vm-prelaunch-checks]]", "[[runbook-gcp-l4]]", "[[ADR-0014-e3b-arms-and-pard]]"]
---

# 2026-11-08 Harness listo para lanzar el checkpoint 0 (tier A)

> Sesión que consumió [[2026-11-08-ciro-harness-launch-readiness]]. Duró del 2026-11-08 al 2026-11-09 (con una pausa pedida por Ciro). **Ninguna conclusión de abajo tuvo revisión humana** salvo las decisiones que tomó Ciro, marcadas como tales.

## Objetivo de la sesión

Dejar lanzable el checkpoint 0 de `specs/comparison_experiment/worker/prompt-final.md`: todo el tier A del prompt de arranque, en `main`, con tests, revisión final y chequeos cortos en la L4.

## Qué se hizo

- Investigación en paralelo (6 subagentes de solo lectura) y nota [[2026-11-08-launch-readiness]]; plan `docs/plans/2026-11-08-launch-readiness.md` (11 tareas, 7 streams en worktrees paralelos).
- Ejecución subagent-driven: cada tarea con implementador, revisión de tarea y rondas de arreglo; fast-forward a `main` por tarea. Revisión final de toda la rama en dos partes (trazabilidad contra `prompt-final.md` y corrección entre módulos) y una ola de arreglos (15 hallazgos, re-revisada).
- Construido (todo en `main`, local, sin push):
  - Task 1: launcher del worker (`specs/comparison_experiment/worker/run.sh`, `job.sh`, `ticker.sh`, `settings.json`, `agent.json`), runbook L4 reescrito.
  - Task 2: `speed_dllm.py` / `speed_ar.py` con `--lang`, `--require-full-batches`, `--dataset`, `speed_ar --batch`, `reached_cap`, `--no-block-cache` (diagnóstico).
  - Task 3: chequeo (d) con `--intersect` y primer token distinto (índice, bloque, sub-bloque).
  - Task 4: `scripts/smoke_ratio.py` (rango de literatura, tabla 40, memoria y tabla 43).
  - Task 5-6: estadística (semilla 0, estratos por benchmark, etiquetas No-primero, SDE) y `scripts/table37.py power|table`.
  - Task 7: corte de FLORES (OD-74: strip y después corte) compartido por chrF++, `broken_words@2` y `out_words`.
  - Task 8: tabla 35 (`scripts/fertility.py`).
  - Task 9: planilla ciega de anotación y lector de la tabla 36 (`scripts/annotation_sheet.py`).
  - Task 10: specs `configs/experiments/cp0-pilot-{mgsm,flores,ifeval}.yaml`.
  - Task 11: `ARCHITECTURE.md`, `AGENTS.md`, `tests/README.md` y `prompt-final.md` alineados con el código (diff aprobado por Ciro).
- VM: pasos 1-4 del prompt de lanzamiento y una prueba corta de batch, ver [[2026-11-09-vm-prelaunch-checks]].

## Decisiones

De Ciro (2026-11-08/09):
- Aprobó todas las recomendaciones de la nota de investigación (decisiones 1-9 del plan): rango de literatura descriptivo, nunca corta el checkpoint 0; forwards por palabra = (decode + commit) con solo-decode al lado; chequeo (d) con `--intersect` y bloque/sub-bloque; FLORES strip-then-cut también en broken words; `decide()` No-primero, pooling sobre la unión con estratos, SDE con m = 1 y 5; tabla 35 con 1012 oraciones; planilla con round-robin, Wilson simple, segundo etiquetador aparte; chequeo de memoria con los 16 IFEval más largos es+en vía `--dataset`; launcher con `claude-opus-5-5`/`xhigh`, `ANTHROPIC_API_KEY`, commits locales, push denegado.
- Bloque VM aprobado ("corto, que no coma horas"); integración por fast-forward por tarea; `HF_TOKEN` cargado por Ciro en el `.env` de la VM.
- Chequeo (d) se reporta con diagnóstico y no corta; la regla de stop queda para (a), (b), (c); el worker corre además v2 sin caché de sub-bloque.
- Los tests de CPU de los chequeos (a), (b), (c) entran en la allowlist del worker.
- Aprobó el diff de `prompt-final.md`.

Fallos del controlador (Claude Code), pendientes de visto bueno de Ciro:
- `validation_status`: un valor presente por debajo de su umbral da "failed validation" aunque falte el otro (el prompt manda sobre el plan).
- Batch 16 que no entra y sin par de memoria a batch 8 medido: batch global vacío con la instrucción "corré el chequeo a batch 8" (nunca se declara un ajuste no medido).
- No se prohíbe al worker editar `scripts/`, `src/`, `tests/` (el prompt permite arreglos chicos); el modelo solo corre vía `job.sh`.
- Se agregó `--no-block-cache` (diagnóstico, rechazado por la tabla 40) para que el diagnóstico de (d) sea ejecutable.
- La API del visor sigue leyendo solo `broken_words@1` (el revisor pidió cambiarla; se descartó con evidencia).

## Hallazgos

- Pasos 1-4 en la L4 pasan (paridad v2-7B 15/15, LLaDA 14/14, decoder en batch vs `batch_sample` oficial 2/2) `[medido: [[2026-11-09-vm-prelaunch-checks]]]`.
- Prueba de batch: v2 coincide con batch 1 en 2/16 ítems a B = 8 y 16, Qwen en 8/16 `[medido, n = 16]`; causa `[hipótesis]`.
- El repo privado sin credenciales en la VM obliga a llevar código por `git bundle` + `scp` `[medido]`.
- Tests: `main` pasó de 2772 passed (inicio) a 3041 passed (final, `a08d041`) `[medido]`.

## Archivos y ramas tocados

- Rama: `main` (local). Ramas de tarea integradas por fast-forward: `cv/feat-worker-launcher`, `cv/feat-smoke`, `cv/feat-smoke-ratio`, `cv/feat-table37-stats`, `cv/fix-flores-cut`, `cv/feat-fertility`, `cv/feat-annotation-sheet`, `cv/feat-cp0-specs`, `cv/docs-launch-readiness`.
- Commits: `74e0f23` (nota + plan) .. `a08d041` (última ola) en `main`; sin push.
- PR: ninguno (Ciro aprobó integración directa por tarea).
- Suite sobre `a08d041`: 3041 passed, 21 skipped, 88 deselected, 3 xfailed; ruff limpio `[medido]`.

## Problemas / bloqueos

- Un implementador corrió `speed_dllm.py` en la laptop y empezó a bajar los pesos de v2-7B; se frenó y se borraron los blobs parciales (verificado: sin blobs de pesos en el caché). Desde entonces todos los briefs prohíben correr scripts que cargan modelos.
- La suite completa tarda ~2 h con 7 corridas en paralelo; se pasó a tests focalizados por tarea y suite completa en `main`.

## Próximos pasos

Ver [[2026-11-09-ciro-checkpoint0-launch]]: pasos 5-7 en la VM (memoria a 1280, smoke chico + `batch_agreement`, `bench.py run` de 4 ítems), push a `origin`, el `.env` de la VM con `ANTHROPIC_API_KEY`, y el lanzamiento del checkpoint 0. Tier B (plots 30-34, tablas 38/39/41/42, matplotlib, `reference_kind` con k = 1, `--max-hours` con reloj de VM, costos de `bench plan` por batch) queda para después.
