---
type: decision
status: proposed
created: 2026-10-26
updated: 2026-10-26
author: ciro
written_by: claude-code
tags: [adr, web, api, bench, results]
stage: both
supersedes: ""
related: ["[[ADR-0012-trace-viewer-architecture]]", "[[2026-10-26-benchmark-viewer]]", "[[2026-10-25-eval-bench-design]]"]
---

# ADR-0013: La API local también lee `results/`, `configs/experiments/` y `datasets/`

## Contexto

[[ADR-0012-trace-viewer-architecture]] (aceptado) define la etapa 1 de la API como "endpoints de solo lectura sobre `runs/`". El banco de pruebas agrega experimentos (`configs/experiments/<exp>.yaml`) sobre datasets (`datasets/*.jsonl`), y sus métricas viven en `results/<exp>/` (resumen, pareado, reporte, y filas por palabra fuera de git). La sección "Benchmarks" del viewer ([[2026-10-26-benchmark-viewer]]) necesita leer esas carpetas para mostrar los resultados de cada experimento.

## Opciones consideradas

1. **Ampliar el alcance de lectura de la API** a `results/`, `configs/experiments/` y `datasets/`, siempre de solo lectura y con la misma contención de rutas que `runs/`.
2. Que el banco copie todo lo necesario dentro de `runs/`: duplica datos y mezcla resultados agregados con trazas.
3. Una app aparte para benchmarks: un segundo servidor y otro contrato, para datos que ya están en el repo.

## Decisión

Opción 1. La API local (127.0.0.1, sin auth, la misma de [[ADR-0012-trace-viewer-architecture]]) puede leer, **solo leer**, `runs/`, `results/`, `configs/experiments/` y `datasets/`. Los nombres de experimento se validan con el mismo patrón que los ids de corrida y las rutas se contienen dentro de cada carpeta raíz. Nada en esas carpetas se escribe desde la API.

Este ADR no edita ni reemplaza el [[ADR-0012-trace-viewer-architecture]]: amplía solo la línea de alcance de la etapa 1. El resto del ADR-0012 sigue vigente.

## Consecuencias

- Endpoints nuevos bajo `/api/experiments` (ver [[2026-10-26-benchmark-viewer]]); `ARCHITECTURE.md` y `web/AGENTS.md` describen el alcance nuevo.
- La contención de rutas se testea para cada carpeta raíz (nombres inválidos y `..` dan 400).
- Las filas por palabra (`results/<exp>/metrics/`) no están en git: en una máquina sin ellas la vista de prompt muestra "sin puntuar".

## Estado

`proposed`, 2026-10-26. Ciro aprobó escribirlo; falta la revisión del equipo.
