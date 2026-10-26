---
type: research
status: draft
created: 2026-10-26
updated: 2026-10-26
author: ciro
written_by: claude-code
tags: [research, web, viewer, bench, api]
stage: both
related: ["[[2026-10-25-eval-bench-design]]", "[[2026-10-20-trace-viewer-design]]", "[[ADR-0012-trace-viewer-architecture]]", "[[2026-10-26-h001-smoke]]", "[[runbook-trace-viewer]]"]
---

# Sección "Benchmarks" del viewer, versión 1

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]). La hizo un subagente de solo lectura el 2026-10-26 leyendo la API, el banco, las métricas, la web y las salidas reales del smoke. Sin revisión humana ([[ADR-0007-claims-and-evidence]]).

## Pregunta

Cómo ver en el viewer los resultados y métricas de cada experimento del banco (un spec sobre un dataset) y comparar sus corridas dentro del experimento. Pedido de Ciro (2026-10-26): v1 con lista de experimentos, vista de experimento (tabla + gráfico tasa vs tokens por paso + forest plot del contraste pareado), vista de un prompt en todas las celdas con las palabras rotas resaltadas, y selector de muestra en el viewer actual; comparación solo dentro de un experimento; que el banco deje un resultado final con todas las métricas.

## Qué hay hoy [fuente: lectura del código por el subagente]

- La ruta `GET /api/runs/{run_id}/samples/{sample_id}` y la página `/runs/[runId]/[sampleId]` ya aceptan cualquier muestra; lo que limita a "la primera" es el resumen de la tabla, el comparador y el link de la tabla, y que `RunViewer` no ofrece cambiar de muestra.
- No hay librería de gráficos: el gráfico de la home son barras en CSS. Dependencias de la web: `next`, `react`, `motion`, `@base-ui/react`.
- `summary.csv` y `paired.csv` ya traen lo necesario para la tabla y los dos gráficos. Las tasas por muestra se calculan en memoria pero no se escriben.
- Las filas por palabra (`results/<exp>/metrics/*.jsonl`, fuera de git) son grandes: ~2,7 MB por celda de 10 muestras en el smoke [medido]; ~13 MB por celda en el piloto `[hipótesis: extrapolación lineal]`.
- La API está declarada de solo lectura sobre `runs/` ([[ADR-0012-trace-viewer-architecture]]); leer `results/`, `configs/experiments/` y `datasets/` amplía ese alcance.

## Diseño propuesto `[hipótesis: sin implementar]`

1. **Resultado final:** además de los CSV, `results/<exp>/report.json` (versionado) con metadatos del experimento (spec, hashes de spec y dataset), procedencia (puntuador, commits), celdas con progreso, filas del resumen y del pareado como números, **tasas por muestra** y las advertencias de métrica provisoria (`reviewed: false`). Lo escribe `aggregate`; `bench.py run` puntúa y agrega solo al terminar (también tras `--max-hours`), sin hacer fallar la corrida si el puntuado falla; `bench.py report` para hacerlo a mano; `run --no-report` para saltearlo.
2. **API nueva (solo lectura):** `GET /api/experiments`, `GET /api/experiments/{exp}`, `GET /api/experiments/{exp}/prompts`, `GET /api/experiments/{exp}/prompts/{sample_id}`. Descubre experimentos por los specs y las carpetas de `results/`; marca `stale` si el reporte no coincide con el spec actual; para resaltar palabras lee las filas por palabra de esa muestra con un índice en memoria (sin el campo `context`). Más `sample_ids` en el bundle de una muestra, para el selector.
3. **Web:** rutas `/benchmarks`, `/benchmarks/[exp]`, `/benchmarks/[exp]/prompts/[sampleId]`; componentes en `components/bench/`; **gráficos en SVG propio** con la matemática en módulos puros testeables (sin dependencia nueva); estados vacíos, parciales, sin puntuar y desactualizados; cada número etiquetado como métrica provisoria con n y tipo de IC; tasas por token y por tipos; las semillas de Dream como puntos separados.
4. **Tests:** pytest para la API con los helpers existentes; `node --test` para los módulos puros; revisión visual con capturas.
5. **Tareas:** (1) reporte, (2) API de experimentos, (3) API de prompts, (4) selector de muestra, (5) módulos puros y cliente, (6) lista y vista de experimento, (7) vista de prompt y docs. Las 1-4 cambian contratos (formato de reporte, OpenAPI) y van por PR; las 5-7 se mergean tras los tests.

## Preguntas abiertas

- Si ampliar el alcance de la API a `results/` y `configs/` necesita un ADR nuevo (el ADR-0012 aceptado dice "solo lectura sobre `runs/`"; no se edita).
- Un quinto color de modelo para el piloto (`DESIGN.md` define cuatro).
- Cómo mostrar IC indefinidos y contrastes con menos prompts que el total.
- Rendimiento al leer muchos `result.json` (sin medir).
