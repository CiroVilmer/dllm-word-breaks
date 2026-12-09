---
type: research
status: draft
created: 2026-12-09
updated: 2026-12-09
author: franco
written_by: claude-code
tags: [research, engineering-project, web, benchmarks, demo]
stage: both
related: ["[[ADR-0012-trace-viewer-architecture]]", "[[ADR-0013-api-read-scope-results]]", "[[2026-10-20-trace-viewer-design]]", "[[ADR-0007-claims-and-evidence]]"]
---

# Benchmarks: vista general de los tres experimentos para la demo (AI Fest)

> Nota de "research before doing". Escrita por un subagente de Claude Code en la misma sesión que el código (el relevamiento de archivos se hizo antes de programar; la nota se escribió al final). **Sin revisión humana.**

## Pregunta

Que la sección Benchmarks de `web/` muestre todos los experimentos y resultados del proyecto a un visitante no experto, sin inventar números y diciendo de qué archivo sale cada uno y si una persona lo revisó.

## Qué había

- `/benchmarks` listaba solo los specs de `configs/experiments/` y `results/<exp>/` (report.json, summary.csv): tasas de palabras rotas por celda. No mostraba los checkpoints del worker (`results/comparison-final/`, `results/nemotron/`, `results/ft-es/`), sus `RESULT.md`, `HUMAN_APPROVED`, tablas y gráficos, ni los PDFs de `reports/` ni las notas de `vault/30-experiments/`.
- Relevamiento (2026-12-09): 3 estudios con checkpoints (experimento 1: checkpoints 0-4, aprobados 1, 2 y 3; experimento 2 Nemotron: 1-2, aprobado 1, más `smoke/` aprobado; experimento 3 ft-es: 1-2, aprobado 1, más `smoke/` aprobado), 9 PDFs en `reports/`, 13 notas en `vault/30-experiments/` (todas `draft` salvo `h001-smoke`, `active`). Specs sin resultados todavía: `ft-es-c3-tau`, `gap-*`, `ar-gate-*`, `nemo-b-mgsm11-l2r` (no corrido, `l2r: skip`).

## Enfoque elegido

- API (solo lectura, sin modelo): `src/dllm_planners/api/studies.py`, rutas `/api/studies`, `/api/studies/{study}`, `/api/studies/{study}/folders/{folder}` (+ `table`, `text`, `image`) y `/api/reports/file`. Amplía la lectura a `reports/` y `vault/30-experiments/` (más allá de ADR-0013, propuesto): a confirmar por el equipo.
- Los gráficos destacados son un catálogo declarativo (`CHARTS`): archivo CSV + columnas. Los valores se leen al pedir la página; no se calcula nada. Para Nemotron se usa `T1_scores.csv` (extractor `final_answer`), no `scores.csv` (flexible-extract, que según `vault/30-experiments/2026-11-28-nemotron-smoke.md` subestima a Nemotron). Para ft-es FLORES+ se usa el rescore sobre la traducción extraída, que es el que cita la cabecera de `results/ft-es/checkpoint-2/RESULT.md`.
- Estado de revisión: solo lo que dicen los archivos (`HUMAN_APPROVED`, la sección «Not reviewed by a human» de `RESULT.md`, la frase «sin revisión humana» de las notas).
- Web: `/benchmarks` (resumen por experimento + specs agrupados), `/benchmarks/estudios/[study]`, `/benchmarks/estudios/[study]/[folder]`. Mismos tokens, CSS modules y componentes del resto de la app.

## Preguntas abiertas

- ¿Aprobar la ampliación de lectura de la API a `reports/` y `vault/30-experiments/`?
- La elección de qué tablas destacar es editorial (de Claude Code); revisarla antes de la demo.
- No se miró la página en un navegador real (no hay Chrome en esta máquina): solo HTML servido, tipos, lint y tests.
