---
type: map
status: active
created: 2026-10-17
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [meta, readme]
stage: both
related: ["[[conventions]]", "[[frontmatter]]"]
---

# 30-experiments

Una nota por experimento: qué se corrió, con qué, y qué salió. Nombre: `YYYY-MM-DD-slug.md`. Plantilla: `_meta/templates/experiment.md`.

- Campos obligatorios del experimento: `hypothesis`, `model` (con revisión por SHA), `planner` (count rule x grouping rule), `dataset`, `commit` y `result` ([[frontmatter]]).
- Los datos crudos de la corrida viven en `runs/<run_id>/` del repo (no se commitean); los agregados chicos van a `results/`.
- Reportar NFE real, no solo pasos nominales ([[nfe]]). Etiquetar lo medido como `[medido]` ([[conventions]]).

Experimentos: [[2026-10-26-h001-smoke]] (validación del banco y de la métrica de palabras rotas con los modelos chicos) y [[2026-10-28-ar-laptop-smoke]] (primera corrida con pesos reales de los baselines AR en la laptop: smoke, paridad GPU y velocidad de Qwen3-0.6B; es infraestructura, no un test de H-001).
