---
type: map
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [meta, readme]
stage: both
related: ["[[conventions]]", "[[frontmatter]]"]
---

# 50-experiments

Una nota por experimento: qué se corrió, con qué, y qué salió. Nombre: `YYYY-MM-DD-slug.md`. Plantilla: `_meta/templates/experiment.md`.

- Campos obligatorios del experimento: `hypothesis`, `model` (con revisión por SHA), `planner` (count rule x grouping rule), `dataset`, `commit` y `result` ([[frontmatter]]).
- Los datos crudos de la corrida viven en `runs/<run_id>/` del repo (no se commitean); los agregados chicos van a `results/`.
- Reportar NFE real, no solo pasos nominales ([[nfe]]). Etiquetar lo medido como `[observed]` ([[conventions]]).

Por ahora no hay experimentos: no se corrió nada todavía.
