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

# 20-hypotheses

Una nota por hipótesis falsable. Nombre: `H-NNN-slug.md` (tres dígitos). Plantilla: `_meta/templates/hypothesis.md`.

- Cada hipótesis dice cómo se refuta o valida y enlaza a los experimentos (`30-experiments/`) que la ponen a prueba.
- `status`: `draft`, `active`, `validated`, `refuted`, `obsolete`. No cambiar el estado de la hipótesis de otra persona sin dejar un comentario.
- Antes de crear una, buscar si ya existe una parecida. Para elegir el número, `git pull` y mirar los archivos existentes ([[conventions]]).

Hipótesis registradas:

- [[H-001-co-reveal-broken-words]] (draft).
