---
type: map
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [meta, readme]
stage: both
related: ["[[ADR-0006-vault-structure]]", "[[conventions]]"]
---

# 60-logs

Un log por sesión de agente: qué se hizo, qué se decidió y qué quedó pendiente. Es la memoria cronológica del equipo.

- **Nombre:** `YYYY-MM-DD-<author>-<topic>.md`, con `<author>` = nombre de pila en minúsculas (`ciro`, `baltasar`, `lorenzo`, `franco`) y `<topic>` = slug corto en kebab-case. Ejemplo: `2026-10-20-lorenzo-harness-research.md`.
- **Carpeta plana**, sin subcarpetas por persona: el autor va en el nombre, así que las sesiones en paralelo no chocan y el orden es cronológico para todo el equipo.
- **Plantilla:** `_meta/templates/log.md` (`type: log`). En Claude Code, la skill `session-wrapup` la completa; otros agentes copian la plantilla a mano.
- **Nunca se edita el log de otra persona.** Si hace falta corregir algo, se deja un comentario en un log propio.
- Si la sesión quedó a medias, el log enlaza al prompt de relevo (campo `prompt`); ver el README de `70-prompts/`.
- Los hallazgos de peso no viven acá: se enlazan a su ADR, hipótesis o nota.
