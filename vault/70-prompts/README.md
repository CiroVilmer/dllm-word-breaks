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

# 70-prompts

Prompts de arranque o relevo: se escriben cuando el contexto de una sesión se llena, o cuando el trabajo sigue en otra sesión (de la misma persona o de otra).

- **Nombre:** `YYYY-MM-DD-<author>-<topic>.md`, igual que los logs de `60-logs/`. Carpeta plana.
- **Plantilla:** `_meta/templates/prompt.md` (`type: prompt`). El cuerpo es un prompt listo para pegar en una sesión nueva.
- **Idioma del cuerpo:** inglés, porque es texto dirigido a agentes (misma regla que `AGENTS.md`). El resto de la nota sigue la política del vault.
- **Estado:** `status: open` mientras nadie lo usó. Quien lo consume pasa a `status: consumed` y completa `consumed_by` con el log de su sesión. El campo `log` enlaza al log de la sesión que lo originó.
- **Para arrancar una sesión:** elegir un prompt `open` de esta carpeta y pegar su cuerpo en la sesión nueva.
- Los prompts `consumed` se conservan como historial; no se borran.
