---
type: map
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [meta, readme]
stage: both
related: ["[[conventions]]", "[[ADR-0006-vault-structure]]"]
---

# 10-research/papers

Una nota por paper o método. Nombres: `<slug>.md` corto en kebab-case para papers y métodos (ej. `fast-dllm-v1.md`; autor, año y arXiv van en el frontmatter) y `ref-<slug>.md` para los documentos internos (sus PDFs están en `90-attachments/`). Plantilla: `_meta/templates/paper.md` (`type: paper`, o `type: reference` para los `ref-*`).

- Verificar contra el PDF original antes de marcar `verified_against_pdf: true`.
- Es el único lugar donde se resume un paper; el resto del vault enlaza acá en lugar de re-resumir. Excepción: el paper de un modelo sin nota propia se resume dentro de la nota del modelo, en `10-research/models/` (ver su README).
- Citas y etiquetas de afirmación: [[conventions]].
