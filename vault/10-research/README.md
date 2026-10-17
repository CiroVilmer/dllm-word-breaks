---
type: map
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [meta, readme]
stage: both
related: ["[[conventions]]", "[[glossary]]", "[[ADR-0006-vault-structure]]"]
---

# 10-research

Todo lo que se sabe (o se averiguó) antes de experimentar vive acá, en tres subcarpetas:

| Subcarpeta | Qué va | Plantilla |
|------------|--------|-----------|
| `papers/` | Una nota por paper o documento interno (`paper-*`, `ref-*`). | `_meta/templates/paper.md` |
| `concepts/` | Notas atómicas de concepto que necesitan más que un párrafo. | `_meta/templates/concept.md` |
| `investigations/` | Notas de "research before doing" (`YYYY-MM-DD-slug.md`). | `_meta/templates/research.md` |

## Regla: una nota por paper

Cada paper se resume **una sola vez**, en `papers/`. Las notas de `investigations/` y de `concepts/` **enlazan** a la nota del paper en lugar de volver a resumirlo. Así no hay resúmenes duplicados que se contradigan. Si una investigación descubre algo nuevo sobre un paper, se corrige la nota del paper (dejando un comentario si es de otra persona).

## Glosario vs. conceptos

- [[glossary]] (`_meta/`) guarda definiciones de una línea.
- Solo se crea una nota en `concepts/` cuando la idea necesita más que un párrafo (mecanismo, variantes, trampas).

Antes de crear algo en cualquiera de las tres, buscar si ya existe ([[conventions]]).
