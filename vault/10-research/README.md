---
type: map
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [meta, readme]
stage: both
related: ["[[conventions]]", "[[glossary]]", "[[ADR-0006-vault-structure]]", "[[models-comparison]]", "[[ADR-0008-model-set]]"]
---

# 10-research

Todo lo que se sabe (o se averiguó) antes de experimentar vive acá, en cuatro subcarpetas:

| Subcarpeta | Qué va | Plantilla |
|------------|--------|-----------|
| `papers/` | Una nota por paper o método (`<slug>.md`, ej. `fast-dllm-v1.md`) o documento interno (`ref-*`). | `_meta/templates/paper.md` |
| `models/` | Una nota por modelo (`<model-slug>.md`, ej. `llada-8b.md`): arquitectura real, tokenizer, decodificación oficial, dónde engancha un planner, VRAM, trampas. Ver su README. | `_meta/templates/model.md` |
| `concepts/` | Notas atómicas de concepto que necesitan más que un párrafo. | `_meta/templates/concept.md` |
| `investigations/` | Notas de "research before doing" (`YYYY-MM-DD-slug.md`). | `_meta/templates/research.md` |

## Regla: una nota por paper

Cada paper se resume **una sola vez**, en `papers/`. Las notas de `investigations/`, de `concepts/` y de `models/` **enlazan** a la nota del paper en lugar de volver a resumirlo (si el paper de un modelo no tiene nota propia, se resume en la nota del modelo). La comparación entre modelos vive en un solo lugar: [[models-comparison]]. Así no hay resúmenes duplicados que se contradigan. Si una investigación descubre algo nuevo sobre un paper, se corrige la nota del paper (dejando un comentario si es de otra persona).

## Glosario vs. conceptos

- [[glossary]] (`_meta/`) guarda definiciones de una línea.
- Solo se crea una nota en `concepts/` cuando la idea necesita más que un párrafo (mecanismo, variantes, trampas).

Antes de crear algo en cualquiera de las cuatro, buscar si ya existe ([[conventions]]).
