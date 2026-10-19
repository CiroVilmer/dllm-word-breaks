---
type: decision
status: proposed   # proposed | provisional | accepted | superseded
created: {{date}}
updated: {{date}}
author: # ciro | baltasar | lorenzo | franco
written_by: # human | claude-code | codex | cursor | other
tags: [adr]
stage: both
supersedes: ""    # ej. "[[ADR-0003-slug]]" (vacío si no reemplaza nada)
related: []
---

# ADR-NNNN: {{title}}

<!-- ¿Merece ADR? Solo si las tres: (1) afecta a todo el equipo o a un contrato compartido, (2) es caro de revertir, (3) alguien preguntará "¿por qué?" más adelante. Si no, va en "Decisiones" del log. Un agente propone; una persona aprueba antes de escribirlo. Ver [[conventions]]. -->

> Un ADR `accepted` no se edita. Si cambia la decisión, se crea un ADR nuevo con `supersedes` y el viejo pasa a `superseded`.

## Contexto

Qué problema hay y qué fuerzas intervienen.

## Opciones consideradas

1. **Opción A**: pros / contras.
2. **Opción B**: pros / contras.

## Decisión

Qué se decide y por qué.

## Consecuencias

Qué cambia, qué se vuelve más fácil o más difícil, qué queda pendiente.

## Estado

`proposed` / `provisional` / `accepted` / `superseded` y fecha.
