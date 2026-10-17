---
type: map
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [stage-1, moc]
stage: 1
related: ["[[project-overview]]", "[[stage-2-efficient-planners]]", "[[open-questions]]"]
---

# Etapa 1: investigación y observación

> MOC. Dueño: Ciro. Se actualiza por PR.

## Qué cubre

Cómo revelan tokens los dLLMs (LLaDA, Dream, Fast-dLLM) y los planners publicados, en español vs inglés. Medir, observar y formular hipótesis sobre qué hace bueno a un planner en idiomas de alta [[fertility]]. El costo de co-revelar (contrafactual) es un diagnóstico, no el objetivo. Experimentos iniciales probablemente con Fast-dLLM v2 1.5B; después LLaDA-8B-Instruct y Dream-7B.

## Conceptos base

[[planner]], [[count-rule]], [[grouping-rule]], [[fertility]], [[nfe]], [[glossary]].

## Marco y fondo

[[ref-extension-fastdllm]], [[ref-dllm-resumen]].

## Se va a enlazar acá (todavía no existe)

- Nota de research del harness (`10-research/investigations/`).
- Notas de papers de los planners publicados, con verificación contra el PDF (`10-research/papers/`).
- Medición de fertility propia sobre el corpus paralelo.
- Hipótesis (`20-hypotheses/`) y experimentos (`30-experiments/`): piloto de observación, pasos de fallback, contrafactual.
