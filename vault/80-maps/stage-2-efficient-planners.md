---
type: map
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [stage-2, moc]
stage: 2
related: ["[[project-overview]]", "[[stage-1-investigation]]", "[[open-questions]]"]
---

# Etapa 2: planners eficientes

> MOC. Dueño: Ciro. Se actualiza por PR.

## Qué cubre

Comparar planners en velocidad, calidad (proficiencia) y robustez a cómputo real igualado, y diseñar un planner mejor. Frontera de Pareto calidad vs forward passes reales, barriendo τ / k, modos de cache y tamaño de bloque; probablemente en el régimen de Fast-dLLM (bloques, umbral, PrefixCache / DualCache). Preguntas P1-P3 en [[ref-extension-fastdllm]] (§4).

## Conceptos base

[[count-rule]], [[grouping-rule]], [[nfe]], [[planner]], [[glossary]].

## Decisiones que condicionan esta etapa

[[ADR-0001-planner-naming]], [[ADR-0002-repo-and-environment]].

## Se va a enlazar acá (todavía no existe)

- Notas de papers de los planners publicados, con su mapeo a familias verificado.
- Definición de la métrica de cómputo con cache y del placebo `random-paced` (ver [[open-questions]]).
- Experimentos de comparación a cómputo igualado y análisis de robustez.
- Diseño y evaluación de `word-gated`.
