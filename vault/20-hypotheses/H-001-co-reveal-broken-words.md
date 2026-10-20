---
type: hypothesis
status: draft
created: 2026-10-19
updated: 2026-10-20
author: ciro
written_by: claude-code
tags: [hypothesis, co-reveal, threshold, fast-dllm-v2]
stage: 1
related: ["[[2026-10-19-ciro-fast-dllm-v2-first-runs]]", "[[grouping-rule]]", "[[count-rule]]", "[[fast-dllm-v2]]", "[[open-questions]]"]
---

# H-001: Co-revelar piezas de una misma palabra produce palabras rotas

## Enunciado

En español, con Fast-dLLM v2 1.5B en bf16, una parte relevante de las palabras rotas (truncadas o duplicadas) con threshold bajo aparece cuando piezas de una misma palabra se revelan en el mismo paso, y no por comprometer tokens sueltos menos confiables. [hipótesis]

## Por qué lo creemos

Motivación, no evidencia. En 8 corridas manuales (n = 1 prompt, greedy) los thresholds bajos mostraron más reveals multi-token y más palabras rotas ("partícul", "atmósfer", "de de", "del el", "una una") [medido: [[2026-10-19-ciro-fast-dllm-v2-first-runs]]]. Esa corrida no distingue la causa: un threshold más bajo también acepta tokens sueltos menos confiables. La atribución es [hipótesis].

Motivación / datos: el harness ya produjo una primera traza completa (fp16, th=0.9, un prompt en español), en `runs/20261020-010222-fast-dllm-v2-1.5b-threshold-0.9` (local, gitignored), ver [[2026-10-20-ciro-harness-gpu-parity]]. Es un dato disponible para analizar, no evidencia a favor de la hipótesis.

## Cómo se refuta o valida

Con telemetría por token del harness (paso de reveal, tokens co-revelados, si son piezas de la misma palabra), en bf16 y sobre varios prompts en español e inglés:

- Comparar la tasa de palabras rotas entre palabras con piezas co-reveladas y palabras con piezas reveladas en pasos distintos, a igual threshold.
- Control: el mismo threshold con una regla de agrupamiento que no co-revela piezas de una palabra (por ejemplo `one-per-word`, ver [[grouping-rule]]).
- Se refuta si la tasa de palabras rotas no difiere entre los dos grupos. El umbral numérico de decisión y la métrica de "palabra rota" están por definir.

## Experimentos

- Ninguno todavía. Requiere el harness y su esquema de trace.

## Estado y evidencia

`draft`. Sin evidencia causal; solo la observación descripta arriba. Sin revisión humana.
