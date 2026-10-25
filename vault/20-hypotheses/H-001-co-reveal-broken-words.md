---
type: hypothesis
status: draft
created: 2026-10-19
updated: 2026-10-24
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

## Observaciones nuevas (2026-10-24, modelos grandes en la L4)

Datos para analizar, **no evidencia** de la causa (n = 2 prompts por modelo, bf16, una corrida cada uno, sin métrica de palabra rota) [medido: corridas de Ciro en la VM `dllm-research-l4`, NVIDIA L4, bf16]:

- **Fast-dLLM v2 7B, `threshold` 0.9 (co-reveal, varios tokens por paso):** responde en español fluido, pero con palabras rotas o deformadas y duplicaciones: "separamiza", "posesación", "Posación" (por "posición", varias veces), "golaro", "goleroo", "embargo embargo", "equipo equipo", "estar estar". Corridas `runs/20261024-202359-fast-dllm-v2-7b-threshold-0.9` (prompt "¿Por qué el cielo es azul?", 100 tokens, NFE decode 86 + commit 4) y `runs/20261024-202533-fast-dllm-v2-7b-threshold-0.9` (offside, 293 tokens, NFE decode 247 + commit 10); locales a la VM. Que estas roturas vengan de co-revelar piezas de una misma palabra es [hipótesis]: falta mirar en la traza si las piezas de esas palabras se revelaron en el mismo paso.
- **LLaDA-8B-Instruct, `top-k-schedule` con 128 pasos para 128 tokens (un token por paso, sin co-reveal):** errores de otro tipo: palabras no españolas o mezcladas ("composto", "bandes", "nitreo") y contenido incorrecto o repetitivo. Como revela de a un token, estos errores **no** pueden venir de co-revelar; sirven de contraste. Corridas `runs/20261024-204923-llada-8b-instruct-topk-steps128` y `runs/20261024-205340-llada-8b-instruct-topk-steps128`.
- **Dream-7B-Instruct, `top-k-schedule-dream` con `steps = max_new_tokens` (casi siempre un token por paso; el primer paso no revela nada y el último revela dos), receta de los autores (T 0,1, top-p 0,9, `entropy`), 2026-10-25:** español mayormente fluido; errores: "carbono dioxide" (mezcla con inglés), "refiriado" (palabra inventada, por "árbitro"), un corte raro "llamar\n  un offside", oraciones repetidas y datos dudosos. Corridas `runs/20261025-203212-dream-7b-instruct-topk-steps128` y `runs/20261025-203340-dream-7b-instruct-topk-steps256`. Con casi un token por paso, estos errores tampoco vienen de co-revelar piezas de una palabra: segundo contraste, junto con LLaDA [medido: n = 2 prompts; la clasificación de errores es de Ciro y de este agente, sin métrica].
- Siguiente paso concreto: abrir las dos trazas del 7B en el viewer y ver, para cada palabra rota, si sus piezas se revelaron juntas; y repetir el prompt del offside con `--tau 1.0` (un token por paso) como control.

## Experimentos

- Ninguno todavía. Requiere el harness y su esquema de trace.

## Estado y evidencia

`draft`. Sin evidencia causal; solo la observación descripta arriba. Sin revisión humana.
