---
type: hypothesis
status: draft
created: 2026-10-19
updated: 2026-11-10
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

## Preregistración (borrador, 2026-10-26; la regla de decisión espera la aprobación de Ciro)

Se fija antes de correr el piloto (`configs/experiments/h001-pilot.yaml`) y de mirar sus datos. Diseño y motivos: [[2026-10-25-h001-test-design]]; validación previa: [[2026-10-26-h001-smoke]].

- **Enunciado operativo.** En cada modelo, revelar varios tokens por paso (co-reveal) aumenta la tasa de palabras rotas en español respecto de revelar uno por paso, con el mismo modelo, prompt y semilla. [hipótesis]
- **Datos.** `datasets/es-handwritten-v1.jsonl` revisado por el equipo y congelado (50 prompts). Cinco modelos con su decodificación propuesta: Fast-dLLM v2 1.5B y 7B con `threshold` τ ∈ {1,0; 0,9; 0,7}; Qwen3-0.6B, LLaDA-8B y Dream-7B con su calendario oficial, `steps` ∈ {256, 128, 64}; Dream con la receta de los autores y semillas {0, 1}, más un chequeo greedy de 10 prompts. `max_new_tokens` = 256, bf16, una L4.
- **Métrica.** Puntuador `broken_words` (versión fijada al correr). Palabra rota = palabra multi-token fuera de diccionario (`pyspellchecker` es y frecuencia Zipf < 1,5) o repetición adyacente. Exclusiones: texto después del token de fin; la última palabra si la corrida se cortó por largo; palabras sin letras, con dígitos, siglas y mayúsculas fuera del inicio de oración; piezas que son solo puntuación. Todas son definiciones provisionales.
- **Validación de la métrica (condición previa).** Precisión ≥ 0,80 sobre la anotación humana del smoke. Si no se cumple, se corrige la métrica (solo se vuelve a puntuar) antes de mirar el piloto.
- **Contraste principal.** Para cada modelo y cada celda que co-revela, la diferencia pareada por prompt de la **tasa combinada por tipos** (palabras rotas distintas / palabras distintas, por muestra) entre esa celda y la referencia, con su IC 95 % por bootstrap pareado sobre prompts (2.000 remuestreos, semilla 0). En Dream se promedian las dos semillas por prompt antes de parear. La referencia de Dream (`steps` = 256) es la de menor paralelismo, no exactamente un token por paso.
- **Verificación de la exposición.** Los tokens por paso reales de la celda paralela tienen que ser mayores que los de la referencia; si no, el contraste no prueba nada para esa celda.
- **Regla de decisión, por modelo (propuesta, pendiente de Ciro).** Se evalúa en la celda de mayor paralelismo (τ 0,7 o 64 pasos).
  - **Apoya H-001:** la diferencia media es mayor que 0 con el IC excluyendo el 0, tras corregir por Holm entre los cinco modelos, y las estimaciones crecen de forma monótona con el paralelismo.
  - **Refuta H-001:** el IC queda entero por debajo de +1 punto porcentual.
  - **No concluyente:** cualquier otro caso.
- **Análisis secundarios (sin valor de decisión).** Las diferencias pareadas por tipo de rotura (fuera de diccionario, repetición). La comparación co-reveladas contra resto dentro de cada corrida, reportada como no ajustada. Una regresión logística exploratoria con las piezas, la posición y las piezas forzadas. Zipf no entra como covariable, porque es parte de la definición de rotura, y `min_conf` queda casi determinado por la exposición con `threshold`.
- **Límites conocidos.** Un modelo con un piso alto en la referencia (Fast-dLLM v2 1.5B: 31 % en el smoke) puede no mostrar efecto por saturación. El pareado mide el efecto del paralelismo; no prueba por sí solo que el mecanismo sea juntar piezas de una misma palabra. Para eso hace falta el diseño intervencional (`one-per-word` contra `random-paced`).

## Experimentos

- [[2026-10-26-h001-smoke]]: validación del banco y de la métrica con los modelos chicos (no es un test de la hipótesis).
- [[2026-11-10-comparison-checkpoints-0-1]]: experimento de comparación, checkpoints 0 y 1 (Fast-dLLM v2 7B, MGSM / FLORES+ / IFEval, es vs en, con control en inglés).

## Estado y evidencia

`draft`. Sin evidencia causal; solo la observación descripta arriba. Sin revisión humana.

Actualización 2026-11-10: la tabla 37 del experimento de comparación da +7,75 palabras rotas cada 100 (k = 1 → 4, español menos inglés, pooleado), IC 95 % [+6,50, +9,04], etiqueta "Yes" `[medido: [[2026-11-10-comparison-checkpoints-0-1]]]`. Sigue `draft`: la métrica no tiene validación humana y la evidencia es observacional; el test causal es E3b (checkpoint 2). Sin revisión humana.
