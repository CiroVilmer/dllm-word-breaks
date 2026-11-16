---
type: research
status: draft
created: 2026-11-15
updated: 2026-11-15
author: ciro
written_by: claude-code
tags: [research, comparison-experiment, checkpoint-3, frontier, pard, ar-anchor, plots]
stage: 2
related: ["[[2026-11-14-checkpoint2-arm-plots]]", "[[ADR-0014-e3b-arms-and-pard]]", "[[2026-11-02-contrast-statistics]]"]
---

# Renderer del checkpoint 3: gráfico 33, tabla 39, PARD frente a τ = 0,9, gráfico 34 y word breaks frente a puntaje

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Se escribe ANTES de `results/comparison-final/checkpoint-3/plots/make_plots.py`. **Ningún humano revisó esta nota.**

## Pregunta

Cómo renderizar, después del checkpoint 3, las piezas tier B que el worker reporta ausentes (`checkpoint-3/RESULT.md`, "Absent cells"): el gráfico 33 (frontera), la tabla 39 (ancla AR), el contraste pareado PARD − threshold τ = 0,9, el gráfico 34 de las celdas nuevas y la figura de word breaks frente a puntaje que ya tiene el compendio para los checkpoints 1 y 2.

## Notas del vault y código existente consultados

- `specs/comparison_experiment/worker/prompt-final.md`: "Checkpoint 3" (celdas, referencias que no se vuelven a correr, salidas) y "Plots and tables" (gráfico 33: palabras rotas y puntaje frente a forwards por palabra, una curva por brazo; puntos únicos para no-adjacent-pair, shifted-boundary, τ = 0,9, PARD, LLaDA y Qwen; tabla 39: puntajes y word breaks de Qwen2.5-7B).
- `results/comparison-final/checkpoint-3/RESULT.md` y `COST.md`: celdas `k4-gopw-b16`, `k4-grp-b16`, `k8-gopw-b16`, `k8-grp-b16`, `ptau0.9-b16` (PARD) y `ar-gen-b16` (Qwen), todas a batch 16 en la VM de Franco (commit c1f400e); referencias del checkpoint 1 (VM de Ciro, b5d9364) y del checkpoint 2 (VM de Franco, bebc986). Tasas a mano sin la exclusión de IFEval [fuente: RESULT.md].
- `checkpoint-2/plots/make_plots.py` y su README ([[2026-11-14-checkpoint2-arm-plots]]): dos etapas (derive desde filas por ítem que no están en git, plot desde CSV commiteados), `data/checks.md` contra los números del worker, `contrast_rows` con una etiqueta común de experimento para comparar celdas de dos experimentos con el mismo dataset (mismo sha256 y `prompt_condition`).
- `reports/experiment_1/figures.py`: la figura de word breaks frente a puntaje (IC95 bootstrap por celda, eje x simétrico-logarítmico, puntajes en %) y la versión apilada del gráfico 34 (cada tramo pesa según el tamaño de su grupo).
- Código que se reutiliza (`src/dllm_planners/analysis/`): `items.read_items_csv`, `items.rows_at_tau` (τ = 2,0 desde las filas por palabra), `items.contrast_rows` / `contrast_rows_pooled`; `table37.exclude_response_language`, `word_break_count`, `_check_stamp`, `quality_scores`; `contrasts.bootstrap_contrast`, `broken_words_per_100`, `mean_metric`.

## Fuentes externas

No hizo falta: el método estadístico está decidido en el proyecto (`specs/comparison_experiment/decisions/02-metrics.md` §3, implementado en `contrasts.py`) y PARD está definido en [[ADR-0014-e3b-arms-and-pard]] (τ = 0,9 según la lectura del worker de 2607.24306 §5.2, sin revisión humana). matplotlib se usa solo para dibujar, con `uv run --with matplotlib`.

## Qué existe

- Filas por ítem y por palabra (gitignored): checkpoint 3 y 2 en `dllm-planners/results/cp3-*/` y `cp2-arms-*/`; checkpoint 1 en `dllm-planners-analysis/results/cp1-main-*/`. LLaDA tiene `items.csv` en `dllm-planners/results/cp1-llada-*/` (sin filas por palabra): sirve para los forwards por palabra contados en el loop.
- Los forwards por palabra de las referencias del checkpoint 1 están en `checkpoint-1/plots/data/cost_per_cell.csv` y los word breaks con exclusión en sus tablas descriptivas, `table42.csv` y `checkpoint-2/plots/data/contrasts.csv`: sirven de chequeo.

Decisión: **reutilizar** las funciones de `analysis/` y la estructura de los renderers de los checkpoints 1 y 2; **construir** solo el pegamento.

## Enfoque elegido

- **Forwards por palabra** (eje x del gráfico 33): (decode + commit) forwards / palabras de salida, `nfe_gen / out_words` sumados sobre todos los ítems de la celda, como la tabla 42. Qwen cuenta un forward por token generado; LLaDA usa sus `items.csv` (forwards contados en el loop).
- **Word breaks**: (non_word + splice) / palabras × 100, det2, τ_Z 1,5, con la exclusión de IFEval por idioma de respuesta (28 pares); IC95 bootstrap percentil por ítem dentro de la celda, 10.000, semilla 0 (cociente de sumas). **Puntajes** sobre todos los ítems con `table37.quality_scores` (los mismos IC que `scores.csv`).
- **Gráfico 33**: dos filas (word breaks y puntaje) × paneles MGSM, IFEval y FLORES+ (este último solo con co-reveal k = 1..8, τ = 0,9, LLaDA y Qwen); curvas por brazo (co-reveal k = 1, 2, 4, 8; one-per-word y random-paced k = 2, 4, 8), puntos únicos para el resto; ejes logarítmicos (x) y simétrico-logarítmicos (word breaks).
- **Tabla 39**: Qwen2.5-7B por benchmark e idioma (puntaje con IC95 y word breaks con IC95), al lado de Fast-dLLM v2 k = 1 y τ = 0,9.
- **PARD − τ = 0,9**: contraste pareado sobre pares de ítems (es y en por separado), MGSM + IFEval estratificado y por benchmark; word breaks (τ_Z 1,5 y 2,0) y puntaje en puntos porcentuales; 10.000, semilla 0, sin Holm ni etiqueta.
- **Gráfico 34 por celda**: barras apiladas de contribución por grupo (1, 2, 3+ piezas reveladas en un forward), celdas del checkpoint 3 y sus referencias co-reveal k = 4, k = 8 y τ = 0,9.
- **Word breaks frente a puntaje**: celdas del checkpoint 3 con sus referencias (co-reveal k = 4 y 8, τ = 0,9) y Qwen.
- **`data/checks.md`**: conteos contra `summary_broken_words_v2.csv` (τ 1,5 y 2,0) y contra la aritmética a mano del RESULT.md; puntajes contra `checkpoint-3/tables/scores.csv`; referencias contra las tablas commiteadas de los checkpoints 1 y 2; los mismos ids de ítem en las celdas comparadas; filas por palabra contra `items.csv`; tokens por forward contra `summary.csv`.

## Preguntas abiertas

- Las referencias corrieron en otra VM (checkpoint 1) que las celdas del checkpoint 3; la identidad de tokens entre VMs no se midió [hipótesis: daría los mismos tokens].
- Los forwards por palabra de Qwen (un forward por token) y de Fast-dLLM v2 (decode + commit a batch 16) se cuentan distinto; el gráfico 33 los pone en el mismo eje como pide el plan, sin tiempo de pared.
