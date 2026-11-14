---
type: research
status: draft
created: 2026-11-14
updated: 2026-11-14
author: franco
written_by: claude-code
tags: [research, comparison-experiment, checkpoint-2, e3b, plots, contrasts]
stage: 2
related: ["[[ADR-0014-e3b-arms-and-pard]]", "[[2026-11-02-contrast-statistics]]", "[[2026-11-08-e3b-arms-pard-word-rule]]", "[[2026-11-13-franco-vm-setup]]"]
---

# Renderer del checkpoint 2: gráfico 32, tabla 38, gráfico 34 por brazo y tabla 41

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Se escribe ANTES del script `results/comparison-final/checkpoint-2/plots/make_plots.py`. **Ningún humano revisó esta nota.**

## Pregunta

Cómo renderizar, después del checkpoint 2, las piezas tier B que el worker no podía hacer (`prompt-final.md`, Checkpoint 2: "no script for the arm contrasts (tier B); the humans render them after the checkpoint"):
- el gráfico 32 (cada brazo menos `co-reveal`, pareado, con IC95);
- la tabla 38 (validez de cada brazo, layout T3b.1);
- el gráfico 34 por brazo;
- la tabla 41 para `one-per-word`.

## Notas del vault y código existente consultados

- `specs/comparison_experiment/worker/prompt-final.md`, secciones "Checkpoint 2" y "Plots and tables" (definiciones de 32, 34, 38, 41).
- `specs/comparison_experiment/spec-final/shells.md`, E3b: F3b.1 (forest plot), T3b.1 (validez de brazos) y T3b.2 (ejemplos).
- [[ADR-0014-e3b-arms-and-pard]]: definiciones de los brazos y del faltante (`requested = min(k, n_candidatos)`, `shortfall = requested - revealed`; `co-reveal` tiene faltante 0 por construcción).
- [[2026-11-02-contrast-statistics]] y `analysis/contrasts.py`: bootstrap pareado sobre ítems, 10.000 réplicas, semilla 0, IC percentil; estratos por benchmark para el pooled.
- `results/comparison-final/checkpoint-1/plots/make_plots.py` y su `README.md`: el renderer de los humanos para el checkpoint 1 (gráficos 30, 31, 34, tablas 41 y 42). Tiene la misma estructura de dos etapas (derive desde filas por ítem que no están en git, plot desde CSV commiteados) y `data/checks.md` contra los números del worker.
- Código que se reutiliza (búsqueda en `src/dllm_planners/analysis/`):
  - `items.read_items_csv` (lee `items.csv` con tipos y chequea el esquema);
  - `items.rows_at_tau` (reconstruye los `bw_*` a Zipf τ 2.0 desde las filas por palabra);
  - `items.contrast_rows` / `contrast_rows_pooled` (filas de contraste, estratos);
  - `table37._prepare` / `exclude_response_language` / `descriptive` (palabras rotas = non_word + splice, exclusión de IFEval por idioma de respuesta, repetición y tasa de muestras en loop);
  - `contrasts.bootstrap_contrast`, `mean_metric`, `broken_words_per_100`, `log_mean`.
- `table37.py` deja afuera a propósito las celdas de brazos (`is_plain_topk`), así que no hay un script en main que haga estos contrastes [fuente: `prompt-final.md`, Checkpoint 2; `table37.py:235`].

## Fuentes externas

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| matplotlib | https://matplotlib.org/stable/ | Solo se usa para dibujar, igual que en el checkpoint 1, vía `uv run --with matplotlib` (no es dependencia del proyecto). |

No hizo falta más investigación externa: el método estadístico ya está decidido en el proyecto (`specs/comparison_experiment/decisions/02-metrics.md` §3, implementado en `contrasts.py`), y el diseño de los brazos está en ADR-0014.

## Qué existe

- El worker ya escribió los conteos por celda (`summary_broken_words_v2.csv`), los puntajes con IC (`tables/scores.csv`) y las tasas a mano en `RESULT.md`, **sin** la exclusión de IFEval [medido: `results/comparison-final/checkpoint-2/RESULT.md`].
- Faltan los contrastes pareados, la tabla de validez, el mecanismo por brazo y los ejemplos.
- La referencia `co-reveal` a k = 2 **no se volvió a correr**: sale de `cp1-main-{mgsm,ifeval}`, setting `k2-b16`, cuyas filas por ítem (`items.csv`) y por palabra (`metrics/broken_words@2/`) no están en git. Ciro las manda en `cp1-k2-reference-rows.tgz`.

Decisión: **reutilizar** las funciones de `analysis/` y copiar la estructura del renderer del checkpoint 1. **Construir** solo el pegamento (selección de celdas, tablas, gráficos). No se toca `src/`.

## Enfoque elegido

Un script `results/comparison-final/checkpoint-2/plots/make_plots.py` con las mismas dos etapas que el del checkpoint 1:

1. **derive** (solo con `--analysis-root`): lee `results/cp2-arms-*/items.csv` y `results/cp1-main-{mgsm,ifeval}/items.csv` (solo `k2-b16`) y las filas por palabra, chequea contra el worker y escribe CSV chicos en `plots/data/` y `tables/table38.*`, `tables/table41.*`.
2. **plot**: lee esos CSV y dibuja `plots/*.png`.

Detalles:
- **Contraste del gráfico 32.** Para cada brazo, idioma y alcance (MGSM, IFEval, pooled), `bootstrap_contrast` con pesos `brazo +1, co-reveal −1`, celda = (modelo, setting, idioma), unidad de remuestreo = el par de ítems (`pair`), `strict=True` (si falta un ítem en una celda, error). Pooled: estratos por benchmark, igual que la tabla 37. Palabras rotas por 100 palabras = (non_word + splice) / words, con la exclusión de IFEval por idioma de respuesta, Zipf τ 1,5 y τ 2,0 como sensibilidad. Puntaje por benchmark: media de `quality_primary` (MGSM exact match, IFEval prompt-level strict), diferencia en puntos.
  - `contrast_rows` no deja mezclar dos `experiment` en un contraste. Las filas de `co-reveal` (`cp1-main-*`) y de los brazos (`cp2-arms-*`) vienen de experimentos distintos con el mismo dataset (mismo sha256 [fuente: `RESULT.md` del checkpoint 2, Setup]). En copias de las filas se reemplaza `experiment` por una etiqueta común por benchmark y se chequea antes que los ids de ítem coincidan.
  - Comparaciones extra: `one-per-word − random-paced` y `one-per-word − shifted-boundary`, mismo método. Son descriptivas: sin Holm ni etiquetas (el checkpoint 2 es descriptivo; la única etiqueta es la de la tabla 37 [fuente: `prompt-final.md`, Checkpoint 2]).
- **Tabla 38** (T3b.1), por brazo, idioma y benchmark:
  - `tpf_content` = Σ n_content / Σ nfe_to_last_content y `tpf_raw` = Σ n_revealed / Σ nfe_total (agregados como cocientes de sumas, igual que el checkpoint 1);
  - tasa de faltante = Σ shortfall_steps / Σ nfe_decode. T3b.1 dice `steps_total`, que no es una columna de `items.csv`; se usa `nfe_decode` como cantidad de pasos de decodificación [hipótesis: es lo mismo que T3b.1 quiere decir; un paso de decodificación = un forward de decodificación];
  - posiciones de faltante por ítem = media de `shortfall_positions`;
  - forwards extra contra `co-reveal`: diferencia pareada de la media de `nfe_total` por ítem, con IC95 (`mean_metric`), y la razón de medias geométricas (`log_mean`);
  - forwards por palabra (`nfe_gen / out_words`), repetición (duplicados por 100 palabras) y tasa de muestras en loop (duplicados ≥ 15 % de las palabras, `table37.LOOP_DUP_FRACTION`).
- **Gráfico 34 por brazo**: el mismo binning que el checkpoint 1 (máximo de piezas de una palabra multi-token reveladas en el mismo forward, de `reveal_fwds`: 1, 2, 3+), con `co-reveal` k = 2 al lado. A k = 2 el máximo es 2, así que solo hay bins 1 y 2. Para `one-per-word` se espera todo en el bin 1 por construcción [hipótesis, se chequea en `checks.md`].
- **Tabla 41 para `one-per-word`**: seis palabras rotas por idioma, sorteadas con `random.Random(0).sample` sobre el pool ordenado, igual que el checkpoint 1.
- **`data/checks.md`** compara con:
  - los conteos del `RESULT.md` del worker (sin exclusión);
  - `checkpoint-1/tables/ksweep-k2/table37_descriptive.csv` para `co-reveal` (IFEval es 9,57);
  - `tables/scores.csv`;
  - los mismos ids de ítem en los brazos y en `co-reveal`.
- **Pie de cada gráfico**: L4, bf16, batch 16; `co-reveal` de la VM de Ciro, brazos de la VM de Franco; identidad de tokens entre las dos VMs no medida; métrica no validada.

Alternativas descartadas:
- Agregar los brazos a `table37.py`: cambia un script compartido que excluye los brazos a propósito; un renderer por checkpoint es lo que se hizo en el checkpoint 1.
- Volver a correr `co-reveal` a k = 2 en la VM de Franco: cuesta GPU y el plan dice reutilizar el checkpoint 1.

## Preguntas abiertas

- `co-reveal` corrió en la VM de Ciro y los brazos en la de Franco. Mismo driver, torch, CUDA y transformers; Python 3.11.17 vs 3.11.18 [medido: [[2026-11-13-franco-vm-setup]]]. Que los tokens de `co-reveal` serían idénticos en la VM de Franco es [hipótesis] no medida. Si no lo son, parte de cada diferencia brazo − `co-reveal` puede venir de la máquina.
- `steps_total` de T3b.1 vs `nfe_decode`: confirmar con Ciro.
- Las comparaciones extra no llevan corrección de Holm (no hay etiquetas en este checkpoint). Si se usaran para decidir Q3b.2, harían falta Holm (m = 8) y k = 4 (F3b.1); quedan fuera de esta nota.
