---
type: research
status: active
created: 2026-11-21
updated: 2026-11-21
author: ciro
written_by: claude-code
tags: [research, comparison-experiment, checkpoint-4, issue-27, analysis, mechanism, report]
stage: 2
related: ["[[2026-11-18-planner-vs-model-test]]", "[[2026-11-20-audit-checkpoint4]]", "[[2026-11-15-checkpoint3-plots]]", "[[2026-11-21-ciro-checkpoint4-run]]", "[[open-questions]]"]
---

# Análisis de resultados del checkpoint 4 (L2R vs PARD) y reporte en PDF

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Se escribió antes del código del análisis de mecanismo, de las figuras y del PDF. Ninguna persona revisó esta nota.

## Pregunta

Cómo analizar el checkpoint 4 pregunta por pregunta (preregistración §3 a §8), con puntajes, forwards por token y por palabra, palabras rotas, diferencias entre benchmarks y el mecanismo exploratorio desde los run dirs, y entregarlo en un PDF en español para Ciro.

## Notas del vault y código existente consultados

- **Contrato del análisis:** `specs/comparison_experiment/checkpoint-4/preregistration.md` (§1 a §13, leída completa el 2026-11-21).
  - Q1 y Q2 (§3);
  - etiquetas y umbrales (§5: 2 pp y 1 chrF++; δ de 5 pp, 1 chrF++ y 0,25 palabras rotas cada 100 palabras);
  - las cuatro lecturas y los compromisos de redacción (§6);
  - mecanismo exploratorio (§8);
  - figuras (§10);
  - limitaciones (§11).
- **Notas leídas:** [[2026-11-18-planner-vs-model-test]], [[2026-11-20-audit-checkpoint4]] (citada en la §13), [[2026-11-15-checkpoint3-plots]] (patrón del renderer) y [[2026-11-21-ciro-checkpoint4-run]] (de dónde salen los datos).
- **Código que se reutiliza:**
  - `scripts/checkpoint4.py` + `src/dllm_planners/analysis/checkpoint4.py`: las tablas de la §3 a la §6 (Q1, Q2, sensibilidades, descomposición, dosis, cuadrado, longitudes, control negativo, lectura de FLORES+). Escribe `scores.csv`, que pisaría la tabla homónima del worker en `checkpoint-4/tables/`; por eso va a `checkpoint-4/analysis/tables/`.
  - `src/dllm_planners/analysis/ar_gate.py::first_divergence`: índice de la primera diferencia entre dos secuencias de ids (una diferencia de largo cuenta en el largo menor).
  - `src/dllm_planners/metrics/words.py::sample_words`: segmentación canónica en palabras (la misma de `broken_words@2`), con los tokens de cada palabra (`reveal_fwd`, `conf`, `char_span`) y sus piezas sin puntuación.
  - `results/comparison-final/checkpoint-3/plots/data/cells.csv`: celdas del frontier (gráfico 33) con `fwd_per_word = nfe_gen / out_words` y `fwd_per_token = nfe_gen / n_content` (cociente de sumas). Se extiende con L2R y PARD en FLORES+.
  - `reports/experiment_1/pdfkit.py` y `common.py`: armado del PDF con reportlab (portada, índice, tablas, figuras, fuentes por tabla), corrido con `uv run --no-project --with reportlab --with pillow`. Las figuras de los checkpoints anteriores se corren con `uv run --with matplotlib`. No hay dependencias nuevas en el proyecto.
- **Datos en la laptop** [medido 2026-11-21]:
  - los `items.csv` de `cp1-main-*`, `cp3-dllm-{mgsm,ifeval}`, `cp3-ar-*` y `cp4-dllm-*`;
  - los run dirs de las 5 celdas del cp4 y los PARD del cp3 (`runs/cp3-dllm-{mgsm,ifeval}-…-ptau0.9-b16-s0`).
  - En los run dirs, `result.json` tiene `output_ids` y `tokens[]` con `pos`, `id`, `piece`, `reveal_fwd`, `conf` y `char_span`, más `id_display` (texto legible de cada id).

## Fuentes externas

No hacen falta fuentes nuevas: los métodos (bootstrap pareado por ítem, etiquetas, cociente de sumas) están fijados en la preregistración y en el código del repo. Los resultados de papers (PARD 2607.24306, Makarov et al. 2611.20693) se citan tal como los reporta la preregistración (§2 y §11), sin releerlos.

| Fuente | URL | Qué aporta |
|---|---|---|
| PARD (citado vía preregistración §2) | https://arxiv.org/abs/2607.24306 | Prior en inglés: AR 84,3 vs PARD 83,8 en GSM8K para Fast-dLLM v2 (según la preregistración) |
| Makarov, Xu y Kang (citado vía preregistración §2) | https://arxiv.org/abs/2611.20693 | El cuadrado orden × paralelismo en inglés, con ventana de 128 (según la preregistración) |

## Qué existe

- **Se reutiliza tal cual:** `checkpoint4.py` (corrido el 2026-11-21: `--pard-ifeval cp3`, 10.000 resamples, semilla 0, 23 archivos) [medido].
- **Se construye:**
  1. **Mecanismo (§8, exploratorio).** Un módulo puro `src/dllm_planners/analysis/divergence.py` con tests unitarios y un driver `results/comparison-final/checkpoint-4/analysis/mechanism.py`. Calcula:
     - la identidad de tokens L2R vs PARD por benchmark e idioma;
     - en la primera divergencia, el tipo del token de PARD (no co-revelado; o co-revelado como pieza interna de palabra, dígito, inicio de palabra, puntuación u otro);
     - la línea de base: la proporción de cada tipo entre todos los tokens co-revelados de PARD;
     - esas proporciones por bins de confianza;
     - la regresión por ítem de Δscore = score(L2R) − score(PARD) sobre los pares de piezas de una misma palabra co-revelados y sobre todos los tokens co-revelados (OLS con IC por bootstrap de ítems).

     Co-revelado = el token de la izquierda en la salida tiene el mismo `reveal_fwd`. Con `threshold-prefix` el conjunto elegido en cada paso es un prefijo, así que eso equivale a "no fue el más a la izquierda de su paso".
  2. **Descriptivos que no estaban preregistrados** (se marcan así en el PDF): forwards por token y por palabra, tokens por palabra en la salida, tiempo de decodificación por celda (de `RESULT.md`), fidelidad de idioma, una inspección de las salidas que llegan al cap en FLORES+ español, y Qwen2.5-7B AR como ancla.
  3. **Figuras de la §10** (1 a 5) más una de forwards por palabra, en `results/comparison-final/checkpoint-4/plots/make_plots.py`.
  4. **PDF en español:** `reports/checkpoint_4/build_pdf.py`, que importa `reports/experiment_1/pdfkit.py` y lee cada número de los CSV (ningún número escrito a mano).

## Enfoque elegido

- **Celdas que se comparan en el mecanismo:** L2R siempre del cp4. PARD: el replicado del cp4 en MGSM (idéntico al cp3 en 400/400), el del cp4 en FLORES+ y el del cp3 en IFEval (la regla de la §7). Todo corrió en `fs-l4`.
- **Alternativas descartadas:**
  - escribir el mecanismo dentro de `checkpoint4.py`: es un análisis preregistrado y terminado, y la §8 dice que este código se escribe después de la corrida;
  - armar el PDF con LaTeX (`paper/`): el reporte es interno y el repo ya tiene el pipeline de reportlab.
- **Redacción** (§6, compromisos):
  - ningún resultado elige la dirección;
  - "presente" no relevante nunca se presenta como evidencia de 2 a 3 puntos;
  - la fila 4 nunca se lee como "el déficit está en el modelo";
  - G(L2R) se escribe siempre como "lo que queda respecto de L2R";
  - la métrica de palabras rotas lleva siempre "no validada".

## Preguntas abiertas

- **Cuadrado orden × paralelismo:** k = 1 y threshold vienen del cp1, que corrió en la VM de Ciro. La identidad entre VMs no está medida (ver [[open-questions]]), así que esas diferencias pueden incluir la máquina `[hipótesis]`.
- **PARD en IFEval** viene del cp3: misma máquina, una semana antes, otro commit. Según el worker, el código de decodificación no cambió entre esos commits (`git diff` vacío).
- **La regresión por ítem tiene confusores:** las salidas más largas tienen más co-revelados y más chances de diferir. Se reporta también ajustada por longitud, y es exploratoria.
- **La primera divergencia no tiene piso de ruido:** no hay corrida con batches mezclados (§11).

## Ejecución (2026-11-21)

- **Salidas:**
  - análisis preregistrado en `checkpoint-4/analysis/tables/` (23 archivos);
  - mecanismo en `checkpoint-4/analysis/mechanism/` (con `analysis/divergence.py`, 19 tests);
  - figuras y extras en `checkpoint-4/plots/` (6 figuras; `checks.md` con 0 diferencias en 670 valores);
  - PDF en `reports/checkpoint_4/checkpoint-4-analisis.pdf` (24 páginas).
- **Se agregaron durante el análisis, después de mirar las salidas crudas** (no estaban en el plan de arriba):
  - `checkpoint-4/analysis/examples.py`: ejemplos crudos de la primera divergencia; tasa de palabras rotas según si dos piezas de la palabra salieron en el mismo forward (`co_revealed` dentro de la palabra; `pair_co_revealed` es entre palabras y se reporta aparte); si la palabra de la primera divergencia queda rota.
  - `checkpoint-4/analysis/flores_preamble.py`: preámbulos en el texto puntuado de FLORES+ y los contrastes sin esos pares (bootstrap pareado, 2.000 resamples). Su recálculo con todos los pares reproduce exactamente los valores preregistrados (Q1 0,40; Q2 0,23; G 4,05 y 4,28) [medido].
- **Hallazgos principales** [medido; nadie los revisó]:
  - FLORES+ cae en la fila 3 de la §6, y en accuracy todos los intervalos «no distinguen 0 de 2 pp».
  - Ninguna primera divergencia cae en un token no co-revelado.
  - Las palabras con piezas propias co-reveladas salen rotas mucho más seguido.
  - El preámbulo de FLORES+ explica el G de FLORES+ y la ventaja de k = 1 sobre L2R en FLORES+ español.

  El detalle y las salvedades están en el PDF y en [[open-questions]].
