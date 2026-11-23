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

## Segunda ronda (2026-11-22): medición antes del veredicto

Pedido de Ciro después de discutir el Cuadro 13. Se escribió antes del código.

- **Fuentes nuevas.**
  - Paper de Fast-dLLM v2 (2509.26328): §3.2, §4.1 y Tabla 1, verificados con el texto extraído del PDF. Parte de Qwen2.5-7B-Instruct y entrena con un subconjunto de LLaMA-Nemotron. El control «Nemo-FT» (next-token prediction con los mismos datos) mantiene IFEval (69,5 contra 70,8) y sube GSM8K (84,1). Fast-dLLM v2 cae en IFEval (61,4) y en MATH (61,6).
  - Card de `nvidia/Llama-Nemotron-Post-Training-Dataset`: no declara idiomas. Tiene unos 22 M de muestras de math y 10 M de code.
  - Card de `BSC-LT/IFEval_es`: traducción profesional de una sola persona; mismos 541 prompts y tipos de instrucción.
  - lm-eval 0.4.13: los verificadores de `ifeval_es` cuentan con spaCy y usan `langdetect`; los de inglés usan NLTK y regex.
  - Shi et al. 2022 (MGSM): traducción profesional y respuesta entera.
- **Qué se construye (todo en CPU, análisis de sensibilidad; el puntaje oficial no cambia, porque cambiarlo es un cambio de spec que decide el equipo):**
  1. **FLORES+ con la línea de la traducción.**
     - Regla: si la primera línea termina en «:» y hay más texto, se puntúa la primera línea no vacía siguiente; si no, la primera línea, como hoy.
     - Para todas las celdas de FLORES+ con run dirs: cp1 (k = 1, 2, 4, 8 y threshold, en el checkout `dllm-planners-analysis`), cp3 (Qwen) y cp4 (L2R y PARD).
     - Chequeo previo: con el corte oficial, las estadísticas tienen que dar idénticas a `chrf_stats` de `items.csv`.
     - Referencias: `build_benchmarks.py build flores-plus-devtest --offline`, desde la caché de HF.
  2. **IFEval por tipo de instrucción**, con la re-puntuación de lm-eval (`scoring.lm_eval_replay.score_results`) sobre las salidas guardadas de Qwen, k = 1, L2R y PARD. Chequeo previo: el nivel de prompt tiene que dar igual que `quality_primary`.
  3. **MGSM con `strict-match`** contra `flexible-extract`; los dos ya están en `items.csv`.
  4. **Idioma de una muestra de LLaMA-Nemotron.** Se bajan rangos de bytes de cada jsonl con HTTP Range en offsets aleatorios (semilla 0) y se detecta el idioma con `langdetect`. Sin bajar los archivos enteros y sin datos del usuario en las requests. Sesgo conocido: muestrear por offset de bytes favorece las filas largas.
- **Resultados de la segunda ronda** [medido; nadie los revisó]:
  - **FLORES+ con la línea de la traducción** (`analysis/flores/rescored_contrasts.csv`; el puntaje oficial recalculado coincide con `items.csv` en las 8 celdas):
    - G contra Qwen: k = 1 pasa de +2,31 a +0,00 [−0,68; +0,68]; threshold, de +2,77 a +0,45; L2R, de +4,05 a −0,65 [−1,35; +0,03]; PARD, de +4,28 a −0,41.
    - Con co-reveal paralelo el déficit sigue: k = 2 +3,09, k = 4 +7,60, k = 8 +4,28.
    - Q1 (+0,40) y Q2 (+0,24) no cambian.
  - **IFEval por tipo de instrucción** (`analysis/ifeval/`; el nivel de prompt coincide con `items.csv` en las 4 celdas):
    - La pérdida extra del español se concentra en `punctuation:no_comma` (L2R 32 % contra 85 % de Qwen en español; 79 % contra 97 % en inglés) y `startend:end_checker` (32 % contra 77 %).
    - Sin los prompts con esas dos instrucciones (409 de 491 pares), la brecha extra baja de +5,1 a +2,4 pp.
    - Las despedidas tipo «Espero que esto te ayude… ¡Que tengas un gran día!» aparecen en 79 de 491 salidas en español de L2R, contra 22 de Qwen (regex).
  - **MGSM:** `strict-match` da 0 % en todas las celdas, porque el prompt no pide «La respuesta es»; no sirve para comparar.
  - **LLaMA-Nemotron:** 0 de 1.600 registros muestreados en español (`analysis/nemotron/language.csv`).
- **Documentos** (2026-11-22, pedido de Ciro):
  - `reports/checkpoint_4/checkpoint-4-lectura-critica.pdf`: 7 páginas para el equipo y el profesor, con la propuesta de reorientar la línea principal al lado modelo;
  - el análisis completo pasó a `reports/checkpoint_4/completo/`, con un anexo B para esta ronda;
  - números extra en `checkpoint-4/analysis/style/` (`style_checks.py`): brechas con IC, G de IFEval sin `no_comma` ni `end_checker`, despedidas y MGSM ganados y perdidos.
- **Revisión humana (2026-11-22):** Ciro revisó y dio por bueno el documento corto `reports/checkpoint_4/checkpoint-4-lectura-critica.pdf`. Esta nota, el análisis completo y los scripts siguen sin revisión humana tabla por tabla.
