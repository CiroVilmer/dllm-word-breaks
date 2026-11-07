---
type: research
status: draft
created: 2026-11-07
updated: 2026-11-07
author: ciro
written_by: claude-code
tags: [research, harness, audit, experiment-spec, issue-22, gap-analysis, batching]
stage: both
related: ["[[2026-11-02-harness-readiness-audit]]", "[[2026-11-06-ciro-final-worker-spec]]", "[[2026-11-07-ciro-harness-gaps]]", "[[2026-11-06-ciro-harness-gaps-final-spec]]"]
---

# Qué le falta al harness para el spec final del worker (issue #22)

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). No se construyó nada en esta sesión.
>
> **Método.** Cinco subagentes de solo lectura (`general-purpose`), uno por área, el 2026-11-07. Contrastaron el código de `main` (`c647795`) y de los PR #17 (`086f0a4`), #19 (`94eb580`) y #21 (`cc9764c`) con `specs/comparison_experiment/worker/prompt-final.md` (rama `cv/docs-worker-spec-final`, `0f10a76`) y `spec-final/`. Ninguna otra rama cuenta: las 8 ramas `cv/feat-*` están contenidas en `main` o en los PR (chequeado por patch-id). Sin GPU. `uv run pytest -q`: 1662 passed, 1 skipped; `ruff` limpio [medido, en `0f10a76`].
>
> **Sin revisión humana.** Toda cita `archivo:línea@rama` es `[fuente: leído por el subagente]`, salvo que diga `[hipótesis]`. Las citas de papers del área (a) salen de resúmenes de WebFetch del HTML, no de lectura textual: hay que verificarlas antes de usarlas en el paper. Las del área (d) se leyeron del PDF local (`literature/pdfs/2509.26328-fast-dllm-v2.pdf`, p. 1 y 8).

## Pregunta

Qué pieza del harness falta para correr `prompt-final.md` (Fast-dLLM v2 en batch global con caché de sub-bloque; top-k, threshold 0,9 y PARD; cuatro brazos E3b; control LLaDA a batch 1; Qwen2.5-7B como único AR; MGSM, FLORES+ e IFEval). Para cada una: cómo la construyeron otros, si se reusa o se construye, su tamaño y en qué orden va.

## Resumen

- **Lo que ya está** (una vez mergeados #17, #19 y #21):
  - convertidores con el split del piloto;
  - scorers lm-eval y chrF++;
  - `broken_words@2` con Hunspell (spylls);
  - bootstrap pareado de 10.000 remuestreos;
  - Wilson y kappa;
  - AR en batch por HF `generate`;
  - `check_env` y los tests de paridad en GPU de los tres modelos, sin caché de sub-bloque;
  - reanudación por muestra en `bench.py`.
- **El camino crítico es el decoder en batch de Fast-dLLM v2** con `use_block_cache=True`. No existe en ninguna de las cuatro raíces. De él dependen los brazos, PARD, el smoke de latencia, el chequeo de memoria, el escritor de traza en batch y casi todas las tablas.
- **Hay que decidir antes de construir:**
  - si el decoder en batch es un segundo loop o una extensión de `decode()`;
  - la definición de palabra (`\S+` en el código, `\p{L}+` en §2.6);
  - la regla que asigna una posición enmascarada a una palabra (OD-51);
  - el contrato de filas `items/0` frente a `spec-final/results-schema.md`;
  - una dependencia para los PNG (matplotlib).
- **Bugs en código ya escrito, verificados por mí con `git show` en esta sesión:**
  - `BOOT_SEED = 12345` (`contrasts.py:63` en #17 y #19); el spec pide semilla 0;
  - `decide()` asigna Yes/Reverse antes que No (`label = YES if yes else REVERSE if rev else fallback`), y el prompt pide No primero;
  - `flores_text` corta en el salto de línea y después hace `strip()` (`scoring/flores.py@#19`), así que una salida que empieza con `
` queda vacía;
  - la palabra es `\S+` (`tokenization/words.py:16@main`).
- **Sin verificar por mí:** que el bootstrap no estratifique por benchmark (lo reporta el subagente c).
- **Descartado:** el subagente e dijo que `result.json` no se escribe de forma atómica. El bench escribe en `samples/<sid>.tmp/` y renombra (`runner.py:234-245@main`), y al reabrir borra los `.tmp` (`:223-226`). El escritor en batch tiene que pasar por ese `RunWriter`.

## Tabla de gaps

Columnas: requisito (sección del prompt) | existe | falta | fuentes | reusar o construir | tamaño | depende de | toca contrato compartido | orden (tarea del plan, abajo).

### (a) Decoder en batch de Fast-dLLM v2

| Requisito | Existe | Falta | Fuentes | Reusar/construir | Tam. | Depende de | Contrato | Orden |
|---|---|---|---|---|---|---|---|---|
| Decoder en batch sobre `batch_sample`, `use_block_cache=True`, bloque 32, sub-bloque 8, greedy, stop `<\|im_end\|>`, batch 16 u 8 (Models and execution) | `models/fast_dllm_v2.py:1-2,143-173@main` (batch 1, sin caché); `decode()` rechaza prompts que no son 1-D (`loop.py:260@main`) | dimensión de batch, forward con caché de bloque, fin por fila, corte por stop por fila | NVlabs/Fast-dLLM `v2/generation_functions.py@a9b81e4` (L17-168; refresco de caché a lo ancho del batch L101-109; filas terminadas sacadas L142-157); modeling.py de HF `Fast_dLLM_v2_7B@0661abf5` (= `models.yaml`); 2509.26328 §3.3 (relleno a la derecha con [MASK]) | portar la lógica oficial; reusar `count.py` y `windows.py` donde encajen | L | T1 (decisión del loop) | `decode()` o segundo loop: **sí** | T4 |
| Oráculo textual de `batch_sample` (chequeo a) | `tests/support/official_v2.py@main` es la transcripción batch 1 y sin caché del 1.5B, no `batch_sample` | `tests/support/official_v2_batch.py` (Apache-2.0) con contador de forwards; stub con batch y caché de bloque en `stub_v2_model.py` | idem | construir | M | — | solo tests | T4 |
| Chequeo b (batch 1, sin caché, top-k = loop del harness) | `decode()`, `TopK`; el test del stub cubre solo threshold | un caso de oráculo top-k | `count.py:15-34@main` | reusar | S | — | no | T4 |
| Chequeo d (acuerdo batch vs batch 1) | nada | script de acuerdo sobre las salidas del smoke | — | construir | S | T7 | no | T7 |
| Largos de prompt mezclados | `speed/batching.py@#21` (relleno a la izquierda, solo para HF `generate`) | adoptar la convención oficial: relleno a la derecha con `mask_id`, sin máscara de atención (`eval.py` L228-246) | eval.py `@a9b81e4` | decisión + construir | S | T1 | contrato del decoder | T4 |
| Forwards por fila (forwards en que la fila tenía una posición enmascarada en su sub-bloque activo) + total del batch | contadores solo de batch 1 (`types.py:60-77@main`) | contador por fila dentro del loop; total por separado | definición en el prompt; el código oficial no devuelve conteos | construir | M | T4 | traza (`Totals`): sí | T4/T6 |
| `reveal_fwd` por token con índice de forward del batch | `sample.py` (forward de batch 1) | índice de forward del batch y de la fila | — | extender | M | T4 | traza: sí | T6 |
| Despacho desde `bench.py`: clave `engine` para el camino v2 en batch (como `engine: hf-generate` de #21), `batch`, clave `grouping` para los brazos, tipo de rate PARD; dispatch en `execute.py` | `bench/spec.py:78-81@main` solo conoce `threshold`, `steps_fraction`, `topk`, `autoregressive`; #21 agrega `engine` y `batch` solo para AR (`spec.py:91,187-193@#21`) [verificado por mí] | todo lo demás | — | extender el patrón de #21 | M | T4, T5 | **formato del spec de bench: sí (preguntar)** | T6 |
| Escritura en disco legible por `score`, `rows`, `report`, `export-annotation` y por la reanudación | `RunWriter` (`runner.py:159-231@main`), `done_ids` (`plan.py:121@main`); `StepRow` tiene `extra="forbid"` | una muestra de traza v0 por fila; campos aditivos de batch | `trace/schema.py@main` | extender | M | T4 | traza: sí (aditivo) | T6 |

### (b) Reglas de conteo, brazos de agrupamiento, PARD, faltante

| Requisito | Existe | Falta | Fuentes | Reusar/construir | Tam. | Depende de | Contrato | Orden |
|---|---|---|---|---|---|---|---|---|
| top-k k ∈ {1,2,4,8} dentro del sub-bloque | `TopK` (`count.py:16-32@main`); `windows.py:11-48` | ruta en batch; hoy el faltante es silencioso (devuelve min(k, n)) | el muestreador oficial solo trae threshold (`generation_functions.py@a9b81e4` L98-118) | reusar por fila | S | T4 | faltante: sí | T5 |
| threshold τ = 0,9 | `Threshold` (`count.py:55-81@main`; `>` estricto, argmax forzado) = oficial `x1_p > threshold` (L118@a9b81e4; el default de la firma es 0,95, el spec usa 0,9) | ruta en batch | idem | reusar por fila | S | T4 | no | T4 |
| PARD | nada; `build_planner` rechaza reglas desconocidas | regla de conteo + registro | 2607.24306 §4: prefijo contiguo aceptado más a la izquierda, con la posición enmascarada más a la izquierda como fallback (no argmax); §5 y App. C.2: c = 0,9 para Fast-dLLM v2, sub-bloque 8 [fuente: PDF leído por el subagente b]. No se encontró código oficial (`gh search`) | construir | M | T5 (interfaz) | planner, registro | T5 |
| `co-reveal` | `grouping.py:10-21@main` | — | — | reusar | — | — | no | — |
| `one-per-word`, `random-paced`, no-adjacent-pair, placebo de fronteras corridas (§6.0) | nada; `StepView` no tiene ids de palabra (`types.py:127-146@main`) | id de palabra por candidato (OD-51), RNG por fila, regla con restricción de adyacencia, segmentación corrida | spec-final §6.0; ADR-0001; `is_predicted_word_start` solo mira 'Ġ' (`tokenization/words.py:19-22@main`) | construir | M-L | T1 (OD-51), T5 | **interfaz del planner: sí (PR)** | T5 |
| Faltante y tokens realizados (tabla 38 / T3b.1) | `shortfall_steps` diferido (`items_draft_map.py:191@#19`); `tpf_content`/`tpf_raw` existen (`items.py:36-38@#19`) | `requested` y faltante por paso, contados en el loop | `shells.md:336-350` | construir | S-M | T5 | traza y planner: sí | T5/T6 |
| Identidad a 1 token por paso (chequeo c) | `tests/support/ties.py@main` | el test | — | construir | S | T5 | no | T5 |

### (c) Datasets, scoring, estadística

| Requisito | Existe | Falta | Fuentes | Reusar/construir | Tam. | Depende de | Contrato | Orden |
|---|---|---|---|---|---|---|---|---|
| Convertidores MGSM 250, FLORES+ 1012, IFEval 541; ids pareados; 50 de piloto; 200/962/491 principales | `data/benchmarks.py:174-218,246-280@#17`; piloto por mezcla con semilla 20261102 (`:43-44,301-327`), registrado en los meta | FLORES gated (`datasets/gated/`): necesita acceso en la VM | §2.2 | reusar | S | merge #17 | no | T0 |
| Corte de FLORES: primer salto de línea después de quitar el blanco inicial (DT7) | `scoring/flores.py:47-52@#19` corta primero y quita el blanco después, así que un `\n` inicial deja vacía la hipótesis | cambiar el orden + test | §2.2 | arreglar | S | decisión humana | no | T2 |
| Scorers MGSM flexible, chrF++ de corpus, IFEval strict a nivel prompt | `scoring/quality.py:46-51@#19`, `lm_eval_replay.py@#17`, `scoring/flores.py@#19` | — | lm-eval 0.4.13, sacrebleu 2.6.0 | reusar | — | merges | no | T0 |
| `broken_words@2` es/en, subtipos, por 100 palabras, τ 1,5 / 2,0 | `metrics/broken_words_v2.py:89-90,341-435@#17`; Hunspell vía spylls (`metrics/hunspell.py:148`): **sí usa Hunspell** [fuente] | (1) palabra = `\S+` (`tokenization/words.py:16@main`), §2.6 dice `\p{L}+`; (2) parámetros que no están en §2.6: `MIN_SPLICE_PART=2`, `PREFIX_ZIPF=3.0`, regla de guiones, omisiones de url/latex, `DUP_ALLOWLIST`; (3) es_UY descartado; (4) el test con léxico real se salta sin diccionarios | §2.6; diccionarios LibreOffice `@4f1df64` | adaptar la definición; registrar desvíos | M | T1 | métrica (denominador) | T2 |
| Submuestra LLaDA 25 % (semilla 0, mismos ids en es y en: 50 MGSM, 240 FLORES) | falta; `-sub100` es otra cosa | opción `-llada25` en el builder | stdlib | construir | S | — | no | T2 |
| Bootstrap de 10k, semilla 0, es y en juntos | 10.000 (`contrasts.py:62@#17`), sorteo conjunto por par; **semilla 12345** (`:63`) | semilla 0 | §2.7 | arreglar | S | — | no | T2 |
| Remuestreo dentro de cada benchmark + contraste combinado MGSM+FLORES+IFEval | falta; un solo arreglo combinado (`contrasts.py:515`); `contrast_rows` falla si las filas cruzan benchmarks (`items.py:764-790@#19`) | argumento de estratos; combinación entre benchmarks | prompt "Intervals" | construir | M | — | no | T2 |
| Etiquetas de la tabla 37 (No → Yes → Reverse → Inconclusive, δ = 1) | `decide()` `contrasts.py:783-837`; **revisa yes/reverse antes que no** (`:820-823`); agrega "No (effect below δ)" | arreglar la precedencia; renderer de la tabla 37 | prompt "Labels"; prereg §2.2 | arreglar + construir | S | — | no | T2 |
| SDE / recálculo de potencia (§2.8) | `contrasts.py:932-990@#19` (SE × √(n_piloto/n_total)) | driver; `n_full` del contraste combinado sin definir (962, 1653 o por benchmark) | §2.8; prereg §4.2 | reusar + driver | S | decisión | no | T2 |
| Tabla 36: precisión + Wilson, kappa; recall "not estimated" | `analysis/validation.py:36,57,96@#17` | renderer; `gate_estimates` calcula recall, y el prompt dice que no se estima | statsmodels / sklearn para tests cruzados (no leídos) | reusar | S | etiquetas humanas | no | T9 |
| Planilla de anotación (100 marcadas, 50 sin marcar multi-token, 2.º etiquetador en 50+50) | `export_annotation_v2` (`analysis/broken_words_v2.py:239-294@#17`) | columna del 2.º etiquetador y su subconjunto; aviso de faltante visible (hoy solo en el CSV de pools) | — | extender | S | — | no | T2 |
| E0 / tabla 35: tokens por palabra y % multi-token (qwen2.5, llada), sobre las referencias de FLORES+ | falta (`tokenization/__init__.py:3`: "Planned") | `tokenization/fertility.py` | tokenizers de HF | construir | M | T1 (palabra) | no | T3 |

### (d) AR en batch, chequeo de memoria, smoke de latencia

| Requisito | Existe | Falta | Fuentes | Reusar/construir | Tam. | Depende de | Contrato | Orden |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B greedy `generate` en batch, ruta `dllm-ids`, stop [151645], salidas guardadas | `models/ar_generate.py:112-190@#21` (`attention_mask`, `use_model_defaults=False` en :131); `bench/execute.py:681-735@#21` | test en CPU de batch 8 vs batch 1; test en GPU del 7B (no corrido); pad id de Qwen sin chequear | transformers 4.57.6 `generation/utils.py:604` | reusar | S | merge #21 | bench spec (`engine: hf-generate`) | T0/T7 |
| Chequeo de memoria: 16 IFEval más largos, EOS suprimido hasta 1280, v2 con caché y Qwen; pico allocated **y reserved** | Qwen: `min_new_tokens` (`speed/ar.py:188-200@main`); orden por largo (`speed/batching.py:28-37@#21`); solo allocated (`speed/ar.py:347`) | reserved; supresión de EOS en v2 (hoy solo LLaDA, `profiles.py:320-322`); selección de los más largos; modo de memoria | — | construir | S+M | T4 | no | T7 |
| Smoke, lado AR: batch 1/8/16, warmup fuera, palabras/s, tokens/s | `run_speed` (`speed/ar.py:247-348@main`, sync antes y después) | devolver los tokens de salida (el chequeo d los necesita); palabras/s | — | extender | S | — | no | T7 |
| Smoke, lado dLLM: sin sync por forward | nada; el loop sincroniza en cada forward (`loop.py:34-47@main`); `batch_sample` oficial tiene syncs implícitos: `if mask_idx.sum() == 0`, `finished_flag.all()`, `.nonzero()` (L59-98@a9b81e4) [verificado por mí en la copia descargada] | contadores en el dispositivo y un sync por batch, dentro del decoder en batch | — | construir | M (L si hay que reescribir los syncs oficiales) | T4 | segundo camino de tiempo: sí | T4/T7 |
| Rango de la literatura escrito antes de medir | nada | el archivo | 2509.26328 Fig. 1(a) p. 1: 2,54× sobre Qwen2.5-7B-Instruct, A100, GSM8K; Fig. 1(b): batch 1 39,5 vs 102,5 tok/s, batch 4 113,2 vs 217,5; Fig. 5 p. 8: 1,5× (A100) y 1,8× (H100) a batch 64, τ = 0,9 con caché de sub-bloque; la regla de la Fig. 1 no está dicha [fuente: PDF, leído por el subagente d; los valores de la Fig. 5 son lecturas del gráfico] | construir | S | — | no | T7 |
| `check_env --forward` y paridad en GPU de los tres modelos | `check_env.py:80-122@main`; v2-7B y LLaDA en `tests/gpu/` (15/15 y 14/14 en L4, bf16 [medido por Ciro, `2026-10-24-large-model-adapters.md:111`]); Qwen-7B solo en `#21` (no corrido) | paridad de v2 **con** caché de sub-bloque; caso Qwen-7B en `main` | `models.yaml:14-16,34-36,82-84` | reusar + agregar | S | T4 | no | T4/T7 |

### (e) Contrato de salida, tablas, plots, runbook

| Requisito | Existe | Falta | Fuentes | Reusar/construir | Tam. | Depende de | Contrato | Orden |
|---|---|---|---|---|---|---|---|---|
| `items/0` frente a `spec-final/results-schema.md` | `items.py:70-192@#19` (111 columnas en `_COLUMNS`, contadas por mí; el subagente dijo 72), reconciliado contra el borrador `spec-claude` | `out_text`, `retok_tokens`, `out_words` (`\p{L}+`), `tokens_per_word` canónico (OD-89), nombres `bw_*` del spec, `bw_metric_valid`, `engine`, columnas de batch y tiempo, `gpu_name`, `decoding`; fidelidad y gramática siempre nulas (ninguna tabla del prompt las necesita) | `results-schema.md` | reconciliar → `items/1` | L | T1, T6 | **contrato de resultados: sí (PR)** | T6 |
| Plots 30-34 | nada; plotting "planned" (`ARCHITECTURE.md:25`) | un script por plot; pie con L4, bf16, batch, decoding, SHA y CSV | `shells.md` F3a.1, F3a.2, F3b.1 | construir | M c/u | T6; matplotlib (dependencia nueva) | no | T9 |
| Tablas 35-43 | estadística en `contrasts.py` y `validation.py` | un renderer por tabla, a CSV y markdown | `shells.md` T0.1, T3b.1, T3b.2 | construir | S-M c/u | T2, T6 | no | T9 |
| `RESULT.md`, `COST.md` (horas por celda y checkpoint + proyección con el throughput medido), `PROGRESS.md`, `RUNLOG.md`, `DONE`, `HUMAN_APPROVED` | nada (0 resultados de grep); `bench plan` estima con la mediana de `wall_s`, sin batch en la clave (`plan.py:11-12,133-194`), y saca a los AR del total | ledger, proyección que tenga en cuenta el batch, gate entre checkpoints | prompt "Budget", "Output contract" | construir | M | T4 | `bench plan` (solo el estimador) | T9 |
| Reanudación ante el corte duro de la VM | atómica por muestra en el bench: `<sid>.tmp/` y rename (`runner.py:234-245@main`), limpieza al reabrir (`:223-226`), `done_ids` saltea `.tmp` (`plan.py:121-131`) [verificado por mí] | que el escritor en batch use `RunWriter`; `--max-hours` cuenta por proceso, no el reloj de la VM (`execute.py:421`) | — | reusar; agregar un test de corte en medio de un batch | S | T6 | no | T6/T8 |
| Runbook L4 | `vault/55-runbooks/runbook-gcp-l4.md` desactualizado: solo 1.5B/0.6B, Dream, sin `--max-run-duration`, sin `HF_TOKEN`/FLORES, sin Hunspell | actualizarlo | — | actualizar | S | T0-T9 | no | T10 |

## Plan de construcción propuesto `[hipótesis: orden propuesto, sin revisión humana]`

Cada tarea en su propia rama y worktree, con TDD sobre los stubs de CPU. Las que tocan contratos compartidos van por PR con revisión humana (AGENTS.md).

| Tarea | Contenido | Tamaño | Depende de | Paralelo con |
|---|---|---|---|---|
| **T0** | Merge de #17, después #19 y #21 (retarget + rebase, con el conflicto de docs); fast-forward de `cv/docs-harness-log` | — | revisión de Ciro | — |
| **T1** | Decisiones humanas (abajo) | — | — | T0 |
| **T2** | Arreglos de estadística y datos: semilla 0, precedencia de etiquetas, estratos + combinación, driver del SDE, `-llada25`, corte de FLORES, columna del 2.º etiquetador, definición de palabra en `broken_words@2` | M | T0, T1 | T3, T4, T8 |
| **T3** | E0 / tabla 35 (`tokenization/fertility.py`) | M | T1 (palabra) | T2, T4 |
| **T4** | **Decoder en batch de v2** con caché de sub-bloque: oráculo `official_v2_batch.py`, stub con batch y caché, adapter nuevo (el de batch 1 queda bit-estable), loop con contador por fila, timer sin sync, supresión de EOS; chequeos a, b, c sobre CPU | L | T1 (loop, relleno) | T2, T3, T8 |
| **T5** | PR de interfaz del planner (id de palabra, `requested`/faltante, RNG por fila) + brazos + PARD + test de identidad | M-L | T1 (OD-51), T4 (forma por fila) | T6 |
| **T6** | Campos aditivos de traza para batch, escritor por fila, `items/1` reconciliado con `results-schema.md` | M-L | T4 | T5 |
| **T7** | Lado AR del smoke (tokens, palabras/s, reserved), modo de memoria, archivo del rango de literatura, script del chequeo d, caso Qwen-7B en GPU | S-M | T0, T4 | T5, T6 |
| **T8** | Reloj de la VM para `--max-hours` y test de reanudación cortando a mitad de un batch | S | T6 | — |
| **T9** | Renderers de tablas 35-43, plots 30-34, `RESULT.md`/`COST.md`/gate | M-L | T2, T6, matplotlib | — |
| **T10** | Runbook L4 | S | todo | — |

Después, en GPU y corrido por un humano: paridad de v2 con caché en la L4, el caso Qwen-7B, y `check_env --forward` de los tres modelos.

## Decisiones que necesitan a un humano

1. **Loop.** ¿El decoder en batch es un segundo loop (rompe el invariante "un solo loop dueño del forward") o una extensión de `decode()` (cambia un contrato compartido)? Cualquiera de las dos cambia `ARCHITECTURE.md` y quizás pida ADR.
2. **Relleno de largos mezclados:** ¿convención oficial (relleno a la derecha con `mask_id`, sin máscara de atención)? Hace que batch y batch 1 difieran por construcción, y el chequeo d mide eso.
3. **Definición de palabra:** `\S+` (código) o `\p{L}+` (§2.6). Cambia el denominador de la métrica de decisión, las tablas 35 y 42, y forwards por palabra.
4. **OD-51:** regla que asigna una posición enmascarada a una palabra. Más la segmentación y las colisiones del placebo, el "4" de `random-paced` frente a k, y si el RNG por fila es compatible con planners puros.
5. **Contrato de filas:** pasar `items/0` a `items/1` según `spec-final/results-schema.md`. ¿Quién lo revisa?
6. **Dependencia nueva:** matplotlib para los PNG.
7. **Parámetros de `broken_words@2` que no están en §2.6:** ¿aprobados o se registran como desvío?
8. **`n_full` del SDE de la tabla 37:** 962, 1653 o por benchmark.
9. **Corte de FLORES (DT7):** ¿quitar el blanco antes de cortar?
10. **Formato del spec de bench:** claves `engine` (camino v2 en batch), `batch`, `grouping` y el tipo de rate PARD (ask-first en AGENTS.md).
11. **Ancho de la banda del rango de literatura:** el spec pide que el ratio inglés caiga en el rango, pero hay un solo punto a batch 1 (2,54×) y la regla de decodificación de la Fig. 1 no está dicha.

## Problemas del spec encontrados (para #22)

- spec-final cita la regla de PARD en §3; el texto está en §4 [fuente: subagente b, PDF].
- §11.3 exige recall ≥ 0,80 para "validated"; el prompt usa solo precisión y kappa, y dice que el recall no se estima.
- §2.7 nombra una etiqueta "No (effect below δ)" que el prompt no tiene. El prompt gana.
- PARD a escala de bloque o de sub-bloque: la notación `M^b_s` del paper sugiere bloque [hipótesis].
- spec-final cita 2608.25505 §6.2 para "random grouping can beat confidence"; el subagente b no encontró ese resultado en el PDF [sin verificar].
- Batch-1 y batch global: el refresco de caché del código oficial es a lo ancho del batch (`(x_t[:, -block_size+small_block_start_idx] == mask_id).any()`, L102@a9b81e4 [verificado por mí]), así que la ruta de caché de una fila depende de sus vecinas.

## Seguimiento de la revisión de #17 (2026-11-07, subagente; mergeado con estos pendientes)

Van a T2. Ninguno bloqueó el merge [fuente: revisión de #17, sin revisión humana].
- Los `until` de lm-eval no se aplican por defecto (`apply_until=False`, `lm_eval_replay.py:284,330`). En MGSM, flexible-extract podría tomar un número posterior a la respuesta. Lo decide Ciro antes de puntuar el piloto.
- En las claves 1122 y 1129 de IFEval, lm-eval sortea una letra al azar, y el resultado depende del RNG de cada llamada. Hay que excluir esas claves o fijar la semilla por ítem.
- El prompt pide un "campo de split del piloto"; #17 usa archivos `-pilot`/`-main` con la lista de pares en el `.meta.json`. Ajustar el prompt o el código.
- Docs desactualizados:
  - `contrasts.py:48-50` dice que numpy es de dev, pero ahora es de runtime;
  - `validation.py:2-3` incluye el recall en el gate;
  - `hunspell.py:9` marca `[measured]` sin enlazar la corrida.
- El grupo `scoring` está en `default-groups`: `uv sync` en la VM baja unos 70 paquetes y los modelos de spaCy desde GitHub. Hay que confirmar la aprobación de lm-eval, sacrebleu y spylls.
- Tests en la rama de #17: 1872 passed, 4 skipped [medido por el subagente]. Después de mergear los tres PR, en la rama de #21: 2049 passed, 15 skipped [medido por el subagente].

## Fuentes externas

| Fuente | URL | Qué aporta |
|---|---|---|
| Fast-dLLM v2 oficial | https://github.com/NVlabs/Fast-dLLM (`v2/generation_functions.py`, `v2/eval.py`, `a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b`) | `batch_sample`, caché de bloque, relleno; Apache-2.0 |
| Remote code 7B | https://huggingface.co/Efficient-Large-Model/Fast_dLLM_v2_7B (rev. `0661abf5f9f0ee338970d091052a26c8efa51974`) | ruta de la caché de bloque (modeling L441-530) |
| Fast-dLLM v2 | arXiv 2509.26328 (§3.3, §4.1, §4.2, Fig. 1, 4, 5) | batch, caché, τ = 0,9, rango de velocidad frente a Qwen2.5-7B |
| PARD | arXiv 2607.24306 (§3.3, §4, §5, App. C.2) | regla del prefijo, c = 0,9 para v2 |
| Efectos de batch | arXiv 2510.18480 (§5.1.2, §5.3.2, Fig. 6), 2510.04146 (§3.5, Fig. 4) | las ganancias se achican con el batch; no comparan salidas |
| ZHZisZZ/dllm | https://github.com/ZHZisZZ/dllm | muestreador en batch (no se confirmaron relleno ni caché) |
| transformers 4.57.6 | `generation/utils.py:604` en `.venv` | ids de posición desde la máscara en `generate` |

## Preguntas abiertas

- Todas las de "Decisiones que necesitan a un humano".
- El pad id de Qwen (151643 esperado, sin chequear).
- Cómo cuenta los forwards por fila el código oficial, que saca filas terminadas a mitad de un bloque.
- Si el remote code del 1.5B y el del 7B son byte-idénticos (comentario en `models.yaml`, sin verificar).
- Si la versión pineada de transformers sirve para la caché de bloque de v2 (sin verificar).
