---
type: research
status: draft
created: 2026-11-02
updated: 2026-11-02
author: ciro
written_by: claude-code
tags: [research, results, scoring, flores, contrasts, issue-14]
stage: 2
related: ["[[2026-11-02-lm-eval-replay]]", "[[2026-11-02-contrast-statistics]]", "[[2026-11-02-comparison-metrics]]", "[[2026-11-02-benchmark-datasets]]", "[[2026-11-02-broken-words-v2]]", "[[2026-11-02-analytic-forward-cost]]", "[[ADR-0007-claims-and-evidence]]", "[[open-questions]]"]
---

# Filas por ítem: de los runs a los contrastes (WP-L)

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Borrador escrito ANTES del código; la sección "Resultado" se completa al final. **Ningún humano la revisó.** La lista de columnas es un contrato compartido (`AGENTS.md`: pasa por un PR con revisión humana).

## Pregunta

¿Cómo se pasa de `runs/<run_id>/` (trazas del bench) a una fila por (celda, ítem, seed) con calidad, métricas de lenguaje y costo, en un CSV de columnas fijas (`decisions/05`: "one results CSV with fixed columns"), y de ahí a los contrastes de `analysis/contrasts.py`? Tres piezas: (1) scorer de chrF++ para FLORES+, (2) el emisor de filas con una lista de columnas versionada, (3) un test de punta a punta en CPU que atraviese todos los paquetes construidos por separado.

## Notas del vault y código existente consultados

- Decisiones: `specs/comparison_experiment/decisions/02-metrics.md` (§1.1 métricas por benchmark, §1.2 broken words, §1.3 costo, §3 estadística) y `05-plots-and-tables.md` (lista mínima de tablas y figuras) `[fuente: decisions/02 y 05, leídos en esta sesión]`; `04-benchmarks.md`: FLORES+ devtest completo, ambas direcciones, cap 128, "output cut at the first newline" `[fuente: decisions/04 §3, fila Proposal]`.
- Borrador del esquema: `spec-claude/results-schema.md` (145 columnas, un borrador de una sola pasada) y su revisión `reviews/2026-11-02-spec-claude-review.md` §3.3 (row_id, engine, tokens por palabra, columnas que hoy dependen de trazas) `[fuente: ambos archivos del worktree de la spec, leídos; borrador, no contrato]`.
- Código: `scoring/lm_eval_replay.py` (`score_results` usa `result["sample_id"]` como id del ítem y llama a `key(task, doc_id, doc)` para TODOS los docs de la tarea, no solo los que tienen salida); `data/benchmarks.py` (ids `<bench>-<lang>-<n>`, `pair` sin idioma, FLORES sin `task`, `doc_id` = id de la oración, revisión dentro de `source` como `repo@sha:...`); `analysis/contrasts.py` (el ítem es la unidad de remuestreo; `chrf_sentence_stats`, `chrf_metric`; `_row` hace `float()` de cada stat); `metrics/broken_words_v2.py` y `analysis/broken_words_v2.word_counts`; `speed/cost.py` (`sample_cost`, `kv_policy_for`) y `speed/arch.py` (`load_dims` lee `.env` y puede ir a la red); `bench/` (`expand`, `Cell.slug`, `finalize`); `trace/sample.py` (totales del `result.json`).

## Fuentes externas

| Fuente | URL / archivo | Qué aporta |
|---|---|---|
| sacrebleu 2.6.0, `sacrebleu.py` (instalado) | `.venv/Lib/site-packages/sacrebleu/sacrebleu.py` L353, L419 | La CLI hace `line.rstrip()` en hipótesis y referencias: eso es "strip as sacrebleu expects" `[fuente: código instalado, leído]` |
| sacrebleu 2.6.0, `metrics/chrf.py` | https://github.com/mjpost/sacrebleu/blob/v2.6.0/sacrebleu/metrics/chrf.py | chrF++ = `CHRF(word_order=2)`; con `whitespace=False` los espacios no entran en los n-gramas de caracteres y las palabras salen de `split()`, así que espacios al borde no cambian las estadísticas `[fuente: código; medido en esta sesión: " the cat " vs "the cat" dan 100.0 ambos]`; firma `chrF2++ ... nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0` `[medido]` |
| lm-eval 0.4.13, YAML de tareas | `lm_eval/tasks/mmlu_prox/es/_es_lite_template_yaml`, `lm_eval/tasks/ifeval/ifeval.yaml` | MMLU-ProX: filtro `custom-extract`, métrica `exact_match`; IFEval: `prompt_level_strict_acc`, `inst_level_strict_acc` (lista por instrucción), `*_loose_*`, filtro `none` `[fuente: YAML instalados, leídos]` |
| lm-eval, filtro `regex` | lm-eval 0.4.13 `filters/extraction.py` | Sin match devuelve `"[invalid]"` (lo usa el test existente `test_score_lm_eval.py`) `[fuente: test existente; el código del filtro no lo releí]` |
| Python `csv` | https://docs.python.org/3/library/csv.html | `newline=""` al abrir; CSV no distingue null de "" (por eso un lector tipado) |

## Qué existe

- Calidad: el replay de lm-eval existe y está probado (MGSM, MMLU-ProX, IFEval en; IFEval_es rechazado). No hay pegamento que agrupe por tarea, arme la clave `(task, doc_id) -> item id` desde el dataset ni elija la métrica primaria por benchmark.
- chrF++: `contrasts.chrf_sentence_stats` y `chrf_metric` existen; no hay scorer de FLORES (corte en el stop, corte en el primer salto de línea, firma, puntaje de corpus).
- Broken words v2: filas por palabra en `results/<exp>/metrics/broken_words@2/`; `word_counts` da los conteos por palabra a un τ.
- Costo: `speed/cost.sample_cost` da FLOPs y bytes por muestra desde `steps.jsonl`.
- No existe ningún CSV por ítem ni adaptador filas -> `contrasts.ItemRow`.

Reutilizar todo lo anterior; construir solo el pegamento.

## Enfoque elegido

1. `scoring/flores.py`: `flores_hypothesis(result, manifest)` corta en el primer stop token (`metrics.words.cut_at_stop`, como `score_results`), después en el primer `"\n"` (regla decidida; es lo que hace el `until: ["\n"]` de lm-eval), y aplica `strip()`; `score_flores(...)` devuelve filas por oración con las 24 estadísticas suficientes de chrF++, el chrF++ de oración (solo para mostrar), el puntaje de corpus de `CHRF(word_order=2).corpus_score` y la firma. Campos por fila: si el corte por salto de línea cambió la salida, cuántos caracteres sacó y si dejó la hipótesis vacía. No se hace `lstrip` antes del corte: un salto de línea inicial deja la hipótesis vacía; eso se cuenta y se propone al humano `[hipótesis: que los modelos con chat template a veces empiezan con "\n" no está medido]`.
2. `scoring/quality.py`: enrutar cada ítem: con `task` -> replay (una llamada por celda y tarea; revisión tomada de `item.source`; tareas inline inyectables para tests); con `reference` y sin `task` -> chrF++; si no, null con motivo. `ifeval_es` -> null con motivo `unsupported`.
3. `analysis/items.py`: `RESULTS_COLUMNS_V0` (versión `items/0` en la primera columna de cada fila), `build_item_rows(spec, ...)`, escritura CSV atómica (tmp + `os.replace`), lector tipado (null sigue null, 0 sigue 0, False sigue False), y `contrast_rows(...)` hacia `ItemRow`: ítem = `pair`, celda = (modelo, setting sin seed, idioma), seed aparte; las filas con null se excluyen y se cuentan.
4. `bench.py rows <spec.yaml>` escribe `results/<exp>/items.csv`. No se engancha en `finalize`, `report` ni `run`: las salidas existentes no cambian.
5. Formato: CSV (decidido en `05`), listas como JSON, vacío = null. Sin texto libre (ni hipótesis ni referencias: FLORES+ es gated).
6. Conteos aditivos además de cocientes (NFE por rol, tokens, palabras, broken/words, seguidas/instrucciones) para que los contrastes agrupen.

Descartado: JSONL (contradice `05`); escribir el texto de las salidas en el CSV (fuga de FLORES+ y tamaño); calcular broken words dentro de `rows` (ya hay un scorer y su propia carpeta; `rows` lee esas filas).

## Preguntas abiertas

- ¿`lstrip` antes del corte por salto de línea en FLORES? (decisión humana; hoy no).
- Tres definiciones de "palabra" conviven: `totals.words_out` (`\S+`), `n_words` de broken_words@2 (sin excluidas) y `\p{L}+` del borrador. Se usa `words_out` para costo por palabra y la de v2 para broken words.
- TPF de contenido: `report.json` usa tokens de contenido / forwards de revelado distintos (`kept_tokens_per_reveal_fwd`); el borrador y `02` §1.3 usan forwards hasta el último token de contenido. `tpf_content` sigue al borrador; los insumos de ambos (`n_content_fwds`, `nfe_to_last_content`) quedan como conteos. En la fila dLLM del test e2e dan 1,25 vs 5/9 `[medido: datos fabricados]`.
- ¿Se commitea `items.csv`? (OD-58 del borrador; `results/` se commitea y `items.csv` no está en `.gitignore`).
- Broken words en FLORES se calcula sobre la salida cortada en el stop, no en el salto de línea: el texto de chrF++ y el de broken words difieren.

## Resultado

Construido en `cv/feat-item-rows` (sin revisión humana; el CSV es un borrador de contrato):

- `scoring/flores.py`: `flores_text`, `score_flores(samples, references)`, `score_hypotheses(...)` -> `FloresScore(rows, corpus_chrf, signature, n_newline_cut, n_empty)`; por fila `chrf_stats` (24 enteros), `chrf` de oración, `newline_cut`, `newline_chars_dropped`, `empty`.
- `scoring/quality.py`: `score_cell(items, samples, benchmark, task_configs=...)` enruta replay / chrF++ / sin scorer; una llamada a lm-eval por config inline y una por revisión de dataset para tareas registradas (las 14 hojas de MMLU-ProX van en una sola pasada) `[hipótesis: el ahorro de tiempo no está medido]`.
- `analysis/items.py`: `RESULTS_COLUMNS_V0` (103 columnas, versión `items/0`), `build_item_rows`, `write_items_csv` / `read_items_csv` (tipado), `contrast_rows`.
- `scripts/bench.py rows <spec.yaml>` -> `results/<exp>/items.csv`. Ningún otro comando lo lee ni lo escribe.

Lo medido acá son tests de CPU con salidas **fabricadas** por un adaptador guionado (`tests/support/scripted.py`), no experimentos:

- Corte por salto de línea en FLORES `[medido: tests/integration/test_items_e2e.py, 8 oraciones de juguete, 2 celdas]`: 2 de 8 salidas cambian con el corte; una de ellas empieza con `"\n"` y queda vacía (chrF++ de oración 0). Con datos reales no se midió.
- Toda la cadena (bench con celda dLLM y celda AR -> replay de lm-eval sobre tareas toy -> chrF++ -> broken_words@2 con léxico falso -> filas -> CSV -> contrastes dLLM−AR, es−en y la interacción Q2.1) corre y da los valores esperados por construcción `[medido: mismo test, n = 4 ítems por spec]`.

Desajustes entre módulos encontrados:

1. `score_outputs` llama a `key()` para TODOS los docs de la tarea y exige ids únicos: arreglado en la costura (`quality._doc_key`, marcador `_unused:<task>:<doc_id>` para docs fuera del dataset, y error si dos ítems comparten `(task, doc_id)`).
2. `score_results` rechaza dos resultados con el mismo `sample_id`: se llama una vez por celda (un run).
3. La revisión del dataset solo está dentro de `DatasetItem.source` (`repo@sha:...`): se parsea (`quality.source_revision`). Más grande: no hay campo propio.
4. No hay campo de benchmark ni de condición de prompt en `DatasetItem` ni en la spec: se lee del nombre del archivo con una tabla estricta (`items.CONDITIONS`), que rechaza nombres desconocidos (p. ej. `es-handwritten-v1`). Más grande.
5. Un run contiene los dos idiomas y el `cell_id`/`run_id` incluyen la seed; `contrasts` remuestrea por id de ítem: el adaptador usa `pair` como ítem y (modelo, setting, idioma) como celda, con la seed aparte.
6. `contrasts._row` hace `float()` de cada stat: un null rompe; el adaptador descarta y cuenta.
7. El manifest real guarda `dtype.effective = "torch.float16"`; el fixture `tests/support/word_traces.make_manifest` usa `"float16"`. Se aceptan ambos.
8. `scripts/bench.py run` exige CUDA y no acepta loader: el test llama a `bench.execute.run`; `rows` sí se prueba por la CLI.
9. Para AR, `make_manifest` llama a `adapter.decoding_record()`: los fakes del bench (`RngAdapter`) no lo tienen; el adaptador guionado sí.
10. Tres definiciones de palabra y dos de TPF de contenido (`tpf_content` = n_content / nfe_to_last_content) (ver preguntas abiertas); broken words en FLORES se mide sobre el texto cortado en el stop, chrF++ sobre el cortado en el salto de línea.
11. IFEval_es: el replay la rechaza; las filas quedan con calidad null y `quality_status = unsupported`.
12. Un AR compartido (Qwen2.5-7B emparejado con Fast-dLLM v2 7B y con Dream) da dos grupos con el mismo modelo y slug `ar`: mismo `run_id`, así que la spec necesita un `tag`; las claves de celda por defecto de `contrast_rows` no incluyen `pairs_with` (pasar `cell_keys` con `pairs_with` o `setting` con tag). Listado, no arreglado.
13. `score_cell` llama a `score_flores` con los dos idiomas juntos, así que el `corpus_chrf` de esa llamada mezcla es y en; las filas no lo guardan. El chrF++ de corpus se calcula por (celda, idioma) sumando `chrf_stats` (`contrast_rows(..., "chrf")` + `chrf_metric`).

El 2 de 8 del corte por salto de línea es por construcción: las salidas guionadas se escribieron con saltos de línea. No dice nada de la frecuencia real.

Verificaciones: `uv run pytest` 1894 passed, 5 skipped, 84 deselected (30 tests nuevos); `ruff check` y `ruff format --check` limpios `[medido: esta sesión]`.
