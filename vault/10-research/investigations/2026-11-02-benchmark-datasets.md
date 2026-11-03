---
type: research
status: draft
created: 2026-11-02
updated: 2026-11-02
author: ciro
written_by: claude-code
tags: [research, datasets, benchmarks, issue-14]
stage: 2
related: ["[[2026-11-02-lm-eval-replay]]", "[[2026-11-02-comparison-metrics]]", "[[ADR-0007-claims-and-evidence]]", "[[open-questions]]"]
---

# Datasets de benchmarks para el bench (MGSM, IFEval, MMLU-ProX-Lite, FLORES+)

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Borrador escrito ANTES del código y completado al final con lo medido (sección "Resultado"). **Ningún humano la revisó.** `[medido]` acá = builds y conteos de tokenizer en CPU de esta sesión (2026-11-02, laptop de Ciro), no resultados de experimentos.

## Pregunta

¿Cómo convertir los cuatro benchmarks congelados en `specs/comparison_experiment/decisions/04-benchmarks.md` §4 en archivos que `scripts/bench.py` pueda correr, con el layout decidido por Ciro (2026-11-02: un archivo por benchmark × condición de prompt, con los dos idiomas adentro), sin cambiar el sha256 de `datasets/es-handwritten-v1.jsonl` ni los `cell_id` de h001?

## Notas del vault y código existente consultados

- [[2026-11-02-lm-eval-replay]] (nombres de tareas, pin de revisión por tarea hoja, claves `(task_name, doc_id)`, renders medidos, propuesta de conversores), `src/dllm_planners/scoring/lm_eval_replay.py` (`load_tasks`, `pinned_spec`).
- `specs/comparison_experiment/decisions/02-metrics.md` §1.1, `04-benchmarks.md` §1, §2, §4, §7, §8, `01-experiments-and-questions.md` (Q2.1, Q2.9, E3a).
- Código: `data/schema.py` (`DatasetItem`, rechaza campos desconocidos), `data/io.py` (sha256 sobre `dataclasses.asdict`), `bench/spec.py` (`select_items`: round-robin sobre el primer tag; el `cell_id` hashea el sha del dataset; patrón `OMIT_WHEN_DEFAULT` de `RunConfig`), `bench/plan.py` (`prompt_problems` con `--check-prompts`: hoy solo Dream tiene `check_context`; `_dataset_problems` rechaza `system` y `chat` mezclado), `runs/config.py` (`encode_prompt`, `prompt_encoder`, ruta `dllm-ids`), `api/bench.py` (solo lee `id`, `text`, `tags` de los ítems; exige que el dataset esté dentro de `datasets/`).
- Búsqueda en el repo: no hay conversores de benchmarks; el único dataset es `es-handwritten-v1.jsonl`.

## Fuentes externas

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| lm-eval 0.4.13 (wheel instalado) | https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.13 | `Task.build_all_requests`, `set_fewshot_seed` (un `random.Random(seed)` por tarea), `doc_to_text` con Jinja (`utils.apply_template`), YAMLs de MGSM, MMLU-ProX, IFEval, `spanish_bench/flores_es` |
| Card de FLORES+ en la revisión congelada | https://huggingface.co/datasets/openlanguagedata/flores_plus (README en `1147e2dc...`) | licencia CC BY-SA 4.0; campos del gate: "I agree not to re-host FLORES+ in places where it could be picked up by web crawlers" y "If I evaluate using FLORES+, I will ensure that its contents are not in the training data"; en "Uses": "please do not redistribute this file publicly, unless you protect it from automatic scrapping!" |
| Card de MGSM | https://huggingface.co/datasets/juletxara/mgsm | YAML `license: cc-by-sa-4.0`; el cuerpo cita la licencia MIT de GSM8K |
| Card de IFEval | https://huggingface.co/datasets/google/IFEval | `license: apache-2.0` |
| Card de IFEval_es | https://huggingface.co/datasets/BSC-LT/IFEval_es | `license: cc-by-4.0` (los autores explican que cambiaron Apache 2.0 por CC-BY-4.0 por ser datos) |
| Card de MMLU-ProX-Lite | https://huggingface.co/datasets/li-lab/MMLU-ProX-Lite | sin licencia en el YAML; el cuerpo dice "MMLU-ProX is released under the MIT License" |
| API del Hub (archivos y tamaños) | https://huggingface.co/api/datasets/openlanguagedata/flores_plus | `devtest/eng_Latn.jsonl` (439951 B) y `devtest/spa_Latn.jsonl` (467594 B), 1012 filas cada uno, campo `id` 0..1011 |

Ninguna de las cards de MGSM, IFEval, IFEval_es ni MMLU-ProX-Lite menciona crawlers, contaminación ni prohibición de redistribuir `[fuente: grep de los cuatro README en las revisiones congeladas]`.

## Qué existe (spike de esta sesión, CPU, sin pesos)

- **MGSM** `[medido]`: `load_tasks(["mgsm_native_cot_es", "mgsm_native_cot_en"], revision=b2f13d42...)` + `set_config(num_fewshot=n)`, `set_fewshot_seed(1234)`, `build_all_requests()` da 250 contextos por idioma. El 0-shot es el render de la nota anterior. El 8-shot del doc 0 empieza con "Si hay 3 autos" y el del doc 1 con "Olivia tiene $23" en es; en en, el doc 1 también empieza con "Olivia has $23": cada tarea tiene su propio RNG con la misma semilla, así que los dos idiomas reciben la misma permutación de ejemplares por doc `[medido: docs 0 y 1; hipótesis para el resto, se testea]`.
- **MMLU-ProX-Lite** `[medido]`: las 14 tareas hoja por idioma dan 588 docs en es y en, con 588 `question_id` distintos. El render 0-shot sin chat template es `description` + `doc_to_text`.
- **IFEval_es** no carga como tarea de lm-eval: falta `spacy` (`ModuleNotFoundError`) `[medido]`. IFEval (en) carga (541 docs). Los dos jsonl crudos tienen 541 filas, las claves `key` coinciden fila por fila (541/541) y van de 13 a 3757 `[medido]`. `doc_to_text` de las dos tareas es `prompt` `[fuente: ifeval.yaml, multilingual/ifeval_es.yaml]`.
  - Actualización 2026-11-02 (segunda pasada): con spaCy, los modelos `es_core_news_sm`, `xx_sent_ud_sm` y `ca_core_news_sm` e `iso639-lang` (no `python-iso639`) aprobados e instalados, `ifeval_es` carga y se puntúa `[medido]`; ver [[2026-11-02-lm-eval-replay]], sección "IFEval_es (segunda pasada)".
- **FLORES+**: el token tiene acceso; se bajaron solo los dos archivos devtest (≈0,9 MB). El `glottocode` de `spa_Latn` es `amer1254` (español de América) `[medido: fila 0]`. La tarea `spanish_bench_flores_en-es` tiene `doc_to_text: 'English sentence: {{sentence_eng_Latn}}\nSpanish sentence:'` y `until: ["\n"]` `[fuente: YAML del wheel]`.

## Enfoque elegido

### Esquema (aditivo)

- Campos nuevos opcionales en `DatasetItem`, todos con default `None`: `pair` (clave de emparejamiento es/en), `task` (tarea de lm-eval que lo puntúa) y `doc_id` (índice del doc en esa tarea en la revisión fijada; en FLORES+, el `id` de la oración).
- `canonical_bytes` los omite mientras están en su default, como `OMIT_WHEN_DEFAULT` de `RunConfig`. Así `es-handwritten-v1.jsonl` conserva su sha256 y los `cell_id` de h001 no cambian; un test fija el sha.
- `answer` va como string (MGSM `answer_number` es int).

### Ids, pares y tags

- Ids `<bench>-<lang>-<n>` con ancho fijo (`mgsm-es-0042`, `ifeval-en-0013` con la `key`, `mmluprox-es-0432` con `question_id`, `flores-es-0000` con el `id` de la oración). `pair` = el id sin el idioma.
- `tags[0]` es el idioma, así `limit` (round-robin sobre el primer tag) toma pares alineados con un límite par. Con un límite impar sobra un ítem en inglés (`en` ordena antes que `es`).
- FLORES+: `lang` es el idioma de SALIDA (en→es es `es`).

### Prompts (defaults que el humano puede cambiar; dónde se cambia cada uno, en `data/benchmarks.py`)

- MGSM 0-shot y 8-shot (`build_mgsm` → `render_lm_eval`; cambiarlo es cambiar la tarea o `num_fewshot`): el render de lm-eval sin chat template. El 8-shot es single-turn y sale de **una pasada sobre los 250 docs en orden**, como `simple_evaluate` sin `limit`; los subconjuntos copian el texto guardado y nunca se re-renderizan.
- MMLU-ProX-Lite (`build_mmlu` → `render_lm_eval`): el render 0-shot plano de lm-eval, con la `description` dentro del mensaje `user` (con chat template lm-eval la pondría en `system`). Es un desvío registrado.
- IFEval / IFEval_es (`ifeval_items`): los ítems es llevan `task: ifeval_es`, que `scoring.lm_eval_replay.UNSUPPORTED_TASKS` rechaza hasta que se aprueben spaCy, `es_core_news_sm`, `xx_sent_ud_sm` y `python-iso639`, así que hoy no se pueden puntuar. El texto es el campo `prompt` del jsonl crudo en la revisión fijada (no se puede cargar `ifeval_es` sin spaCy, e `ifeval` baja `punkt_tab` de nltk al importarse).
  - Actualización 2026-11-02 (segunda pasada): con spaCy, los modelos `es_core_news_sm`, `xx_sent_ud_sm` y `ca_core_news_sm` e `iso639-lang` (no `python-iso639`) aprobados e instalados, `ifeval_es` carga y se puntúa `[medido]`; ver [[2026-11-02-lm-eval-replay]], sección "IFEval_es (segunda pasada)".
- FLORES+ (`FLORES_TEMPLATE_TASKS` + `build_flores`; un prompt estilo instrucción reemplazaría el `render` que recibe `flores_items`): el `doc_to_text` de `spanish_bench_flores_{en-es,es-en}` renderizado con `lm_eval.utils.apply_template`; `reference` = la oración destino. Es una elección abierta (la alternativa es un prompt de instrucción). El corte en el primer `\n` es del paquete de scoring/stop y no se implementa acá.

### Splits

- Una permutación con semilla de las claves de par por benchmark: piloto = las primeras 50; MGSM Q2.9 = las 100 siguientes (las mismas en 0-shot y 8-shot); MMLU-ProX sub300 = las posiciones 50..349.
- `-main` = completo menos el piloto. Así los submuestreos son disjuntos del piloto y están dentro de `-main`, y valen tanto si los runs principales excluyen el piloto como si no (decisión pendiente de Ciro). Un subconjunto uniforme de 100 del complemento de un piloto uniforme es, marginalmente, un subconjunto uniforme de 100 sobre los 250 `[hipótesis: argumento de simetría, no probado]`.

### Archivos

- Licencias: MGSM CC-BY-SA-4.0 (el YAML de la card), IFEval Apache-2.0, IFEval_es CC-BY-4.0, MMLU-ProX-Lite MIT. Todas permiten redistribuir con atribución, así que esos JSONL se commitean bajo `datasets/`, con un `.meta.json` al lado (revisión, licencia, semillas, claves elegidas, sha256, desvíos).
- **FLORES+ no se commitea:** la card pide no re-alojarlo donde lo levanten crawlers. Va a `datasets/gated/` (gitignored, dentro de la raíz de datasets que exige la API); solo se commitea su `.meta.json`, con el sha256 de los bytes canónicos, para que el script verifique que reproduce lo mismo.

### Largo de prompts

- Una función reutilizable sobre `prompt_encoder` (la misma ruta que `run` y `--check-prompts`): mediana, p95 y máximo con chat template, y los ítems con prompt + cap > contexto, por modelo × benchmark × idioma.
- Hoy solo Dream tiene `check_context`. Agregar LLaDA (4096) y Llama (8192) a los profiles cambia el comportamiento de `run`, así que se propone y no se hace acá.

### Script

`scripts/build_benchmarks.py`, determinista y capaz de correr offline desde la caché de HF.

## Resultado (lo construido)

- Código: `src/dllm_planners/data/benchmarks.py` (builders, splits, metadata, verificación de revisión), `src/dllm_planners/data/prompt_lengths.py`, `scripts/build_benchmarks.py build|lengths`, campos `pair`/`task`/`doc_id` en `data/schema.py` y su omisión en `data/io.py`. Formato documentado en `datasets/README.md`.
- El sha256 de `es-handwritten-v1.jsonl` sigue siendo `8bb3a54b...` y los `cell_id` de h001 no cambian `[medido: tests/unit/test_datasets.py, test_cell_id_stability.py]`.
- Los renders de MGSM y MMLU-ProX salen de los requests de un `simple_evaluate` real con un LM de captura. Un test los compara con una ruta independiente (`build_all_requests` sobre tareas recién cargadas): iguales en los 250 × 2 ítems de MGSM 0-shot y 8-shot, y en math + law de MMLU-ProX en los dos idiomas `[medido: tests/integration/test_benchmark_datasets_files.py]`. IFEval en: `text` = `doc_to_text` de lm-eval y `doc_id` ↔ `key` coinciden en los 541 `[medido]`. IFEval_es: la tarea de lm-eval no carga sin spaCy, pero no tiene `process_docs`, así que sus docs son `load_dataset("BSC-LT/IFEval_es", revision, split="test")`; `doc_id` ↔ `key` y `text` = `prompt` coinciden en los 541 `[medido]`.
- Un spec de prueba (scratchpad) sobre `mgsm-cot-8shot-v1-sub100.jsonl` con Dream, LLaDA, Fast-dLLM v2 7B y Qwen2.5-7B-AR pasa `bench.py plan --check-prompts` sin problemas `[medido]`. Los ítems nunca se serializan en trazas ni manifests (solo `id`, `text`, `tags`, `chat`), así que los campos nuevos no llegan ahí `[fuente: grep de bench/, trace/, api/]`.
- **Orden de ejemplares 8-shot es/en:** en los 250 docs, la secuencia de respuestas de los 8 ejemplares es la misma en es y en `[medido: mismo test]`. El 8-shot queda emparejado también en los ejemplares.
- Cada build verifica que los archivos cargados por `datasets` estén bajo la carpeta del SHA congelado. `datasets` puede caer en "la última versión cacheada" sin red (aviso del revisor del paquete anterior).
- **Determinismo** `[medido]`: `build --offline --check` (con `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`) reproduce el sha256 de los 18 archivos, FLORES+ incluido.
- **Archivos** (bytes canónicos, así que el sha del archivo es el sha del dataset):
  - commiteados: `mgsm-cot-{0,8}shot-v1{,-pilot,-main,-sub100}`, `ifeval-v1{,-pilot,-main}`, `mmluprox-lite-cot-0shot-v1{,-pilot,-main,-sub300}` y los cinco `.meta.json`; unos 9,2 MB de JSONL, de los cuales el 8-shot ocupa 3,8 MB;
  - FLORES+ (`flores-plus-devtest-v1{,-pilot,-main}`, 2024 ítems) queda en `datasets/gated/` (gitignored), con solo su `.meta.json` commiteado.
- **Splits:** semilla 20261102, piloto de 50 pares, `-sub100` (MGSM, los mismos pares en 0 y 8 shots) y `-sub300` (MMLU-ProX), tomados a continuación del piloto en la misma permutación.
- `question_id` de MMLU-ProX está ordenado por materia (70..657, business primero) `[medido]`, así que `limit` sobre cualquier archivo de MMLU-ProX toma primero los ids más bajos y sesga la materia (`limit: 20` sobre `-sub300` da solo business) `[medido por la revisión]`. `-pilot` y `-sub300` son muestras aleatorias simples de pares, **no** estratificadas por materia: el piloto tiene 0 pares de philosophy, 1 de history y 2 de computer science `[medido por la revisión]`.

### Largo de prompts con chat template `[medido: conteos de tokenizer, no resultados de experimento]`

Mediana / p95 / máximo de tokens del prompt; ningún ítem supera prompt + cap > contexto en ninguna combinación.

| Modelo (contexto) | MGSM 0-shot en / es | MGSM 8-shot en / es | IFEval en / es | MMLU-ProX en / es | FLORES salida en / es |
|---|---|---|---|---|---|
| Fast-dLLM v2 7B (32768), = Dream (2048) | 84/131/161 · 102/163/221 | 834/881/911 · 974/1035/1093 | 60/101/380 · 72/123/571 | 231/481/1097 · 283/628/1098 | 64/91/142 · 51/69/104 |
| LLaDA-8B-Instruct (4096) | 78/126/155 · 114/190/253 | 835/883/912 · 1187/1263/1326 | 55/96/365 · 80/150/686 (no se corre) | 230/482/1096 · 332/747/1350 | 67/98/153 · 46/64/100 |
| Llama-3-8B-Instruct (8192) | 73/120/150 · 89/154/213 | 783/830/860 · 928/993/1052 | 51/92/370 · 63/116/564 | 211/462/1062 · 262/607/1067 | 55/81/129 · 42/59/89 |

- Fast-dLLM v2 7B y Dream renderizan el mismo template (system "You are a helpful assistant.") y dan conteos idénticos `[medido]`. Qwen2.5-7B-Instruct lee los ids del dLLM con el que se empareja (`dllm-ids`), así que sus conteos son estos.
- **Dream 8-shot español:** máximo 1093 + 512 = 1605 ≤ 2048, **0 desbordes** `[medido]`. La estimación de 04 §7 (≈1250 + 512) era más alta que lo medido.
- FLORES `en` es la salida inglesa, así que el prompt está en español.
- `bench.py plan --check-prompts` solo revisa Dream (`check_context`). Agregar límites para LLaDA y Llama en `runs/profiles.py` cambiaría el comportamiento de `run`, así que queda propuesto, no hecho. Con estos datos no desbordaría nada `[medido]`.

## Preguntas abiertas

- ¿Single-turn o multiturn para el 8-shot de MGSM? (se implementa single-turn).
- ¿`description` de MMLU-ProX en `user` (desvío) o soporte de `system` en el harness?
- ¿Prompt de FLORES+ estilo lm-eval o estilo instrucción?
- ¿Los runs principales excluyen el piloto?
- FLORES+ `spa_Latn` es español de América (`amer1254`): ¿afecta la comparación con IFEval_es/MGSM-es, que no declaran variedad?
- ¿Se commitean 9,2 MB de JSONL derivados (los splits duplican texto) o se prefiere que el bench filtre por pares dentro de un archivo (cambio de `bench/spec.py`)?
- ¿Se agrega `check_context` para LLaDA (4096) y Llama (8192) en `runs/profiles.py`?
