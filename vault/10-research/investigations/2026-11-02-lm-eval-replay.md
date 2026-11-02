---
type: research
status: draft
created: 2026-11-02
updated: 2026-11-02
author: ciro
written_by: claude-code
tags: [research, metrics, lm-eval, scoring, issue-14]
stage: 2
related: ["[[2026-11-02-comparison-metrics]]", "[[ADR-0007-claims-and-evidence]]", "[[open-questions]]"]
---

# Puntuar nuestras generaciones con lm-eval 0.4.13 vía un modelo "replay"

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). El borrador se escribió ANTES del código y se completó con lo medido. **Ningún humano la revisó.** `[medido]` acá = corridas chicas de CPU de esta sesión con salidas **fabricadas** (no son experimentos del proyecto); los scripts quedaron en el scratchpad de la sesión y las salidas en `runs/lmeval-spike/` (gitignored, solo en la máquina de Ciro), por eso los renders clave se citan abajo.

## Pregunta

¿Se puede puntuar la calidad (MGSM, IFEval/IFEval_es, MMLU-ProX-Lite) con las definiciones de tareas de lm-evaluation-harness v0.4.13 aplicadas a NUESTRAS salidas guardadas, mediante un LM registrado con `register_model` cuyo `generate_until` devuelve la salida guardada en vez de generar? ¿Cómo se mapea cada `Instance` a nuestro ítem si cada modelo aplica su propio chat template?

**Respuesta corta: sí para MGSM (es, en), IFEval (en) y MMLU-ProX-Lite (es, en)** `[medido]`. **IFEval_es quedó fuera de alcance**: nunca se cargó, porque necesita spaCy, `es_core_news_sm`, `xx_sent_ud_sm` y `python-iso639`, y los dos últimos no están aprobados. El módulo rechaza `ifeval_es` con un error explícito hasta que un humano decida. Cuatro cuidados:

1. la clave es `(task_name, doc_id)`, pero lm-eval renumera `doc_id` en los requests cuando se usa `samples=`;
2. lm-eval no aplica `until` en el evaluador; lo aplica el backend del modelo, así que el replay decide;
3. la revisión del dataset se fija con un grupo inline por tarea hoja;
4. `datasets` puede ignorar la revisión pedida en silencio, así que hay que verificarla después de cargar.

## Notas del vault y código existente consultados

- [[2026-11-02-comparison-metrics]] §2 (propuesta del replay, antes `[hipótesis: no probado]`), `specs/comparison_experiment/decisions/02-metrics.md` §1.1 y §4, `04-benchmarks.md` §2, §4, §7, §8.
- Código: `src/dllm_planners/data/schema.py` (`DatasetItem`: `id`, `lang`, `text`, `system`, `reference`, `answer`, `tags`), `runs/config.py::encode_prompt` (un solo mensaje `user` + `apply_chat_template`), `bench/plan.py::_dataset_problems` (rechaza ítems con `system`), `trace/sample.py` (`result.json`: `output_text` se decodifica sin `skip_special_tokens`). El loop corta la salida justo después del primer stop token (`decoding/loop.py` ~L285, `stop.py::truncate`, inclusivo), así que `output_text` termina con exactamente un string de stop token (p. ej. `<|eot_id|>`), sin cola de EOS/padding `[fuente: código]`. `metrics/words.py::cut_at_stop(result, stop_ids)` ya implementa la regla del proyecto (texto antes del primer stop token, el stop excluido); la usan `broken_words.py` y `api/bench.py`. Corrección de una versión anterior de esta nota, que hablaba de una cola de EOS/padding.
- Búsqueda en el repo: no había uso previo de `lm_eval`, `sacrebleu` ni `register_model` fuera de `specs/` y `literature/`.

## Fuentes externas

Todo el código de lm-eval se leyó en el wheel instalado `lm-eval==0.4.13` (mismo código que el tag; el tag `v0.4.13` apunta al objeto `eb4678c3...` según la API de GitHub).

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| lm-eval 0.4.13 en PyPI | https://pypi.org/project/lm-eval/0.4.13/ | el core no depende de torch ni transformers; extra `ifeval` = langdetect, immutabledict, nltk ≥ 3.9.1 |
| `lm_eval/api/model.py` | https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/api/model.py | `LM.generate_until(requests) -> list[str]`, `apply_chat_template`, `tokenizer_name` |
| `lm_eval/api/instance.py` | https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/api/instance.py | `Instance`: `doc`, `arguments=(context, gen_kwargs)`, `task_name`, `doc_id` |
| `lm_eval/evaluator.py` | https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/evaluator.py | `simple_evaluate(..., samples=, log_samples=, apply_chat_template=, fewshot_as_multiturn=True, bootstrap_iters=)` |
| `lm_eval/api/task.py` | https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/api/task.py | `doc_iterator` (L576-606): con `samples` hace `enumerate(x for i, x in enumerate(eval_docs) if i in samples)`; `download` pasa `dataset_kwargs` a `datasets.load_dataset` |
| `lm_eval/tasks/_factory.py`, `manager.py` | https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.13/lm_eval/tasks | un dict con `task` es una tarea inline nueva; un grupo inline con ítems `{"task": <registrada>, ...}` carga el YAML y hace merge superficial de los overrides (`_build_group_members`, `_load_full_config`) |
| `lm_eval/models/huggingface.py`, `models/utils.py` | https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/models/utils.py | `handle_stop_sequences`: el backend HF agrega el EOS del tokenizer a `until` y corta ahí; el evaluador no corta |
| `_cli/run.py`, `config/evaluate_config.py` | https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/config/evaluate_config.py | en la CLI, `--apply_chat_template` activa `fewshot_as_multiturn=True` por defecto (L352-358) |
| Tareas MGSM native CoT | https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.13/lm_eval/tasks/mgsm/native_cot | YAMLs, filtros |
| IFEval y IFEval_es | https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.13/lm_eval/tasks/ifeval | `ifeval.yaml`, `multilingual/ifeval_es.yaml` |
| MMLU-ProX | https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.13/lm_eval/tasks/mmlu_prox | `es/_es_lite_template_yaml`, `es/utils.py`, `lang_libs.py` |
| `api/metrics.py` (chrF, chrF++) | https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/api/metrics.py | agregaciones `chrf` (word_order 0) y `chrf++` (word_order 2), ambas de corpus |
| HF Hub API (archivos y SHA) | https://huggingface.co/api/datasets/juletxara/mgsm (ídem para los otros) | formato de archivos de cada dataset |
| langdetect README | https://github.com/Mimino666/langdetect | "non-deterministic ... call `DetectorFactory.seed = 0`" |

## Qué existe

### Dependencias

- Agregadas en un **grupo nuevo `scoring`** (`lm-eval[ifeval]==0.4.13`, `sacrebleu==2.6.0`) incluido en `default-groups`, igual que el grupo `api` (precedente: la API es parte del repo y está en un grupo default). Motivo: puntuar es una herramienta del repo que corre en CPU sobre `runs/`, no parte del contrato de decodificación; el grupo se puede sacar de `default-groups` en una VM de solo-GPU sin tocar `[project]`. El extra `ifeval` (trae `langdetect`, `immutabledict` y `nltk`) se incluyó porque IFEval (en) los importa al cargar la tarea.
- `uv.lock` `[medido: diff de versiones del lock antes/después]`: `torch 2.9.1 / 2.9.1+cu128`, `transformers 4.57.6`, `tokenizers 0.22.2`, `huggingface-hub 0.36.2` y `numpy` **no cambian**. Nuevos notables: `datasets 5.0.1`, `evaluate 0.4.6`, `pyarrow 26.0.0`, `pandas 3.1.0`, `scikit-learn 1.9.1`, `scipy 1.17.1/1.18.1`, `nltk 3.10.4`, `langdetect 1.0.9`, `rouge-score 0.1.2`, `aiohttp`, `lxml`. **No entran `accelerate` ni `peft`** (son del extra `hf`, que no instalamos). Único paquete existente que se mueve: `fsspec 2026.9.0 → 2026.6.0` (lo baja `datasets`).

### Tareas de lm-eval 0.4.13 (nombres y configs exactos)

| Benchmark | Tarea | Dataset (split) | `doc_to_text` | `until` / gen kwargs | Filtros | Métrica |
|---|---|---|---|---|---|---|
| MGSM native CoT es | `mgsm_native_cot_es` | `juletxara/mgsm`, `es` (test 250; few-shot de `train`, 8) | `"Pregunta: "+question+"\nRespuesta paso a paso:"` (test: `answer` es None) | `["Pregunta:", "</s>", "<\|im_end\|>"]`, `do_sample: false`; sin `max_gen_toks` (HF usa 256 por defecto) | `strict-match`: `La respuesta es (\-?[0-9\.\,]+)` + take_first; `flexible-extract`: `(-?[$0-9.,]{2,})\|(-?[0-9]+)`, `group_select: -1` | `exact_match`, `ignore_case`, `ignore_punctuation` |
| MGSM native CoT en | `mgsm_native_cot_en` | `juletxara/mgsm`, `en` | `"Question: "+question+"\nStep-by-Step Answer:"` | `["Question:", "</s>", "<\|im_end\|>"]` | `The answer is (\-?[0-9\.\,]+)`; flexible igual | ídem |
| IFEval en | `ifeval` | `google/IFEval` (`train`, 541) | `prompt` | `until: []`, `max_gen_toks: 1280`, temp 0 | ninguno (`none`) | `prompt_level_strict_acc`, `inst_level_strict_acc`, `prompt_level_loose_acc`, `inst_level_loose_acc` (`process_results` de `ifeval/utils.py`) |
| IFEval es | `ifeval_es` (en `ifeval/multilingual/`, **no** en `spanish_bench`) | `BSC-LT/IFEval_es` (`test`, 541) | `prompt` | `until: []`, `max_gen_toks: 1280` | ninguno | las mismas cuatro |
| MMLU-ProX-Lite es / en | grupo `mmlu_prox_lite_es` / `_en` = 14 subtareas `mmlu_prox_lite_{es,en}_{subject}` | `li-lab/MMLU-ProX-Lite`, `es`/`en` (test, filtrado por `category` en cada subtarea; few-shot de `validation`, `first_n`, 5) | `utils.doc_to_text`: `"Pregunta:\n{q}\nOpciones:\nA. ...\nRespuesta: Pensemos paso a paso."`; `description` por materia | `["</s>", "Q:", "Pregunta:", "<\|im_end\|>"]` (en: `"Question:"`), `max_gen_toks: 2048`, `num_fewshot: 5` | `custom-extract`: es `La respuesta es \(?([ABCDEFGHIJ])\)?`, en `answer is \(?([ABCDEFGHIJ])\)?` + take_first | `exact_match`, `ignore_case`, `ignore_punctuation` |
| FLORES | no hay tarea FLORES+ con chrF++. `spanish_bench_flores_en-es` / `_es-en` usan `facebook/flores` (`all`, devtest), prompt `"English sentence: {{sentence_eng_Latn}}\nSpanish sentence:"`, `until: ["\n"]`, métricas bleu, ter, **chrf** (word_order 0) | — | — | — | — | lm-eval 0.4.13 trae una agregación `chrf++` (corpus, word_order 2) que ninguna tarea usa |

Fuente de toda la tabla: los YAML y utils citados arriba `[fuente: lm-eval 0.4.13, YAMLs del wheel]`. Cómo carga cada dataset con `datasets 5.0.1` (que no ejecuta loading scripts): `juletxara/mgsm` y `li-lab/MMLU-ProX-Lite` son parquet por idioma, `google/IFEval` y `BSC-LT/IFEval_es` son jsonl `[fuente: API del Hub, 2026-11-02]`; MGSM, IFEval y MMLU-ProX-Lite cargan `[medido]`. `facebook/flores` hoy también es parquet (`data/all/devtest-...parquet`) y es **gated** `[fuente: API del Hub]`; no se probó.

### Fijar la revisión que congelamos

- `TaskConfig.dataset_kwargs` se pasa a `load_dataset`, así que `revision` se puede fijar. Un dict `{"task": "mgsm_native_cot_es", "dataset_kwargs": ...}` suelto es una tarea inline nueva (pierde el YAML). Lo que funciona es un grupo inline: `{"group": "pinned", "task": [{"task": "mgsm_native_cot_es", "dataset_kwargs": {"revision": SHA}}]}` `[medido]`: con el SHA congelado carga 250 docs con sus dos filtros; con un SHA inventado falla con `DatasetNotFoundError` (control negativo).
- **Trampa:** hacer lo mismo con el grupo `mmlu_prox_lite_es` renombra las 14 subtareas a `mmlu_prox_lite_es` y quedan 40 docs en vez de 588 `[medido]`. Hay que listar las 14 tareas hoja; así carga 588 docs en es y en `[medido]`.
- Hoy el HEAD de los cuatro datasets coincide con el SHA congelado `[fuente: API del Hub, 2026-11-02]`, así que sin el pin el resultado sería el mismo hoy, pero no mañana.
- **La revisión puede ignorarse en silencio** `[fuente: datasets 5.0.1 load.py ~L1199-1203; medido]`. Ante cualquier error del Hub que no sea "revision not found" (modo offline, timeouts, 5xx), `datasets` carga "the latest cached version" por fecha de archivo, sin mirar `revision`. En modo offline, un SHA inventado cargó los 250 docs de MGSM desde el caché `b2f13d42...`, mientras `task.config.dataset_kwargs` seguía mostrando el SHA inventado (prueba del revisor, reproducida en esta sesión).
- **Arreglo:** después de cargar, `load_tasks` exige que el directorio de cada archivo Arrow del caché (`.../<config>/<versión>/<sha>/*.arrow`) sea el SHA pedido, en todos los splits. Si no lo es, lanza `RevisionMismatchError`. Se verificó que el directorio es el SHA para los cuatro datasets `[medido: load_dataset con el SHA congelado de juletxara/mgsm, google/IFEval, BSC-LT/IFEval_es (vía datasets directo; lm-eval no lo carga) y li-lab/MMLU-ProX-Lite]`. Con el SHA inventado en offline, el chequeo rechaza `[medido: test y probe del revisor]`. Cada `ItemScore` registra la `revision`.
- **Grupos y tags con revisión:** se rechazan con un mensaje que lista sus hojas (`leaf_tasks`), y además se exige que las tareas cargadas sean exactamente las pedidas.

### Prompts que arma lm-eval (un ítem, doc 0) `[medido]`

Para ver qué llega al LM, el replay de prueba implementó `apply_chat_template` devolviendo la lista de mensajes serializada.

**MGSM es, 0-shot sin chat template** (string; el mismo texto es el único mensaje `user` con `apply_chat_template=True`):

```
Pregunta: Los patos de Janet ponen 16 huevos por día. Ella come tres en el desayuno todas las mañanas y usa cuatro para hornear magdalenas para sus amigos todos los días. Vende lo que sobra en el mercado de productores diariamente a $2 el huevo fresco de pato. ¿Cuánto gana en dólares todos los días en el mercado de productores?
Respuesta paso a paso:
```

**MGSM en, 0-shot:** `Question: Janet’s ducks lay 16 eggs per day. [...] How much in dollars does she make every day at the farmers' market?\nStep-by-Step Answer:`

**MGSM es, 8-shot:**
- Sin chat template, y con chat template y `fewshot_as_multiturn=False`: un solo string / un solo mensaje `user`, **byte a byte iguales** `[medido]`. Ocho bloques `Pregunta: ...\nRespuesta paso a paso: <CoT humano> La respuesta es N.` separados por `\n\n`, y al final la pregunta de test con `\nRespuesta paso a paso:` (sin espacio final).
- Con `fewshot_as_multiturn=True` (el default de la CLI con `--apply_chat_template`): 17 mensajes, `user`/`assistant` alternados (el `assistant` es el CoT del ejemplar, sin el prefijo "Respuesta paso a paso:") y el último `user` es la pregunta de test.
- **El orden de los 8 ejemplares cambia por doc** `[medido]`: doc 0 empieza con "Si hay 3 autos", doc 1 con "Olivia tiene $23", doc 2 con "Leah tenía 32". El sampler usa un `random.Random(1234)` compartido que se consume doc tras doc (`api/samplers.py`, `task.py` `set_fewshot_seed`) `[fuente]`, así que el orden del doc k depende de qué docs se renderizaron antes `[hipótesis: inferido del código; medido solo para el prefijo de 3 docs]`.

**IFEval en, 0-shot con chat:** un mensaje `user` = `prompt` tal cual; gen kwargs `{'until': [], 'max_gen_toks': 1280, ...}`.

**MMLU-ProX-Lite es (math), 0-shot:**
- Sin chat template: `description` + `doc_to_text` en un solo string:

```
Las siguientes son preguntas de opción múltiple (con respuestas) sobre matemáticas. Piense paso a paso y luego termine su respuesta con "La respuesta es (X)" donde X es la letra de la opción correcta.
Pregunta:
Afirmación 1 | Todo grupo abeliano libre no nulo tiene un número infinito de bases. [...]
Opciones:
A. La Afirmación 1 es verdadera, la Afirmación 2 no es aplicable
[...]
J. La Afirmación 1 es falsa, la Afirmación 2 es a veces verdadera
Respuesta: Pensemos paso a paso.
```

- Con chat template: la `description` va en un mensaje **`system`** y el resto en `user` `[medido]`. En en, la instrucción pide `"the answer is (X)"` y el prompt termina en `Answer: Let's think step by step.`
- En el 5-shot es aparece `$actorial{n}$` en un ejemplar (un `\f` del dataset interpretado como form feed) `[medido]`; no nos afecta en 0-shot.

### El replay

- `Instance` trae `task_name`, `doc_id` y `doc`; el replay devuelve la salida guardada por `(task_name, doc_id)` sin mirar el prompt `[medido]`.
- **El puntaje no depende del prompt.** En MGSM `[medido: mismas filas por ítem con 0-shot plano y con 8-shot multiturn, 3 ítems × es/en]`. En IFEval y MMLU-ProX, porque sus filtros y `process_results` leen solo el doc y la respuesta, no el contexto `[fuente: ifeval/utils.py, filtros regex]`. Por eso el replay puntúa con `num_fewshot=0` y sin chat template, aunque la generación haya usado otro formato.
- **`samples=` renumera `doc_id` en los requests pero no en el log** `[medido: tarea toy, samples=[1, 3]]`: el request del k-ésimo doc elegido llega con `doc_id = k` (0, 1), mientras que `log_samples` registra el `doc_id` original (1, 3). Coincide con `task.py` L593 `[fuente]`. Con `samples` desordenado o con repetidos, el log **mal-etiqueta** los docs: con `[3, 1]` loguea `doc_id` 3 para Q1 `[medido: probe del revisor]`. Precondición: listas de `samples` ordenadas y sin repetidos, que el módulo arma así siempre. Además, el módulo sirve por posición, `ReplayLM` verifica que el doc de cada request sea el esperado para esa posición, y las filas se arman por `doc_id` original con una segunda verificación sobre el doc logueado.
- **Subconjuntos que no son prefijo, con el módulo final** `[medido]`: MMLU-ProX es en una sola llamada con tres subtareas (math doc 3, law doc 5, biology doc 0); IFEval docs 7 y 300; MGSM es docs 1, 2 y 4 (test cacheado). Todos devuelven el `doc_id` original y el doc correcto.
- **Filas por ítem** `[medido]`: `log_samples=True` devuelve una fila por (doc, filtro) con `doc_id`, `target`, `resps`, `filtered_resps`, la métrica por muestra y hashes. MGSM da `exact_match` 0/1 por filtro; MMLU-ProX `exact_match` por `custom-extract`; IFEval `prompt_level_*` como bool e `inst_level_*` como **lista de bools por instrucción** (sirve para recalcular la razón agregada en cada remuestreo del bootstrap).
- **Prueba de 3 salidas fabricadas, MGSM es y en** `[medido]`: (1) "... La respuesta es 18." → strict 1, flexible 1; (2) número solo al final ("en total 3") → strict `[invalid]` = 0, flexible 1; (3) "La respuesta es 5000.\n\nPregunta: otra cosa. La respuesta es 70000." (oro 70000) → strict 0 (toma la primera, 5000) y **flexible 1** (toma el último número, 70000, de la pregunta inventada). Agregados: strict 0,333, flexible 1,0. Lo mismo en en.
- MMLU-ProX `[medido]`: "la respuesta es (A)" en minúscula da `[invalid]` en es (el regex exige "La"); en en, "Answer is A" también da `[invalid]` (el regex exige "answer" en minúscula). La asimetría de 02-metrics §1.1 se confirma, y la de en tampoco tolera mayúscula inicial.

### `until` contra nuestro corte en EOS

- lm-eval **no** corta en el evaluador: el backend HF corta en `until` + el EOS del tokenizer (`handle_stop_sequences`, y después `postprocess_generated_text`) `[fuente]`. Con el replay, lo que entra es lo que se puntúa `[medido: ítem 3 de arriba]`.
- Con `apply_until=True`, el módulo usa el propio `postprocess_generated_text` de lm-eval y normaliza un `until` de un solo string a lista, como lm-eval. Ojo: para un dLLM, el texto anterior al stop se generó con el canvas completo presente, así que cortar en `until` no reproduce lo que habría generado lm-eval `[hipótesis]`.
- Nuestra regla: cortar en el primer token de fin de texto, igual para dLLM y AR (02-metrics §1.1). Donde difieren:
  - **MGSM:** `"Pregunta:"` / `"Question:"`. Si el modelo sigue inventando otra pregunta después de responder, lm-eval corta ahí y nosotros no. Con `flexible-extract` (último número) esa cola puede cambiar el resultado en cualquier dirección `[medido en el ítem fabricado; frecuencia real desconocida]`. Si el modelo repite "Pregunta: ..." al principio, `until` deja la respuesta vacía `[hipótesis]`.
  - **MMLU-ProX:** `"Q:"` y `"Pregunta:"` / `"Question:"`. Con `take_first`, la cola solo importa si no hubo "La respuesta es (X)" antes `[hipótesis]`.
  - **IFEval:** `until: []`, así que solo cortan el EOS y `max_gen_toks`: coinciden.
  - **`</s>` y `<|im_end|>`** están en `until`. Si son el EOS del modelo, ya los cubre nuestro corte; si no, el backend HF de lm-eval los agregaría igual.
  - **FLORES** (protocolo nuestro, 04-benchmarks §8): corte en el primer `\n`, como `until: ["\n"]` de `flores_es`.
- El módulo deja `apply_until=False` por defecto (nuestra regla) y reporta en cada fila `stop_cut`, el primer string de `until` que aparece, para medir cuántas filas cambiarían.

### Lo que no se llegó a probar

- **IFEval_es:** `es_instructions.py` hace al importar `spacy.load("xx_sent_ud_sm")`, y `es_instructions_util.py` hace `spacy.load("es_core_news_sm")` + `from iso639 import Lang` `[fuente: wheel]`. Hacen falta spaCy, **dos** modelos (`xx_sent_ud_sm` no está en la lista aprobada) y `python-iso639`. Los modelos de spaCy se instalan como wheels desde GitHub, no desde PyPI. No se instaló nada.
- **IFEval (en)** descarga `punkt_tab` de nltk al importar `ifeval/instructions_util.py` (L36-52) `[medido: lo bajó a %APPDATA%/nltk_data en la primera carga]`. En una VM sin red falla; hay que pre-descargarlo.

## Enfoque elegido

- **Replay sí para MGSM, IFEval (en) y MMLU-ProX-Lite** `[medido]`; IFEval_es fuera de alcance. Módulo `src/dllm_planners/scoring/lm_eval_replay.py`:
  - `ReplayLM`, registrado como `dllm-planners-replay`;
  - `cut_at_until`, un corte por strings de `until` (`cut_at_stops` queda como alias deprecado); `scoring_text(result, manifest)`, que aplica la regla del proyecto vía `metrics.words.cut_at_stop`;
  - `pinned_spec` / `load_tasks` (pin por tarea hoja, verificación de la revisión, rechazo de grupos y tags y de `ifeval_es`), `leaf_tasks`, `loaded_revision`;
  - `score_results(tasks, [(result, manifest), ...], key=..., revision=...)`: punto de entrada desde trazas, que corta antes del primer stop token;
  - `score_outputs(tasks, outputs, key=..., revision=..., apply_until=False)` (con nombres registrados, `revision` es obligatoria), que devuelve `ItemScore` por ítem (`item_id`, `task`, `doc_id` original, `response`, `stop_cut`, `scores["metric,filter"]`, `extracted[filter]`, `doc`, `revision`). `doc` es el doc de lm-eval: trae `instruction_id_list` de IFEval, alineada con las listas `inst_level_*`, y `category` de MMLU-ProX.
- **Clave:** el caller pasa `key(task_name, doc_id, doc) -> item_id`. El módulo recorre los docs de test de la revisión fijada y elige los que tienen salida. Es error que una salida no corresponda a ningún doc, y también que dos docs den el mismo id. Claves estables recomendadas:
  - MGSM: índice de fila de test en la revisión fijada (= `doc_id`);
  - IFEval: `doc["key"]`;
  - MMLU-ProX: `doc["question_id"]`, único (588) y paralelo es/en con la misma respuesta `[medido]`.
- Siembra `langdetect.DetectorFactory.seed = 0` antes de evaluar (lm-eval no lo hace).
- `bootstrap_iters=0`, porque el bootstrap pareado es nuestro.
- **Costo:** de los ~9,4 s de una evaluación de 4 ítems, 8,7 s eran `add_env_info` (el `collect_env` de torch: subprocesos en Windows) `[medido: cProfile]`. El módulo lo reemplaza por un no-op durante la llamada, porque ese reporte no se usa. Armar el índice de tareas (`TaskManager`) cuesta unos 10 s, una vez por proceso.
- **Efectos globales:** `simple_evaluate` re-siembra Python, numpy y torch, y el módulo siembra langdetect. No se debe llamar dentro de un proceso que decodifica `[fuente: evaluator.py]`.
- **Fallback descartado por ahora:** no hace falta re-implementar regex ni checkers.

### Qué deben guardar los conversores de datasets (paquete siguiente) `[hipótesis: propuesta]`

- **MGSM:**
  - `id`: p. ej. `mgsm-es-000`, cuyo número es el índice de test en `b2f13d42...`;
  - `text` 0-shot: el render 0-shot de lm-eval (arriba);
  - `answer`: `answer_number`, solo como control (el oro lo pone lm-eval).
  - 8-shot: `text` es el render single-turn de lm-eval generado en **una pasada sobre los 250 docs en orden**, con el seed de few-shot por defecto (1234), y se guarda por ítem. El submuestreo de 100 ítems para LLaDA/Dream (04 §7) toma esos textos; no se re-renderiza. Esto se desvía del default multiturn de la CLI y se registra como tal: el multiturn exigiría una lista de mensajes en `DatasetItem` y en `encode_prompt`.
- **IFEval / IFEval_es:** `id` a partir de `key`; `text = prompt`. Para puntuar no hace falta guardar `instruction_id_list` ni `kwargs`: el replay los lee del doc de lm-eval en la revisión fijada y los devuelve en `ItemScore.doc`. Eso alcanza para el contraste es–en con y sin `language:*` y `length_constraints:*` (02-metrics §1.1). Guardar los ids de instrucción en `tags` es opcional, para filtrar sin cargar lm-eval. Conviene guardar `key` en el id para auditar.
- **MMLU-ProX-Lite:**
  - `id` a partir de `question_id`; `text` es el render 0-shot **sin** chat template de lm-eval (`description` + pregunta + opciones + "Respuesta: Pensemos paso a paso.");
  - con chat, lm-eval pone la `description` como `system`, y el bench hoy rechaza `system` (`bench/plan.py`), así que va dentro del mensaje `user`, como desvío registrado;
  - `answer`: la letra, como control; materia en `tags` si se quiere estratificar.
- **FLORES+:** sin lm-eval. `text` = prompt de traducción (se puede tomar el de `flores_es`), `reference` = oración destino; dirección y `id` de oración en `id`/`tags`. Se puntúa con sacrebleu `CHRF(word_order=2)` sobre estadísticas por oración.
- **Salidas:** desde trazas se usa `score_results`, que corta el `output_text` de cada `result.json` antes del primer stop token del run (`manifest.model.stop_ids`, vía `cut_at_stop`), así que el string del stop token no llega a los filtros. `score_outputs` recibe texto que ya cumple esa regla.

## Preguntas abiertas

- **¿`apply_until` sí o no para la métrica primaria?** Nuestra regla (solo EOS) contra la de lm-eval (EOS + `until`) difieren en MGSM y MMLU-ProX. Propuesta: primaria con solo EOS y reportar la tasa de `stop_cut` y el puntaje con `until` como sensibilidad en el piloto. Decide Ciro.
- **8-shot multiturn contra single-turn:** el default de lm-eval con chat es multiturn. Single-turn no requiere cambiar el esquema. Decide Ciro.
- **MMLU-ProX `description` en `user` en vez de `system`:** ¿se acepta como desvío, o se agrega soporte de `system` al harness?
- **IFEval_es (fuera de alcance hasta decidir):** ¿se aprueban `xx_sent_ud_sm` y `python-iso639`, además de spaCy y `es_core_news_sm`?
- **FLORES+:** `openlanguagedata/flores_plus` es gated (falta pedir acceso). `facebook/flores` (el que usa lm-eval) también es gated hoy; no se probó.
- **nltk `punkt_tab`** en las VMs: hay que pre-descargarlo o fijar `NLTK_DATA`.
- Que el orden de ejemplares 8-shot de una pasada completa coincida con el de corridas parciales solo se verificó para el prefijo de 3 docs.
