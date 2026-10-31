---
type: research
status: draft
created: 2026-10-27
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [research, ar-baseline, harness, wall-clock, tokenizer, batching, speculative-decoding]
stage: 2
related: ["[[2026-10-17-compute-accounting]]", "[[2026-10-19-harness-design]]", "[[2026-10-24-large-model-adapters]]", "[[2026-10-25-eval-bench-design]]", "[[fast-dllm-v2]]", "[[dream-7b]]", "[[llada-8b]]", "[[qwen3-0.6b-mdlm]]", "[[open-questions]]", "[[runbook-ar-baselines]]"]
---

# Baselines autoregresivos (AR) en el harness: procedencia, auditoría contra el issue #12 y cómo agregarlos

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]). La hizo un subagente de solo lectura el 2026-10-27. Sin revisión humana ([[ADR-0007-claims-and-evidence]]). El issue #12 lo escribió una IA y no está verificado por una persona; acá se usa solo como lista de cantidades a medir, sus afirmaciones y sus citas (incluidos los ids de arXiv que menciona) son `[hipótesis]` y las verifica otro agente. No se descargaron pesos ni se tocó código.

## Qué se leyó y con qué límites

- Repo: `AGENTS.md`, `ARCHITECTURE.md`, `configs/models.yaml`, `src/dllm_planners/` (loop, tipos, adapters, trace, runner, bench, métricas, análisis), `scripts/run.py`, `scripts/bench.py`, notas de modelos del vault. Las citas `archivo:línea` son del árbol local en la rama `cv/feat-benchmark-viewer` (commit `d218901`).
- Fuentes web: model cards y API de HF (`/api/models/<id>`), arXiv de Fast-dLLM v2 (2509.26328), Dream (2508.15487) y LLaDA (2502.09992), docs de transformers y de vLLM. WebFetch no pudo leer los PDF (streams comprimidos); los papers se leyeron en su versión HTML de arXiv, **a través del resumen de un modelo pequeño** que devuelve WebFetch. Las citas y números de sección de abajo son los que ese resumen devolvió, no las leí yo en la página: antes de que alimenten una decisión, una persona debería cotejar las tres frases marcadas con (*).
- Las comparaciones de tokenizer las hice yo bajando solo `tokenizer.json`, `vocab.json`, `merges.txt`, `tokenizer_config.json` y `chat_template.jinja` en las revisiones fijadas (sin pesos).

## 1. Procedencia de cada dLLM y veredicto sobre el mapeo del equipo

| dLLM (clave en `models.yaml`) | De qué AR sale | Base o instruct | Mapeo del equipo | Veredicto |
|---|---|---|---|---|
| `qwen3-0.6b-mdlm` | `Qwen/Qwen3-0.6B`: la card dice "adapted from Qwen3-0.6B using MDLM" y "Base Model: Qwen3-0.6B" `[fuente: model card dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1]` | Es el Qwen3-0.6B post-entrenado (el árbol de modelos de HF lo lista como finetune de `Qwen3-0.6B-Base`); la card no usa las palabras base/instruct `[fuente: model card + API HF, `base_model: Qwen/Qwen3-0.6B`]` | Qwen3-0.6B | **Confirmado** |
| `fast-dllm-v2-1.5b` | `Qwen/Qwen2.5-1.5B-Instruct` `[fuente: model card Efficient-Large-Model/Fast_dLLM_v2_1.5B ("adapts a pretrained AR model (Qwen2.5-1.5B-Instruct)"); paper §3.2 "pretrained Qwen2.5-Instruct models" y §4.1 "Qwen-2.5 1.5B and 7B Instruct models" (*)]` | Instruct | Qwen2.5-1.5B-Instruct | **Confirmado** |
| `fast-dllm-v2-7b` | `Qwen/Qwen2.5-7B-Instruct` `[fuente: API HF de la card, `base_model: Qwen/Qwen2.5-7B-Instruct`; paper §4.1 (*)]` | Instruct | Qwen2.5-7B-Instruct | **Confirmado** |
| `dream-7b-instruct` | Qwen2.5-7B: "Dream 7B is finally initialized with weights from Qwen2.5 7B" (blog HKUNLP, el link apunta a `Qwen/Qwen2.5-7B`, el repo base) y paper §5.2 "initialized from Qwen2.5 weights", §4.3 "same model configuration as Qwen2.5-7B" `[fuente: blog + paper (*)]`. Ni la card ni el README de GitHub dicen de qué AR sale | Origen: Qwen2.5-7B **base** (por el link del blog; el paper no dice la palabra). Dream-Instruct es el SFT de Dream-Base, no se adapta del Instruct de Qwen | Qwen2.5-7B-Instruct | **Parcial**: Qwen2.5-7B-Instruct es el *par post-entrenado* razonable, no el origen. Hay que decirlo así en la nota y el paper |
| `llada-8b-instruct` | **Ninguno.** "a diffusion model trained from scratch under the pre-training and SFT paradigm" (abstract) y "pre-trained from scratch on 2.3 trillion tokens" (§1) `[fuente: paper LLaDA (*)]`; ya figura como `origin: from-scratch` en [[llada-8b]] | n/a | Llama-3-8B-Instruct | **Refutado como "familia"**. LLaDA se comparó a sí mismo con LLaMA3 8B (Tabla 1 base, Tabla 2 post-entrenado; §3.2 dice que LLaDA-Instruct queda "slightly behind LLaMA3 8B Instruct") `[fuente: paper §3.2 (*)]`. Eso justifica Llama-3-8B-Instruct como **comparador de la literatura**, no como baseline "del mismo origen" |

Consecuencias:

- Para Qwen3-MDLM y Fast-dLLM v2 el AR es literalmente el punto de partida: la comparación AR vs dLLM aísla el efecto de la adaptación. Para Dream es un par de la misma familia y tamaño. Para LLaDA es solo un par de tamaño parecido con otro tokenizer, otra arquitectura (LLaDA usa multi-head attention sin GQA, §2.2 `[fuente: paper (*)]`) y otros datos. Conviene no mezclarlos en una misma frase del paper como "baseline AR de la familia".
- Un 7B compartido: `fast-dllm-v2-7b` y `dream-7b` usan el mismo AR (Qwen2.5-7B-Instruct), así que son 4 AR distintos, no 5 (más el draft si se usa speculative decoding, ver §3).

## 2. Los modelos AR: ids, tamaño, licencia, template, tokenizer

SHA de commit y parámetros: API de HF (`https://huggingface.co/api/models/<id>`, consultada el 2026-10-27) `[fuente: API HF]`. Tamaño en disco bf16 = parámetros x 2 bytes `[derivado; no se descargó nada]`; coincide con `total_size` 15.231.233.024 B del índice de Dream en [[dream-7b]].

| AR | HF id y SHA (revisión) | Parámetros (safetensors, BF16) | bf16 en disco | Licencia / acceso | Contexto (`config.json`) |
|---|---|---|---|---|---|
| Qwen3-0.6B | `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` | 751.632.384 (la API lista el `lm_head` aparte; el Base figura con 596.049.920, mismo efecto de embeddings atados que en [[qwen3-0.6b-mdlm]]) | 1,50 GB (1,40 GiB) | Apache-2.0, sin gating | 40960 |
| Qwen2.5-1.5B-Instruct | `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | 1.543.714.304 | 3,09 GB (2,88 GiB) | Apache-2.0, sin gating | 32768 |
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28` | 7.615.616.512 | 15,23 GB (14,18 GiB) | Apache-2.0, sin gating | 32768 |
| Llama-3-8B-Instruct | `meta-llama/Meta-Llama-3-8B-Instruct` @ `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2` | 8.030.261.248 | 16,06 GB (14,96 GiB) | Licencia `llama3` (no Apache). **Gated manual** (`gated: manual` en la API) | 8192 |
| (draft opcional) Qwen2.5-0.5B-Instruct | `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae557604adf67be50417f59c2c2f167def9a775` | 494.032.768 | 0,99 GB | Apache-2.0, sin gating | n/c |

- **Revisión fijable**: los cinco repos tienen SHA de commit, así que se pueden fijar como exige ADR-0010. Ninguno necesita `trust_remote_code` en principio (arquitecturas nativas Qwen2, Qwen3, Llama de `transformers`) `[hipótesis: no probado; Qwen3 requiere una versión reciente de transformers, no se verificó cuál]`.
- **Qué hace falta para Llama 3**: cuenta de HF, aceptar la licencia de Meta en la página del repo, y que Meta apruebe el acceso (el campo `gated: manual` indica aprobación manual; no sé cuánto tarda) `[fuente: API HF para el campo; el proceso de aprobación es conocimiento previo, no lo leí hoy]`. Después, un token de HF en cada máquina (laptop y VM de GCP). La licencia llama3 tiene condiciones propias (atribución, nombre derivado) `[hipótesis: conocimiento previo, no leído hoy; revisar antes de publicar números]`. Existe un espejo sin gating (`NousResearch/Meta-Llama-3-8B-Instruct` @ `53346005fb0ef11d3b6a83b12c895cca40156b6c`, licencia `other`), pero que sus pesos sean idénticos a los de Meta es `[hipótesis]`; se puede cotejar el hash de los safetensors el día que haya acceso al oficial. No hace falta el espejo para las comparaciones de tokenizer de abajo, que ya usé.
- **Cabe en las máquinas** `[derivado]`: el 1,5B en bf16 (2,9 GiB) entra holgado en los 6 GB del 4050; el 0,6B también. Un 7B u 8B (14-15 GiB solo de pesos) no entra en 6 GB y en la L4 de 24 GB deja unos 9 GiB para KV cache y activaciones.

### Tokenizer: ¿es el mismo que el del dLLM?

Pares Qwen y LLaDA: medido sobre los archivos en las revisiones fijadas de `models.yaml` (AR en las revisiones de la tabla de arriba) `[medido: comparación de vocab/merges/added tokens, 2026-10-27]`. **El lado Llama de la última fila:** el `vocab_size` 128256 se midió el 2026-10-31 en el `config.json` de `meta-llama` a la revisión fijada `[medido: config.json @ 8afb486c, 2026-10-31]`. El resto de ese lado (vocab base, merges, tokens agregados, template) sigue viniendo del espejo NousResearch `[fuente: espejo NousResearch, no verificado en el repo oficial]` y no se volvió a medir. No comparé el pre-tokenizer/regex ni el normalizer (la nota [[open-questions]] ya dice que Fast-dLLM v2, Dream y Qwen3-MDLM comparten regex).

| Par (dLLM vs AR propuesto) | Vocab base | Merges | Tokens agregados | `vocab_size` del modelo | ¿Mismo tokenizer? |
|---|---|---|---|---|---|
| Qwen3-0.6B-MDLM vs Qwen3-0.6B | 151643 = 151643, iguales | iguales | +1: `<\|mask\|>` id 151669 (27 vs 26) | 151936 = 151936 | **Sí** (más el token de máscara) |
| Fast-dLLM v2 1.5B vs Qwen2.5-1.5B-Instruct | 151643, iguales | iguales (tras normalizar el formato lista-de-pares vs string) | +1: `\|<MASK>\|` id 151665 (23 vs 22) | 151936 = 151936 | **Sí** (más máscara) |
| Fast-dLLM v2 7B vs Qwen2.5-7B-Instruct | 151643, iguales | iguales | +1: `\|<MASK>\|` id 151665 | 152064 = 152064 | **Sí** (más máscara) |
| Dream-v0-Instruct-7B vs Qwen2.5-7B-Instruct | `vocab.json` idéntico (151643) | `merges.txt` idéntico salvo la línea de cabecera `#version` | no comparados (Dream usa `DreamTokenizer` lento, sin `tokenizer.json`) | 152064 = 152064 | **Sí** (vocab y merges) |
| LLaDA-8B-Instruct vs Llama-3-8B-Instruct (espejo NousResearch) | **126080 vs 128000**, distintos | distintos | 269 vs 256, otros contenidos (`<\|startoftext\|>`, `[gMASK]` ...) | **126464 vs 128256** (128256 `[medido: config.json @ 8afb486c, 2026-10-31]`) | **No** |

Para el LLaDA, el paper lo dice: "the vocabulary size differs due to a tokenizer adapted on our data" (§2.2) `[fuente: paper LLaDA (*)]`.

Lo que implica para las métricas:

- En los tres pares Qwen se puede alimentar **los mismos `prompt_ids`** a ambos modelos y las piezas, `is_word_start` y el conteo de "palabras multi-token" son comparables token a token. Tokens por forward es la misma unidad en AR y dLLM.
- En LLaDA vs Llama-3 no: el mismo texto español se parte en otro número de tokens y otras piezas, así que el OOV de "palabras multi-token" (que depende de cuántas piezas tiene una palabra) y los tokens por forward **no son comparables entre los dos**; solo lo son los números en términos de texto (caracteres o palabras por segundo, calidad medida sobre el texto decodificado).
- Template de chat `[medido: hash sha256 de `chat_template.jinja` / `tokenizer_config.json` en la revisión fijada, y diff]`:
  - Dream y los dos Fast-dLLM v2 llevan el **mismo** template (hash `44d5f08f3f`), cuyo system por defecto es `You are a helpful assistant.`. Qwen2.5-Instruct (hash `cd8e9439f0`) difiere **solo** en esa línea: su system por defecto es `You are Qwen, created by Alibaba Cloud. You are a helpful assistant.` (diff de dos líneas).
  - `encode_prompt` solo manda un mensaje `user` y deja el system al template (`runs/config.py:162-175`, `manifest.prompt.system: null` en `runs/config.py:185-192`). Si se usara cada tokenizer con su template, el AR y el dLLM verían **prompts distintos** sin que el manifest lo diga. Solución: renderizar una vez y alimentar los mismos `prompt_ids` (los tres pares Qwen lo permiten), o pasar un system explícito a ambos.
  - Qwen3: el template de la card del MDLM (hash `87a2728cb8`, archivo `chat_template.jinja`) difiere del de `Qwen/Qwen3-0.6B` (hash `a55ee1b166`, dentro de `tokenizer_config.json`); no lo diff completo `[hipótesis: difieren en el manejo de thinking, sin comprobar]`. La card del dLLM recomienda `enable_thinking=False` `[fuente: model card]`; Qwen3 AR tiene modo thinking por defecto, así que hay que fijarlo igual en ambos.
  - Llama-3-Instruct y LLaDA tienen cada uno el suyo (hashes `ba03a121d0` y `b48c47f644`); stop del Llama: `<|eot_id|>` (eos de `tokenizer_config`). El 2026-10-31, en la revisión fijada `8afb486c`, el Llama no tiene system por defecto y su eos está confirmado en `tokenizer_config.json` y `generation_config.json` `[medido: 2026-10-31]` (ver [[2026-10-28-ar-laptop-smoke]]). Los hashes de arriba siguen siendo del espejo `[fuente: espejo NousResearch, no verificado en el repo oficial; no se hizo diff]`.

## 3. Auditoría del harness contra las cantidades del issue #12

Cantidades que pide el protocolo del issue (sin verificar, `[hipótesis]`): curva calidad vs reloj; tokens/s de reloj; batch 1 y batch máximo; mismo hardware, precisión y largos; AR fuerte (KV cache, motor optimizado, speculative decoding); share de overhead de CPU; varianza de latencia con salidas largas; NFE.

Referencias de código en `src/dllm_planners/` salvo que diga otra cosa.

| Cantidad | ¿La registra hoy? | Dónde y qué falta |
|---|---|---|
| NFE (forwards) | **Sí** | Contado en el loop único, por rol (`decoding/types.py:133-150`, `loop.py:216`), y en `result.json`: `nfe_total`, `nfe_decode`, `nfe_by_role`, `nfe_per_token` (`trace/sample.py:111-117`). Para un AR serían n tokens + 1 prefill. Tokens procesados por token también (`tokens_processed_per_token`) |
| Tiempo de reloj por muestra | **Sí, cruda** | `totals.wall_s` (`trace/sample.py:119`, medido en `loop.py:264,284`, con `torch.cuda.synchronize` en `_sync`, `loop.py:34-41`). Incluye prefill, forwards, selección del planner y armado del trace; excluye carga del modelo, tokenización del prompt y `build_result` |
| Tiempo por forward con sync CUDA | **Sí** | `_timed` sincroniza antes y después de cada forward y de cada `select` (`loop.py:44-47,215,219`); por paso `cost.t_forward_ms` y `cost.t_select_ms` (`loop.py:65-76`) y suma `totals.t_forward_s`. **Matiz**: el "forward" cronometrado del adapter MDLM incluye el softmax sobre `[1,T,V]` de todo el canvas, el top-k y la entropía (`models/mdlm.py:99-112`), o sea que mezcla forward y scoring. Y el sync en cada paso serializa CPU y GPU, a diferencia de un motor real. Es tiempo instrumentado, no latencia de producción `[fuente: código]` |
| Tokens/s de reloj (no por forward) | **Parcial** | `n_generated` y `wall_s` están en `totals`, así que se deriva, pero ningún agregado lo calcula. `analysis/` no contiene `wall_s` ni `t_forward` (grep), el eje X del gráfico de `report.json` es `kept_tokens_per_reveal_fwd` (`analysis/report.py:58`), es decir, tokens por forward. `bench/plan.py:122` lee `wall_s` solo para estimar horas. Cuidado con el denominador: los full-diffusion corren hasta agotar máscaras (`early_exit=False`) y su `wall_s` incluye forwards posteriores al stop |
| Curva calidad vs reloj | **No** | Falta el eje de reloj en `summary.csv` y falta la "calidad": la única métrica construida es la de palabras rotas de H-001 (`metrics/broken_words.py`), que es una tasa de fallas, no una medida de calidad de tarea. Hay que decidir el eje Y antes de graficar |
| Batch > 1 | **No, ningún modelo** | Diseño con batch 1 fijo: `decoding/types.py:3` ("Batch size is always 1"), `loop.py:253-260` (rechaza `prompt_ids` que no sea 1-D), `models/mdlm.py:97-98` (`unsqueeze(0)`), y lo mismo en Dream y Fast-dLLM v2 (`grep batch` solo da comentarios de paridad con el batch 1 oficial). Agregar batch toca `DecodeState`, `StepView`, planners, trace y viewer: contrato compartido |
| Batch máximo / memoria pico | **No** | No se registra pico de VRAM en corridas (solo `scripts/check_env.py:78-88` lo hace en el chequeo de entorno) |
| Mismo hardware | **Sí, parcial** | `manifest.hardware`: GPU, VRAM, compute capability, driver (`trace/manifest.py:70-88`); `gpu_exclusive` queda `None` y el comentario dice "the 4090 is shared; declare by hand" (`manifest.py:87`). Faltan CPU, SO, estado de clocks/temperatura y carga ajena. Una corrida se rechaza al reanudar si cambia GPU, torch o transformers (`runner.py`, `ProvenanceChanged`) |
| Versiones torch / CUDA / transformers / driver | **Sí** | `manifest.versions`: python, torch, transformers, `torch.version.cuda`, harness (`manifest.py:91-105`); driver por `nvidia-smi` (`manifest.py:55-67`). Falta cuDNN y la versión de flash-attn si se usara |
| Misma precisión | **Sí** | `manifest.dtype`: requested, effective, softmax_dtype, attn_impl (`trace/schema.py:211-215`, relleno en `runs/config.py:221`) |
| Mismos largos | **Sí** | `max_new_tokens` en `regime` y en el spec (`configs/experiments/h001-pilot.yaml`: 256 para todos). Largos de salida de 256 quedan debajo de los 320 que menciona el issue como umbral de subestimación de varianza `[hipótesis: cita del issue sin verificar]` |
| Carga del modelo excluida | **Sí** | `bench/execute.py:358` carga fuera de `decode`; `wall_s` empieza en `loop.py:264` |
| Warmup excluido | **No** | No hay corrida de calentamiento (grep `warm` en `src/` y `scripts/`: solo un comentario de ETA en `explore_qwen3_mdlm.py`). La primera muestra de cada carga paga la inicialización de CUDA y autotuning `[hipótesis: no medido]`; `execute.py:386-412` decodifica directo |
| Overhead de CPU | **Parcial / no** | Medido en corridas locales: `wall_s` ≈ `t_forward_s` + 1,5 a 2,8 % (qwen3-0.6b-mdlm y fast-dllm-v2-1.5b en RTX 4050: 32 muestras cada uno; fast-dllm-v2-7b, llada-8b y dream-7b en L4: 2 muestras cada uno) `[medido: promedios de `totals` de las corridas locales en `runs/`, 2026-10-27; mezcla de corridas CLI y de bench, n muy chico]`. Eso es solo el overhead del **loop del harness fuera del forward** (selección, armado de la traza); el overhead de lanzamiento de kernels y de Python **dentro** del forward (el 76 % del issue, `[hipótesis]`) no se puede separar sin un profiler. No se guarda la suma de `t_select_ms` en `totals`, hay que leer `steps.jsonl` |
| Varianza de latencia | **Parcial** | `wall_s` por muestra existe, pero ningún agregado reporta desviación, percentiles ni repeticiones de la misma muestra (una corrida por celda y semilla) |
| AR con KV cache | **No** | No hay adapter AR; `paradigm` es un string libre (`trace/schema.py:26`, sin ramas en `web/`: grep en `web/src` solo lo ve en `schema.d.ts`). Ojo: del lado dLLM, el adapter de Fast-dLLM v2 corre sin cache de bloque (ARCHITECTURE.md, cabecera de estado) y los full-diffusion no tienen cache, por lo que **nuestros tiempos de dLLM no son los de sus mejores configuraciones publicadas** |
| Motor optimizado / speculative decoding | **No** | Nada en el repo, ni dependencia |
| Costo por palabra / por carácter | **No** | Necesario para comparar con LLaDA vs Llama (otro tokenizer, ver §2) |

### Los 5 huecos más importantes contra el issue

1. No existe ningún AR (ni cache, ni motor, ni speculative decoding): el baseline que el protocolo considera "fuerte" no se puede correr.
2. Batch 1 fijo en el contrato (types, loop, adapters): imposible medir el régimen "batch máximo", que según el issue es donde se achica o invierte la ventaja del dLLM `[hipótesis: afirmación del issue]`.
3. El reloj existe pero no llega a los agregados (sin tokens/s, sin eje de reloj en el reporte), es tiempo instrumentado (sync por paso, scoring dentro del forward), no hay warmup ni repeticiones, y los dLLM corren sin sus caches propios.
4. Sin pico de memoria, sin descomposición de overhead de CPU dentro del forward, sin varianza (percentiles, repeticiones) ni CPU/SO en el manifest; `gpu_exclusive` sin declarar en la 4090 compartida.
5. No hay métrica de calidad para el eje Y: solo palabras rotas (OOV, duplicados). Y la métrica OOV depende del tokenizer, que cambia en LLaDA vs Llama.

## 4. Cómo agregar los AR: opciones

### Opción A: adapter AR dentro del loop actual (mismo trace)

Diseño propuesto `[hipótesis: no prototipado]`:

- `ARAdapter` con `DynamicCache` de HF y una `WindowPolicy` de un slot (`ArWindow`): en cada paso extiende el canvas en 1 posición, la ventana es ese slot, el candidato es una sola posición, y un `top-k` con `k=1` la revela. El prefill devuelve el cache, su costo y, como ya hace Fast-dLLM v2 (`models/fast_dllm_v2.py:126-139`), puede devolver el primer token como `Forced` (`forced:prefill_argmax`). `DecodeState.reveal` ya acepta "el siguiente slot libre" (`decoding/types.py:175-193`) y `ModelSpec.logit_shift=True` existe (Fast-dLLM v2). `StopPolicy` con `early_exit=True` y los ids `<|im_end|>` o `<|eot_id|>`.
- Costo: un adapter, una ventana, una entrada en `PROFILES` y `models.yaml` (`paradigm: autoregressive`, `loader: AutoModelForCausalLM`), un tipo de `rate` en `bench/spec.py:45` (hoy solo `threshold` y `steps_fraction`), un test de paridad (tokens y NFE iguales a `model.generate` en greedy, CPU y GPU) y la validación de que 1 forward por token es lo que cuenta. Siguiendo el patrón del repo, el adapter nuevo va con oráculo CPU.
- Qué da: el **mismo `result.json`** por token (`reveal_fwd`, `conf`, `rank`, top-k, entropía), el viewer sin cambios (no ramifica por `paradigm`), la métrica OOV/duplicados tal cual, NFE y tiempos con el mismo método.
- Qué rompe o tensa:
  - `mask_id` y `mask_token` son obligatorios en `ModelSpec` (`types.py:102-109`) y en `ModelInfo` (`trace/schema.py:183-184`, `mask_token: str`). El AR no tiene máscara. Salidas: (i) un id marcador fuera del vocabulario, por ejemplo `vocab_size`, que el modelo nunca ve ni genera (pero `runs/config.py:216` hace `convert_ids_to_tokens(mask_id)` y devolvería `None` o fallaría) o (ii) volver los campos opcionales. (ii) cambia un contrato compartido (schema de la traza y tipos de la API/web: `export_openapi.py` y `pnpm gen:types`), que según AGENTS.md es PR con revisión humana. La regla del schema es "solo se agregan campos, nunca se reinterpretan" y hacer nullable un campo no los reinterpreta, pero es un cambio de contrato que hay que decidir `[hipótesis]`.
  - `reference_kind` (`metrics/broken_words.py:68-94`) no detecta `top-k` con `k=1`, así que un grupo AR no tiene "referencia de un token por paso" y no genera filas pareadas; tampoco tendría sentido emparejarlo contra el grupo de su dLLM (otro modelo).
  - El tiempo del loop es instrumentado (ver §3): un AR paga el sync, el `.tolist()` y el armado del registro en **cada** token (`loop.py:169-198`). Medido con los dLLM, esa parte es 1,5-2,8 % del `wall_s`, pero un AR hace un forward por token (más pasos que un dLLM con rate alto) y su forward con cache es más liviano, así que esa proporción para un AR podría ser mayor `[hipótesis: no medido]`. Por eso A sirve para **trazas, NFE y OOV**, no para el número de velocidad (ver B).
- **Co-reveal en AR**: cada token cae en su propio forward, así que `co_revealed` y `pair_co_revealed` del scorer (`broken_words.py:191-203`, intersección de conjuntos de `reveal_fwd`) dan siempre falso. La métrica está definida y da "exposición cero", que es un control útil (OOV del texto AR con el mismo tokenizer y los mismos prompts). Pero es cero **por construcción**, no medido, y no debe leerse como "los AR no rompen palabras por co-reveal" sin la tasa de OOV al lado. Tampoco es igual al `tau=1.0` del dLLM: aquel es un token por paso en cualquier orden con atención bidireccional. En el viewer los grupos serían singletons; mostrar u ocultar los widgets de co-reveal para `paradigm: autoregressive` es una decisión de UI pendiente `[hipótesis: no inspeccioné el código de `web/` más allá del grep de `paradigm`]`.

### Opción B: `model.generate` de HF, camino separado de velocidad (sin trace)

- Costo: un script chico (tipo `scripts/bench_speed.py`) con warmup, `torch.cuda.synchronize`, N repeticiones, p50 y p95, pico de VRAM, y modo batch N con padding a la izquierda. Sirve igual para AR y, donde los samplers oficiales lo permitan, para los dLLM (`[hipótesis]`: no verifiqué si los samplers oficiales de LLaDA, Dream y Fast-dLLM v2 aceptan batch > 1).
- Qué da: la medición de reloj y el batch máximo sin tocar el contrato de la traza. Con `cache_implementation="static"` más `torch.compile` los docs de HF dicen "up to a 4x speed up", que "varía con el tamaño del modelo (los grandes ganan menos) y el hardware" `[fuente: docs de transformers, "Optimizing inference", rama main]`. Eso es un techo citado de los docs, no una ganancia medida por nosotros.
- Qué no da: conf/entropía/top-k por token (se podría pedir `output_scores` pero cuesta tiempo y memoria y rompería el sentido de "optimizado"). No sirve para el viewer.
- Mantenerlo con `batch 1` y `batch N` cierra el hueco 2 sin refactorizar el loop. El contrato compartido sigue en batch 1.

### Opción C: speculative decoding con `assistant_model` de HF

- Qué dicen los docs: acelera con un modelo asistente más chico; "no degradation in accuracy because the verification forward pass ensures the same outputs"; el asistente y el modelo deben compartir el tokenizer; solo greedy y sampling, **"it doesn't support batched inputs"** `[fuente: docs de transformers, "Optimizing inference", rama main]`. Corre solo con batch 1, que coincide con el régimen 1 del protocolo pero no sirve para el régimen "batch máximo".
- Candidatos de draft `[hipótesis: no probados]`: Qwen2.5-0.5B-Instruct para Qwen2.5-1.5B y 7B (mismo tokenizer de familia; el `vocab_size` del config del 0,5B es 151936 y el del 7B 152064: no verifiqué si HF lo tolera sin ajustes ni si el tokenizer del 0,5B es idéntico: solo comparé 1,5B y 7B). Para Qwen3-0.6B no conozco un Qwen3 más chico, así que no habría draft de la misma familia. Para Llama-3-8B un draft de la familia Llama 3 sería también gated.
- Costo: casi nulo en código con B; el costo real es el acceso y la memoria extra de cargar dos modelos.
- Cambia la semántica del trace si se quisiera trazar: los tokens aceptados de una verificación comparten un `reveal_fwd`, por lo que `co_revealed` **dejaría de ser siempre falso** en AR+speculative. Pero ahí cada token aceptado se verificó condicionado a los anteriores (no son marginales independientes), así que el mismo indicador **no mide lo mismo que en el dLLM**. Si algún día se traza AR+spec, hay que marcar la exposición como no comparable y agregar un rol de forward `draft` (hoy los roles son prefill, decode y commit, `types.py:88-90`). Mi recomendación es no trazarlo: es un número de velocidad, va por B.
- vLLM, por su lado, exige por defecto vocab compartido entre draft y target y, si se usa `use_heterogeneous_vocab`, solo draft greedy `[fuente: docs de vLLM, "Speculative Decoding"]`; declara el muestreo especulativo estándar "theoretically lossless up to the precision limits of hardware numerics" y avisa que "changes in batch size may cause variations in logprobs".

### Opción D: vLLM como motor optimizado

- Costo: dependencia nueva (AGENTS.md: "Ask first: adding a dependency"); "vLLM does not support Windows natively" (WSL o forks de la comunidad), requiere compute capability >= 7.5 y trae binarios compilados para CUDA 12.9 con su propio torch (`"you should use the included PyTorch"`) `[fuente: docs de vLLM, instalación GPU]`, así que lo sensato es un entorno aparte. En la laptop con Windows no se puede; en la VM L4 de GCP (Linux) sí. La página no nombra la RTX 4050 `[no verificado si el 4050 cumple 7.5; Ada es 8.9 por conocimiento previo]`.
- Qué da: continuous batching, prefix caching y los métodos de speculative decoding (draft model, EAGLE, MTP, n-gram) que el protocolo del issue llama "motor optimizado" `[fuente: docs de vLLM]`; el batch máximo real de un servidor.
- Qué no da ni rompe: no emite nuestro trace (a lo sumo logprobs), así que va como otro tipo de resultado (`speed.jsonl` con manifest propio: versión de vLLM, flags). Los tiempos son de request completo, no por forward. Hay que decidir si el dLLM también se mide con un motor equivalente (hay forks de serving de dLLM, no investigados acá), porque comparar un vLLM contra un dLLM en transformers pelado sería otro baseline débil, al revés.

### Batching en general

El batch real en el loop de trazas es una refactorización amplia y del contrato compartido (batch 1 en `DecodeState`, `StepView`, los tres adapters, `window` y los planners, que además deciden por secuencia cuántas posiciones revelar). `[hipótesis del informe externo]` la idea de que con umbral cada secuencia termina en pasos distintos y el batch espera a la más lenta: no la verifiqué. Mi recomendación es **no** meter batch en el loop de trazas y medirlo en el camino B.

## 5. Recomendación

Marcada como `[hipótesis]` porque no está probada; nada de esto se midió todavía.

1. **Primer paso (laptop RTX 4050, un solo PR chico y reversible)**: Opción A para **los dos AR chicos con tokenizer compartido**, Qwen3-0.6B y Qwen2.5-1.5B-Instruct (3,1 GB bf16, sin gating, Apache-2.0). Requisitos: (a) los mismos `prompt_ids` que los de sus dLLM (renderizados una vez, o system explícito: ver §2); (b) `enable_thinking=False` en Qwen3; (c) test de paridad greedy contra `model.generate` y NFE = tokens + 1; (d) decidir antes lo del schema (abajo, pregunta 3). Con eso se corre la misma semilla de `h001-smoke` (10 prompts en español) y se compara la tasa de OOV del AR (exposición cero) con las celdas de referencia del dLLM, con el mismo tokenizer. Esto responde a "¿rompen palabras los AR en español?" sin tocar nada de batch.
2. **Segundo paso, separado**: Opción B, un script de velocidad sin trazas con warmup, sync, repeticiones, p50 y p95, VRAM pico, batch 1 y batch N, tokens/s **y palabras/s**, ejecutado en la **L4** para todo lo que se vaya a comparar (la 4050 de laptop tiene clocks variables y no es comparable con la L4 ni con la 4090 compartida). Incluir a los dLLM con el mismo script para que la comparación de reloj salga de la misma regla.
3. **Después**: speculative decoding con `assistant_model` (Opción C) para Qwen2.5-1.5B y 7B con Qwen2.5-0.5B-Instruct como draft, solo en batch 1; pedir ya el acceso a Llama-3 si se quiere el par con LLaDA (aprobación manual, plazo desconocido); vLLM (D) solo si el equipo decide sostener la afirmación "motor optimizado", y solo en la L4.
4. **Qué evitaría**: usar el `wall_s` del loop de trazas como número de velocidad AR vs dLLM, y llamar "baseline AR fuerte" al AR de A sin cache optimizado ni speculative decoding.

## Qué se implementó (2026-10-27)

Se implementó la opción A y el camino de velocidad B, según el plan `docs/plans/2026-10-27-ar-baselines.md`, en la rama `cv/feat-ar-baselines` (commits `dff50d3` registro y aviso de gated; `5490a6a` adapter AR y ventanas de un slot; `f388e46` argmax y control de fuga de repetición; `fb82599` perfiles, pareo y paridad de prompt; `5f8bcd7` tipo de tasa `autoregressive`; `d53696b` script de velocidad; `5296a39` y `326d4de` API y viewer; `5673505` prompts del script de velocidad; la documentación va en el commit `docs: AR baselines in the harness`). Sin revisión humana.

**Desvío de la recomendación §5.** Se registraron cuatro entradas AR, no dos: `qwen3-0.6b-ar`, `qwen2.5-1.5b-instruct-ar`, `qwen2.5-7b-instruct-ar` y `llama-3-8b-instruct-ar`. Los pares son los del plan (decididos por Ciro): Qwen3-0.6B para `qwen3-0.6b-mdlm`; Qwen2.5-1.5B-Instruct para `fast-dllm-v2-1.5b`; Qwen2.5-7B-Instruct para `fast-dllm-v2-7b` y `dream-7b-instruct`; Llama-3-8B-Instruct para `llada-8b-instruct`. El 7B y Llama quedaron solo en el registro: sin pesos y sin corridas.

**Decisiones de implementación:**

- Trace/0 sin cambios de schema. `mask_id` es `vocab_size` como centinela (fuera del rango de logits; el adapter nunca lo alimenta), `mask_token` es `""` y `paradigm` es `autoregressive`. El co-revelado es cero por construcción.
- El planner es `top-k` con k = 1 más `paradigm: autoregressive`, como dice el plan. Ver la pregunta 3.
- Generación greedy por `generate_greedy` (ver el hallazgo de abajo).
- Pareo de prompts: en los pares Qwen el AR recibe los `prompt_ids` del dLLM pareado (ruta `dllm-ids`); Llama usa su propio template (`own-template`). Un AR nunca es referencia pareada (`reference_kind` devuelve None), y en un grupo AR hay una sola celda, así que sus filas salen `no_reference`.
- Declaración en un experimento: `rate: {kind: autoregressive}`, `pairs_with` y una sola semilla. `bench plan` marca la celda como `unmeasured` y no suma sus horas.
- Velocidad: `scripts/speed_ar.py` es solo AR. Carga, warmup y repeticiones quedan fuera del cronómetro; hay un `sync` antes y otro después de cada `generate`. Prompts, `max_new_tokens` y dtype vienen de la celda del bench (la AR del modelo o la del dLLM pareado). No da números de dLLM.

**Hallazgo del generation config [medido].** En transformers 4.57.6, al pasar un `GenerationConfig` explícito a `generate`, los campos iguales al default de la librería se reemplazan por los valores del `generation_config` del modelo (la advertencia dice "default values have been modified to match model-specific defaults"). Con un Qwen2 chico de prueba, 6 prompts y 16 tokens nuevos: `repetition_penalty=1.05` sola cambió la salida greedy en 4 de 6 prompts, y `1.1` en 5 de 6; el `eos` del modelo no se reemplaza porque no es default (0 de 6). [medido: probe de la Task 2, sin commitear; reproducido por el revisor, 2026-10-27] [fuente: transformers 4.57.6 `generation/utils.py` L1756-1790, leído por quien escribe esta nota; la sobreescritura aplica cuando `use_model_defaults` es None y el `generation_config` del modelo registra transformers >= 4.50].
*Cómo lo evitamos:* `generate(..., generation_config=cfg, use_model_defaults=False)` en `models/ar.py` (`generate_greedy`) y en el script de velocidad, sin depender de la versión. `tests/oracle/test_ar_tiny_parity.py` tiene controles negativos: sin el flag la salida cambia. [hipótesis: no probamos otras versiones de transformers.]

**Medido en CPU (tokenizers y modelos chicos):**

- Pares Qwen: los `prompt_ids` del AR y del dLLM son iguales en los 50 ítems de `es-handwritten-v1`, en los cuatro pares Qwen [medido: `test_ar_prompt_ids_equal_dllm`, revisión de la Task 3; para el 7B se bajaron solo tokenizer y config]. Llama: verificado el 2026-10-31 con su tokenizer en caché: `test_ar_prompt_parity.py`, 10 de 10, incluido `test_llama_prompt_own_template` `[medido: 2026-10-31]`.
- Diferencia de system prompt: el template del dLLM Qwen2.5 inyecta `You are a helpful assistant.`; el del Qwen2.5-Instruct diría `You are Qwen, created by Alibaba Cloud.`. El AR lee así el system del dLLM [medido: prompt renderizado]. El `prompt.system` del manifest sigue en `null` en esa ruta.
- Qwen3: ambos lados terminan en `<think>\n\n</think>\n\n` [medido: plantillas en las revisiones fijadas].
- h001-smoke: `summary.csv` y `paired.csv` quedan idénticos byte a byte tras el cambio, y los 6 ids de celda no cambian [medido: revisor de la Task 4 y de la Task 1].
- Tests de la rama en la última ronda (`326d4de`): 1494 pasaron, 2 saltados [medido: informe de la Task 5].
- Pesos en la caché: `Qwen3-0.6B` y `Qwen2.5-1.5B-Instruct` tienen safetensors; `Qwen2.5-7B-Instruct`: solo config y tokenizer; Llama: solo `generation_config.json` el 2026-10-27 (ni su tokenizer ni su `config.json` estaban en la caché) [medido: listado de los archivos de cada snapshot, 2026-10-27]; el 2026-10-31 ya están el tokenizer y el `config.json`, pero no los pesos `[medido: 2026-10-31]`. `check_env.py` no sirve de evidencia: solo comprueba que exista el directorio del snapshot.

**Corrido el 2026-10-28 en la laptop de Ciro (nota [[2026-10-28-ar-laptop-smoke]]); pendiente en L4 y para 7B y 8B:**

- `tests/gpu/test_parity_ar_gpu.py` (3 prompts por modelo, Qwen3-0.6B y Qwen2.5-1.5B-Instruct). Corrido el 2026-10-28: 3 de 3 funciones pasaron `[medido]`.
- Smoke en la laptop con `scripts/run.py` (ver `vault/55-runbooks/runbook-ar-baselines.md`). Corrido el 2026-10-28 para Qwen3-0.6B y Qwen2.5-1.5B-Instruct `[medido]`. Sigue sin existir ninguna celda AR en `configs/experiments/` (el `h001-ar-smoke` no está escrito).
- `scripts/speed_ar.py` en GPU. Corrido en la laptop el 2026-10-28 (Qwen3-0.6B, batch 1 a 8) `[medido]`; en L4 no corrido.

## Preguntas abiertas para una persona

1. LLaDA vs Llama-3-8B-Instruct: ¿se mantiene como comparador solo de la literatura (otro tokenizer, otra arquitectura, gated), se agrega o se reemplaza por Qwen2.5-7B-Instruct (compartido con Dream y Fast-dLLM v2-7B, ya sin gating)? Si se mantiene: ¿quién pide el acceso de Meta y se usa el espejo NousResearch mientras tanto (con la salvedad de que sus pesos no están cotejados)?
2. Dream: ¿se acepta Qwen2.5-7B-Instruct como par post-entrenado aunque el origen sea el 7B base? ¿Y cómo se nombra en el paper ("AR de la misma familia" vs "AR de origen")? Conviene cotejar las tres frases (*) a mano.
3. Schema de la traza: ¿marcador de máscara fuera de vocabulario, o `mask_id`/`mask_token` opcionales (contrato compartido, requiere PR con revisión)? ¿Cómo se nombra al AR si ADR-0001 define planner como count x grouping (¿`top-k` con `k=1` y `paradigm: autoregressive`)? No creo ningún ADR.
4. Eje Y de la curva calidad vs reloj: ¿qué métrica de calidad (la de palabras rotas no es de calidad de tarea)? Y la unidad X por la diferencia de tokenizer: ¿tokens/s, palabras/s o caracteres/s?
5. Muestreo: Dream usa `temperature=0.1, top_p=0.9` (receta de los autores, `h001-pilot.yaml`), los otros greedy. ¿El AR corre en greedy, con la misma receta que su dLLM o con ambas?
6. Cachés: los dLLM corren sin cache de bloque (Fast-dLLM v2 con `use_block_cache=False`, full-diffusion sin cache). ¿Se mide el dLLM también con su configuración publicada más rápida para el protocolo de velocidad? Si no, la comparación subestima al dLLM.
7. ¿Hardware oficial para números de reloj: solo la L4 (y declarar `gpu_exclusive`), dejando la 4050 solo para desarrollo y trazas?
8. Si algún día se traza AR+speculative: ¿se acepta marcar la exposición de co-reveal como "no comparable" y agregar un rol `draft`?
9. ¿Se quiere batch real en el loop de trazas para la Etapa 2 (refactor del contrato compartido), o alcanza con el camino B de velocidad?

### Estado de las preguntas (2026-10-27, sin revisión humana)

| # | Estado | Qué quedó |
|---|---|---|
| 1 | Parcial | Llama queda como comparador de LLaDA (decidido en el plan). Acceso aprobado el 2026-10-27, según Ciro. Stop ids y template verificados el 2026-10-31 en la revisión fijada `[medido]`: `[128009, 128001]` es el mismo conjunto que el `generation_config`, sin system por defecto, y `own-template` pasa su test. Abierto: si se mantiene como comparador (pregunta 1 de arriba). El espejo NousResearch no se usó para stop ids ni template; sus hashes siguen en la tabla. |
| 2 | Parcial | El par Dream con Qwen2.5-7B-Instruct está decidido en el plan. Abierto: la redacción (origen base contra par post-entrenado) y el cotejo a mano de las tres frases (*). |
| 3 | Resuelta, nombre provisional | Sin cambio de schema (centinela `vocab_size`, `mask_token` `""`). Nombre: `top-k` con k = 1 y `paradigm: autoregressive`, default del plan. Ciro lo preguntó y no hay respuesta registrada; si quiere otro nombre, se cambia antes del PR. |
| 4 | Abierta | Solo hay velocidad en tokens por segundo (`speed_ar.py`). Sin métrica de calidad y sin unidad de palabras o caracteres por segundo. |
| 5 | Parcial | Los AR corren siempre en greedy (`generate_greedy`). Abierto: si además se corre el AR con la receta de Dream (T 0.1). |
| 6 | Abierta | No existe el camino de velocidad sin trazas para dLLM (`timed=False`). Sin él no hay reloj justo de dLLM. |
| 7 | Abierta | El plan prevé la L4 para los números de reloj; no hay ninguna corrida. `gpu_exclusive` y `vram_gib` no se registran todavía. |
| 8 | Abierta | Speculative decoding está fuera de alcance del plan. |
| 9 | Parcial | El batch se mide solo en `speed_ar.py` (camino B); el loop de trazas sigue en batch 1. La decisión para la Etapa 2 sigue abierta. |

## Qué sigue sin saberse

- Costo real del AR dentro del loop de trazas (overhead por token) y su `t_forward` con KV cache en la 4050 y la L4: no medido.
- Si HF acepta un asistente con `vocab_size` distinto al del target (0,5B vs 7B) sin parches; si el tokenizer del 0,5B es idéntico al del 7B.
- Si los samplers oficiales de LLaDA, Dream y Fast-dLLM v2 aceptan batch > 1.
- Diff completo del template de `Qwen3-0.6B-diffusion-mdlm` contra el de `Qwen3-0.6B`; pre-tokenizer/regex de los pares.
- Condiciones exactas de la licencia llama3 y plazo de aprobación del acceso.
- Todas las afirmaciones sobre papers vienen del resumen de WebFetch, y las del issue #12 no se verificaron.
- Llama-3-8B-Instruct: stop ids y template verificados el 2026-10-31 en la revisión fijada (`[medido]`). El acceso está aprobado (según Ciro, 2026-10-27); no hay pesos descargados ni se corrió nada con ese modelo.
- Corridas AR reales: el 2026-10-28, en la laptop de Ciro, corrieron el smoke de Qwen3-0.6B y Qwen2.5-1.5B-Instruct, la paridad GPU (3 de 3 funciones) y la velocidad de Qwen3-0.6B (batch 1 a 8) (nota [[2026-10-28-ar-laptop-smoke]], `[medido]`). La medición en L4 y los 7B y 8B siguen pendientes, así que el costo real del AR en L4 y su velocidad frente a un dLLM son `[no medido]`.
