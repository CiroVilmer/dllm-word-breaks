---
type: model
id: qwen3-0.6b-mdlm
status: draft
created: 2026-10-17
updated: 2026-10-20
author: ciro
written_by: claude-code
tags: [model, dllm, full-diffusion, a2d, debugging-proxy]
stage: both
hf_id: "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
hf_revision: "c8d24a3f4adaeef46881b450e1bf7d1005203bd7"
params_total: "751.6M tensors en el archivo (596.0M si lm_head queda atado a embed_tokens)"
params_active: "same (dense)"
paradigm: full-diffusion
origin: "converted from Qwen3-0.6B (AR, post-trained; ver Identidad)"
tokenizer: "Qwen2Tokenizer (Qwen3, byte-level BPE)"
vocab_size: 151936
mask_token_id: 151669
context_length: "no reportado (config: max_position_embeddings 40960; SFT con max_length 1024)"
license: "apache-2.0"
paper: "https://arxiv.org/abs/2602.22661"
code_url: "https://github.com/ZHZisZZ/dllm"
verified_against: [paper, code, config, model-card]
related: ["[[planner]]", "[[count-rule]]", "[[grouping-rule]]", "[[nfe]]", "[[ref-dllm-resumen]]", "[[project-overview]]", "[[dream-7b]]", "[[llada-8b]]", "[[fast-dllm-v2]]", "[[sdar]]", "[[models-comparison]]", "[[ADR-0008-model-set]]"]
---

# Qwen3-0.6B-diffusion-mdlm-v0.1

## Resumen

Qwen3-0.6B (autoregresivo) convertido a un masked diffusion LM bidireccional con solo SFT (sin continual pretraining), usando el framework dLLM (Zhou et al., 2026). Es el modelo "full-diffusion" más chico del set: cabe en una RTX 2060 de 6 GB. Sirve como proxy de debugging para el harness y los planners antes de pasar a LLaDA / Dream en la 4090. Su capacidad en español es desconocida (los datos de SFT son en inglés más código; ver §5), así que sirve para depurar mecánica, no para sacar conclusiones sobre español. También se resume el hermano `Qwen3-0.6B-diffusion-bd3lm-v0.1` (block diffusion), al final de §2.

## Identidad y versiones

| Campo | Valor | Fuente |
|---|---|---|
| HF id | `dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1` | model card |
| Revisión pineada | `c8d24a3f4adaeef46881b450e1bf7d1005203bd7` (lastModified 2026-04-13) | `[fuente: HF API /api/models, campo sha]` |
| Hermano | `dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1`, rev `60f77bba67ba94231c16f5fb29bc66c500b038f1` | `[fuente: HF API]` |
| Variantes | una sola (SFT chat); no hay base/instruct separados | `[fuente: model card]` |
| Licencia | Apache-2.0 (modelo y repo dLLM) | `[fuente: model card; GitHub API license]` |
| Modelo de partida | `Qwen/Qwen3-0.6B` (post-trained, no el `-Base`) | `[fuente: README HF base_model; examples/a2d/README.md, comando convert.py con "Qwen/Qwen3-0.6B"]` |
| Pesos | `model.safetensors` 1 503 300 328 B, BF16 | `[fuente: HF API ?blobs=true]` |
| Código del modelo | `modeling_qwen3.py` en el propio repo HF (requiere `trust_remote_code=True`) | `[fuente: config.json auto_map]` |
| Código de dLLM (pin) | commit `ca176752fbceec49c6b4777a2c18ae88e4eb10ed` de `ZHZisZZ/dllm` (main al 2026-10-17, commit del 2026-04-15) | `[fuente: GitHub API]` |

- Las tablas de resultados de la model card y del paper apuntaban a `Qwen3-0.6B-Base` como baseline AR "reportado"; los autores confirmaron que las cifras son del Base, no del modelo post-trained que se usó como backbone `[fuente: GitHub issue #46]`. Es decir, el backbone y el baseline no son el mismo checkpoint.
- Nombre en el paper: `Qwen3-0.6B-mdlm-v0.1` `[fuente: paper §4.2.2, Tabla 3]`.

## Arquitectura

Tabla desde `config.json` (rev pineada) `[fuente: config.json]`:

| Campo | Valor |
|---|---|
| Clase | `A2DQwen3LMHeadModel` (model_type `a2d-qwen3`), subclase de `transformers.Qwen3ForCausalLM` |
| Capas | 28 (todas `full_attention`) |
| hidden_size / intermediate_size | 1024 / 3072 |
| Heads / KV heads / head_dim | 16 / 8 (GQA) / 128 |
| Norm / activación | RMSNorm eps 1e-6 / SiLU |
| Posición | RoPE, `rope_theta` 1 000 000, sin rope_scaling |
| `max_position_embeddings` | 40960 (heredado del Qwen3; no es la longitud de entrenamiento) |
| `tie_word_embeddings` | `true` en config, pero el safetensors guarda `lm_head.weight` y `model.embed_tokens.weight` como tensores separados (ambos [151936, 1024]) `[fuente: cabecera del safetensors, leída por HTTP range]` |
| dtype publicado | bfloat16 |
| `vocab_size` (filas de embedding) | 151936 (el tokenizer tiene 151670 ids, 0..151669) |
| `use_cache` | `true` en config (ver §9) |
| transformers de referencia | 4.57.0 |

Qué cambia respecto de un transformer AR estándar:

- **Máscara de atención.** La conversión reemplaza la máscara causal por una máscara bidireccional que solo oculta padding: en `A2DQwen3Model.forward`, si `attention_mask` es `None` se arma `ones`, si es 2D se convierte con `_prepare_4d_attention_mask(attention_mask, self.dtype)`, y ese tensor se usa en todas las capas (`modeling_qwen3.py`, bloque "NEW CODE (bidirectional, padding-only mask)") `[fuente: modeling_qwen3.py:A2DQwen3Model.forward]`. El resto (pesos, RoPE, MLP, norms) es Qwen3 sin tocar `[fuente: convert.py, carga con strict=False del state_dict original]`.
- **Sin cambio de arquitectura para el mask token.** `<|mask|>` se agrega al tokenizer con `add_special_tokens({"mask_token": "<|mask|>"})` (id 151669), que queda dentro de las 151936 filas de embedding ya existentes, así que no hay resize `[fuente: dllm/utils/models.py:get_tokenizer; tokenizer.json]`. `[hipótesis]` Esa fila de embedding no estaba entrenada en el Qwen3 original (fila de relleno); el SFT la aprendió. No lo verificamos.
- **Sin right-shift de logits.** El paper dice que no se aplica el truco de desplazar logits (como en DiffuLLaMA / RND1) porque degradaba el desempeño `[fuente: paper §4.2.2, p. 8]`. En el sampler `right_shift_logits` por defecto es `False`; no activarlo.
- **No hay condicionamiento por tiempo `t`.** El forward recibe solo `input_ids` y `attention_mask`; la fracción de máscara se infiere de la entrada `[fuente: modeling_qwen3.py (firma de forward); trainers/mdlm.py:compute_loss]`.
- Estructuralmente la máscara es full bidireccional. El hermano BD3LM usa el mismo `modeling_qwen3.py` (verificado en el repo HF del bd3lm: mismo bloque "padding-only mask"); la restricción block-causal se aplica pasando una máscara 4D / BlockMask desde el trainer/sampler `[fuente: modeling_qwen3.py de ambos repos; issue #100, respuesta de los autores]`.

## Tokenizer

| Campo | Valor | Fuente |
|---|---|---|
| Clase | `Qwen2Tokenizer` (byte-level BPE, familia Qwen2/Qwen3) | `tokenizer_config.json` |
| Ids en `tokenizer.json` | 151670 (0..151669) | `[fuente: tokenizers 0.22.2, get_vocab_size()]` |
| Mask token | `<|mask|>` = **151669** | `[fuente: special_tokens_map.json, added_tokens.json, tokenizer.json]` |
| EOS | `<|im_end|>` = 151645 | `[fuente: config.json, special_tokens_map.json]` |
| BOS / PAD | `<|endoftext|>` = 151643 (ambos) | `[fuente: tokenizer_config.json]` |
| `add_bos_token` | `false` | `[fuente: tokenizer_config.json]` |
| Otros especiales | `<|im_start|>` 151644, `<think>` 151667, `</think>` 151668, etc. | `[fuente: tokenizer_config.json]` |

- **Marcador de inicio de palabra: `Ġ` (U+0120) prefijo**, convención byte-level BPE de GPT-2/Qwen. Verificado en `vocab.json` (`Ġthe`, `Ġque`, `Ġde`, `Ġel` existen como tokens) y tokenizando con `tokenizers` 0.22.2 sobre el `tokenizer.json` del repo `[fuente: tokenizer.json / vocab.json; ejecución propia puntual, no es una medición del proyecto]`.
- Ejemplo de fertility en español, mismo tipo de caso que el del proyecto: `" increíblemente inmediatamente"` -> `Ġincre | Ã­ (la í son 2 bytes: \xc3\xad) | ble | mente | Ġin | medi | at | amente` (8 tokens para 2 palabras) `[fuente: tokenizers, salida directa]`. `" La organización internacional"` -> 3 tokens (una por palabra). Es decir, las palabras frecuentes son 1 token; las largas y con acentos se parten, y un carácter acentuado puede partirse en bytes. `[hipótesis]` Primera aproximación para el grouping por palabra: una palabra empieza en un token con prefijo `Ġ` (o al principio de la secuencia) y las continuaciones no lo tienen. Falla tras `¿`, `¡`, `(`, comillas y saltos de línea (mismo vocabulario que [[fast-dllm-v2]], donde `¿` lleva `Ġ` y la palabra siguiente no), así que conviene derivar los límites con offsets de caracteres.
- Cuidado: tras la plantilla de chat, el primer token de la respuesta no lleva `Ġ` (sigue a `\n`); y los espacios sueltos son el token `Ġ` (220). `Ġ` por sí solo no implica palabra nueva con contenido `[fuente: tokenizers, p.ej. "Hola <|mask|> mundo" -> ['Hola','Ġ','<|mask|>','Ġmundo']]`.
- Compartido con [[fast-dllm-v2]], [[dream-7b]] y [[sdar]]: `vocab.json`, `merges.txt` y regex de pre-tokenización iguales; cambian el id y el string de la máscara y los especiales añadidos `[fuente: cotejo de archivos de HF en las revisiones fijadas, integración 2026-10-17]`. LLaDA-8B y LLaDA-MoE usan otros tokenizers ([[llada-8b]], [[llada-moe-7b-a1b]]). Una misma función de "inicio de palabra" sirve a los cuatro modelos de la familia Qwen; LLaDA y LLaDA-MoE necesitan la suya.
- Chat template: es el de Qwen3 con soporte `enable_thinking`. `get_tokenizer` de dLLM fija `enable_thinking=False` por defecto, lo que agrega `<think>\n\n</think>` vacío; con `AutoTokenizer` a secas el default del template es otro. La model card pide pasar `enable_thinking=False` explícito `[fuente: dllm/utils/models.py; model card Quick Start]`.

## Entrenamiento

- **Etapas.** Solo SFT; sin continual pretraining `[fuente: paper §4.2.2 "no continual pretraining"; examples/a2d/README.md "trained purely with SFT"]`. Sin RL.
- **Datos.** Mezcla de `allenai/tulu-3-sft-mixture`, `HuggingFaceTB/smoltalk`, `OpenCoder-LLM/opc-sft-stage1[lang:python]` y `opc-sft-stage2[lang:python]` `[fuente: paper §4.2.2; README a2d, flag --dataset_args]`. Cantidad de tokens: no reportado.
- **Idioma de los datos.** El paper y la model card no declaran el idioma. `[hipótesis]` Predominantemente inglés + Python (Tulu 3 y SmolTalk son colecciones mayormente en inglés con algo de multilingüe; no lo contamos). Proporción de español: **no reportada**. No hay evaluación en español en el paper.
- **Hiperparámetros.** max_length 1024, 10 épocas, lr 1e-4, global batch 2048 (16 por GPU x 2 acumulación x 64 GPU), bf16, scheduler coseno, 64xA100 con DeepSpeed ZeRO-2; ~10 h según el README `[fuente: paper §4.2.2; examples/a2d/README.md]`. Pérdida solo sobre tokens de respuesta (`mask_prompt_loss=True`).
- **Padding en la pérdida.** El collator usa `NoAttentionMaskWrapper` (el padding es visible) y `label_pad_token_id=tokenizer.pad_token_id`, o sea que las posiciones de padding son enmascarables y se entrena a predecir `<|endoftext|>` en la cola `[fuente: examples/a2d/mdlm/sft.py; paper Fig. 1 pie; issue #81 (respuesta de los autores, sobre LLaDA, mismo diseño)]`. Esto afecta el comportamiento de EOS al decodificar (§9).
- **Objetivo (MDLM).** Cada token se enmascara con probabilidad $t$ (schedule lineal) y se minimiza la NLL reponderada:

$$\mathcal{L}_{\text{MDLM}} = \mathbb{E}_{t\sim U(0,1),\,x_0}\left[\frac{1}{t}\sum_{i\in M_t} -\log p_\theta(x_0^i \mid x_t)\right]$$

`[fuente: paper §2, ec. (2)]`. En el código: $t = \epsilon + (1-\epsilon)\,u$ con $u\sim U(0,1)$ por ejemplo, $p_{\text{mask}} = 1-\alpha(t)$, con `LinearAlphaScheduler` ($\alpha=1-t$); peso por scheduler ($1/t$ en el caso lineal) y normalización `token` por defecto `[fuente: dllm/core/trainers/mdlm.py:compute_loss (loss_weight_type="scheduler", loss_norm_type="token"); dllm/core/schedulers/alpha.py]`. El forward del entrenamiento no recibe `t`.
- **Cómputo reportado.** 64xA100, ~10 h `[fuente: examples/a2d/README.md]`.

## Inferencia y decodificación

**Sampler oficial.** `dllm.core.samplers.MDLMSampler.sample(inputs, config=None, **kwargs)` en `dllm/core/samplers/mdlm.py` (también `infill`). Hereda de `BaseSampler` (`base.py`), cuyo contrato es `Sampler(model, tokenizer, scheduler=LinearAlphaScheduler()).sample(...)` `[fuente: samplers/mdlm.py, base.py; paper §3.2, Fig. 2]`. Además la model card trae una función `generate(...)` autocontenida (copia de LLaDA) para usar sin instalar dLLM.

Defaults de `MDLMSamplerConfig` `[fuente: samplers/mdlm.py:MDLMSamplerConfig]`: `max_new_tokens=128`, `block_size=128`, `steps=128`, `temperature=0.0`, `remasking="low_confidence"`, `stochastic_transfer=False`, `cfg_scale=0.0`, `suppress_tokens=None`, `begin_suppress_tokens=None`, `right_shift_logits=False`.

**Settings de decodificación según cada fuente (no hay un "recomendado" único):**

| Fuente | steps | max_new_tokens | block_size | remasking |
|---|---|---|---|---|
| `MDLMSamplerConfig` (default) | 128 | 128 | 128 | low_confidence |
| model card, `generate()` (firma) | 128 | 128 | 64 | `"random"` (default de la firma) |
| model card, ejemplo y tabla "Generation Parameters" | 256 | 256 | 64 | low_confidence |
| `examples/a2d/mdlm/chat.py` (default) | 128 | 128 | 32 | low_confidence |
| `examples/a2d/mdlm/eval.sh` (benchmarks) | 256 | 256 | 256 (un solo bloque) | low_confidence (default) |
| eval.sh, MMLU y HellaSwag | 3 | 3 | 3 | idem |
| docstring de `a2d/eval.py` (gsm8k 5-shot) | 256 | 256 | 32 | idem |

`[fuente: cada archivo citado]`. El paper no lista el decoding de la Tabla 3 en el texto leído (§4.2.2); lo más cercano a "como se evaluó" es `eval.sh`: **steps = max_new_tokens = block_size = 256**, o sea 1 token por forward pass y atención sobre toda la secuencia. `[hipótesis]` Para observar el comportamiento "full diffusion" (sin restricción de bloque) conviene `block_size = max_new_tokens`; el sampler con `block_size < max_new_tokens` es semi-autoregresivo en el *commit* (aunque el modelo sigue viendo todo, issue #100).

**Mask token y canvas.** `x` = prompt + `max_new_tokens` posiciones `<|mask|>`; el resto del canvas (padding por batch) se inicializa con `eos_id` (151645) y su `attention_mask` es 0 `[fuente: mdlm.py:107-117]`.

**Qué posiciones se revelan (planner incorporado).** Dentro de cada bloque, por paso:
1. Forward -> `logits` (`mdlm.py:175`).
2. `x0 = argmax(logits + gumbel)` (`mdlm.py:187-190`); con `temperature=0` es argmax puro.
3. Score por posición: `low_confidence` = softmax de `x0` (`mdlm.py:197-201`) o `random` (`mdlm.py:202-205`). No hay otros modos: cualquier otro string lanza `NotImplementedError` (`mdlm.py:206-207`).
4. Se descartan posiciones fuera del bloque actual (`mdlm.py:209-211`) y no enmascaradas (`mdlm.py:213-217`).
5. `topk(confidence[j], k=num_transfer_tokens[j, i])` y commit (`mdlm.py:219-230`).

`[fuente: samplers/mdlm.py, commit ca17675, líneas citadas]`. Los commits son irreversibles (no hay remasking de posiciones ya reveladas).

**El conteo `k` por paso** viene de `get_num_transfer_tokens` (`samplers/utils.py:6-69`, llamado en `mdlm.py:150`): un calendario precalculado por bloque a partir de `scheduler.reverse_mask_prob`, con redondeo, que descarta los pasos con 0 transferencias (por eso `effective_steps = num_transfer_tokens.size(1)` puede ser menor que `steps`) `[fuente: utils.py:28-69; mdlm.py:158]`. `[medido ad hoc]` Con `LinearAlphaScheduler` el paso `j` revela `round(m / (steps - j))` máscaras, con `m` las que quedan (redondeo a par en .5, cuentas en float32/float64); el último paso revela todas las que quedan y los pasos con 0 se descartan. No es el reparto base + resto de `generate()` de la model card: 10 máscaras en 4 pasos dan (2, 3, 2, 3) contra (3, 3, 2, 2) (lo segundo leído en el código de la card, no ejecutado). Reimplementación idéntica a la función textual del commit fijado en una grilla de 69 x 79 (máscaras x pasos), medida en CPU sin pesos el 2026-10-20 con un script no guardado en el repo (una grilla de 12 x 14 y el caso de 10 máscaras en 4 pasos están en `tests/unit/test_schedules.py`); nadie lo revisó. Ver [[2026-10-20-qwen3-mdlm-adapter]].

**Mapeo a nuestro vocabulario `[hipótesis]`:** count rule = `top-k` con k fijo por paso (calendario, no depende de la confianza); grouping rule = ninguna (el score es por posición y no mira límites de palabra). No es una de las cinco reglas de agrupamiento nombradas en ADR-0001; habría que decidir si se registra como "sin agrupamiento" o se la identifica con `co-reveal` según la definición del glosario (línea 77). No es `threshold`: aquí no existe ningún umbral de confianza.

**¿Planner enchufable?** No. `MDLMSampler` tiene el planner embebido en `sample()`; la única perilla es el string `remasking` y los calendarios del `scheduler`. El paper dice que el `Sampler` es intercambiable como clase (p. ej. `MDLMFastdLLMSampler`) `[fuente: paper §3.2]`, pero el sampler Fast-dLLM del repo existe solo para LLaDA y Dream (`dllm/pipelines/fastdllm/{llada,dream}/sampler.py`); soporte para A2D está pedido en el issue #91 (abierto) `[fuente: árbol del repo, issue #91]`. PR #106 (cerrado) agrega "entropy-priority inference scheduling" tocando `mdlm.py` y `utils.py`; no lo leímos en detalle `[no verificado]`.

**Dónde engancharía un planner propio.** Lo más limpio es subclasear `MDLMSampler` (o copiar `sample()`) y reemplazar el bloque `mdlm.py:196-230` (variables `x0`, `x0_p`, `mask_index`, `confidence`, `transfer_index`), o sea: la lista de candidatas (`mask_index` ∩ bloque), la regla de conteo (hoy `num_transfer_tokens[j, i]`) y la de agrupamiento (hoy ausente; habría que inyectar una función `word_id(token_id)` basada en `Ġ`). `[hipótesis]` Para planners con threshold hace falta un k variable por paso, lo cual rompe el calendario precalculado y el recuento "steps por bloque".

**KV cache.** El sampler no usa cache entre pasos (cada paso hace un forward completo sobre el canvas) `[fuente: mdlm.py:175-177]`. Con atención bidireccional no hay cache exacto; el cache aproximado tipo Fast-dLLM no está implementado para A2D (#91).

**Cómo contar NFE.** Un forward por iteración del loop interno (`mdlm.py:161`). Con `cfg_scale > 0` el forward corre sobre batch duplicado (una sola llamada, `mdlm.py:165-173`), así que cuenta como 1 forward pero con 2x de cómputo; hay que reportar ambos. NFE real = iteraciones ejecutadas (puede ser < `steps`, ver arriba), no el `steps` nominal `[fuente: mdlm.py; AGENTS.md "Count NFE in the single decode loop"]`. `histories` (si `return_dict=True`) guarda el canvas tras cada paso (`mdlm.py:131-132, 231-232`), útil para observar el orden de revelado en la Etapa 1.

## Claims del paper

Todos "reportados por los autores"; ninguno reproducido por nosotros. `[fuente: paper §4.2.2, Tabla 3, p. 8]`, evaluado "con el pipeline unificado de dLLM" (lm-evaluation-harness extendido, §3.3).

| Benchmark | MDLM (paper T3) | MDLM (model card) | BD3LM (paper T3) | BD3LM (model card) | Qwen3-0.6B-Base (reportado) |
|---|---|---|---|---|---|
| GSM8K | 29.3 | 29.8 | 46.3 | 46.6 | 59.6 |
| MATH | 8.7 | 8.8 | 12.9 | 13.9 | 32.4 |
| BBH | 26.7 | 27.0 | 26.6 | 27.0 | 41.5 |
| MMLU | 40.0 | 40.0 | 39.1 | 38.8 | 52.8 |
| MMLU-Pro | 17.3 | 17.6 | 13.8 | 14.1 | 24.7 |
| HellaSwag | 42.1 | 42.1 | 39.3 | 40.0 | 47.4 |
| HumanEval | 30.5 | 30.5 | 46.3 | 47.6 | 32.3 |
| MBPP | 29.2 | 29.2 | 38.2 | 32.0 | 36.6 |

- Las cifras de la model card (HF, rev pineada) difieren levemente de las del paper v1, y MBPP del BD3LM difiere en 6 puntos; ninguna fuente explica la diferencia `[fuente: comparación de model card y paper Tabla 3]`. Usar ambas como "rango reportado".
- Narrativa del paper: los dos DLMs "todavía quedan por debajo de sus contrapartes AR en la mayoría de benchmarks de conocimiento y razonamiento"; BD3LM supera al Base en HumanEval/MBPP según el paper. No hay velocidad ni NFE reportados para estos modelos `[fuente: paper §4.2.2]`.
- El paper no compara con el Qwen3-0.6B post-trained del que se partió (ver issue #46).
- Idioma de todos los benchmarks: inglés (GSM8K, MATH, BBH, MMLU, MMLU-Pro, HellaSwag) y código (HumanEval, MBPP). Ninguno en español `[fuente: nombres de las tareas en eval.sh; los datasets son los estándar en inglés, afirmación de conocimiento general no verificada tarea por tarea]`.
- Advertencia de los propios autores: los DLMs son muy sensibles a hiperparámetros de inferencia (p. ej. `max_new_tokens` fija cuánto padding hay en la ventana bidireccional) `[fuente: paper §3.3, Takeaway; Fig. 4 pie]`.

## Requisitos y VRAM

- `trust_remote_code=True` necesario; carga con `AutoModelForMaskedLM.from_pretrained(..., dtype=torch.bfloat16, trust_remote_code=True)` `[fuente: model card; config.json auto_map]`. `AutoModelForCausalLM` no está en `auto_map`.
- Versiones fijadas por los autores: `transformers==4.57.0`, `accelerate==1.11.0`, `peft==0.17.1`, `datasets==4.2.0`, `deepspeed==0.18.0`; `flash-attn==2.8.3` es **opcional** `[fuente: pyproject.toml]`. El modelo no exige flash-attn: usa la atención de transformers con máscara 4D. `torch` sin versión fijada en pyproject.
- `[hipótesis]` `modeling_qwen3.py` importa `_prepare_4d_attention_mask` de `transformers.modeling_attn_mask_utils`; podría desaparecer en versiones nuevas de transformers, así que conviene respetar 4.57.x.
- Windows: no verificado. `[no verificado]` Para solo inferencia con este modelo no hace falta instalar `deepspeed` ni `flash-attn` (que suelen dar problemas en Windows); basta `torch`, `transformers==4.57.0`, y copiar el sampler o instalar `dllm` sin extras. Hay un issue de MPS (#119, Mac) y de ROCm (#26, #34); ninguno de Windows hallado.
- **bf16 vs fp16 (Turing, RTX 2060).** Pesos publicados en bf16 y SFT en bf16. `[hipótesis]` Turing no tiene bf16 nativo, así que en la 2060 hay que cargar en fp16 (o bf16 emulado, lento); el riesgo de overflow/NaN de activaciones en fp16 en un modelo entrenado en bf16 no está medido ni reportado. Hay que comparar logits fp16 vs bf16 (en CPU o 4090) antes de confiar en la 2060 para algo más que depurar mecánica. Los planners solo son comparables en bf16/fp16 sin cuantizar.

Estimación de VRAM, B = 1, **todo `[hipótesis]`** (aritmética sobre config; no medida):

- Pesos: 751.6M x 2 B = **1.50 GB** si ambos tensores se cargan; **~1.19 GB** (596.0M) si `lm_head` queda atado a `embed_tokens` como dice `tie_word_embeddings`.
- Logits: `vocab (151936) x L x bytes`. Con la fórmula del brief (fp32, 4 B): L=300 -> 182 MB; L=512 -> 311 MB; L=1024 -> 622 MB. Los logits salen en el dtype del modelo (fp16: la mitad); el sampler hace además `softmax` (otra copia) y, si `temperature>0`, convierte a float64 (8 B) con varias copias temporales (`exp`, ruido), es decir unos 2.5 GB extra a L=512.
- KV: ~112 KiB/token (28 capas x 2 x 8 KV heads x 128 x 2 B); a L=1024 ~115 MiB, solo si se instancia un `DynamicCache` en cada forward (§9).
- Overhead de contexto CUDA ~0.3-0.5 GB.

| Tarjeta | L (prompt + gen) | Estimación total (greedy) | Con temperature>0 (float64) |
|---|---|---|---|
| 6 GB (2060, fp16) | 300-512 | ~2.5-3 GB, entra con holgura | ~4.5-5.5 GB, justo |
| 6 GB | 1024 | ~3.5-4 GB | probablemente no entra |
| 12 GB | 1024, B hasta ~4 | entra | entra con B pequeño |
| 24 GB (4090, bf16) | cualquiera de interés | entra con holgura | entra |

Con batch B los logits escalan x B (y x2 con CFG). Medir antes de afirmar.

## Trampas de implementación

1. **Defaults inconsistentes entre fuentes** (tabla de §6): la firma de `generate()` de la model card usa `remasking="random"` por defecto, mientras la tabla de parámetros dice `low_confidence`; `block_size` va de 32 a 256 según el archivo. Siempre fijar todos los parámetros explícitos y registrarlos en el manifest.
2. **El "block" de MDLMSampler no es el de BD3LM.** Restringe solo qué posiciones se *comitean*; el modelo sigue atendiendo a todo el canvas, incluidas las máscaras futuras `[fuente: issue #100, respuestas de los autores; mdlm.py:211]`. Con `block_size < max_new_tokens` el decoding es semi-AR.
3. **Posiciones de borde y EOS.** El modelo se entrenó para emitir `<|im_end|>` y luego `<|endoftext|>` hasta el final del largo fijo (padding enmascarable, §5), y el canvas del sampler se inicializa con `<|im_end|>`. `[hipótesis]` Con `low_confidence` es esperable que las posiciones de cola (relleno) tengan confianza alta y se revelen antes que el contenido, distorsionando el orden de revelado y el conteo de "tokens útiles por forward". No lo observamos. Actualización 2026-10-20: sí se observó en una traza con bloque único (n = 1, fp16, top-k): 58 de 64 forwards revelaron `<|endoftext|>` de derecha a izquierda antes que el contenido `[medido: [[2026-10-20-ciro-qwen3-mdlm-gpu-parity]]]`; la causa sigue siendo `[hipótesis]`. Actualización 2026-10-20 (bloques): con `block_size` 32 (receta de `chat.py`) y el mismo NFE el relleno deja de dominar: contenido medio 110.8 tokens contra 10.0 con bloque único, y `<|endoftext|>` 15.2 contra 116.0 `[medido: [[2026-10-20-ciro-qwen3-mdlm-blocks]], sampler oficial, n = 4 prompts, fp16, greedy]`; el harness reproduce al oficial con bloques (12 casos en GPU). `run.py` usa bloque 32 por defecto. Para el análisis por palabra conviene truncar en el primer `<|im_end|>` y medir solo la parte de contenido.
4. **`begin_suppress_tokens` no suprime en el argmax.** Se aplica después de calcular `x0`, solo afecta la confianza (`mdlm.py:187-194`); el mask token todavía puede salir como `x0` (issue #105, abierto). `suppress_tokens` sí lo prohíbe de forma dura (issue #48, respuesta de los autores). `[hipótesis]` Pasar `suppress_tokens=[151669]` es barato y evita que `<|mask|>` sea candidato; no medido.
5. **Padding en batch.** El sampler pasa `attention_mask` con 0 en el padding de cola (`mdlm.py:114-117`), pero en entrenamiento el padding era visible (`NoAttentionMaskWrapper`). Con B>1 y prompts de largo distinto el modelo ve una distribución distinta de la de entrenamiento. `[hipótesis]` Para comparabilidad usar B=1 o prompts del mismo largo.
6. **`right_shift_logits` debe quedar en `False`** para este checkpoint (paper §4.2.2).
7. **Thinking.** Pasar `enable_thinking=False` al template (la model card lo recomienda "para comportamiento estable y reproducible"); sin eso el template de Qwen3 cambia el prompt.
8. **Número de pasos efectivos.** Si `steps` > máscaras del bloque, los pasos con 0 transferencias se saltean (`utils.py:53-69`), por lo que `steps` nominal ≠ NFE.
9. **Posible `DynamicCache` inútil por forward.** `A2DQwen3Model.forward` crea un `DynamicCache` si `use_cache` es truthy y `config.use_cache=true`; el sampler no pasa `use_cache=False`. `[no verificado]` Si en la práctica se instancia, cuesta memoria y tiempo sin beneficio.
10. **Reproducibilidad de benchmarks.** Los issues #88 y #93 (reproducción de Tiny-A2D, evaluación) muestran que el pipeline de evaluación tuvo bugs corregidos en PR #89; #88 reporta diferencia 5-shot vs 0-shot en GSM8K para el BD3LM. Issue #103 (abierto): bug de preprocesamiento de SmolTalk (filas que terminan en `user`) que puede romper el SFT; no sabemos si afectó al checkpoint publicado `[fuente: issues #88, #93, #103]`.
11. **Cifras del paper vs model card no coinciden** (§7).
12. **`tie_word_embeddings`.** Config dice tied, archivo trae ambos tensores. `[no verificado]` Si son idénticos y qué gana al cargar; no descargamos los pesos.

## Relevancia para nuestro proyecto

- **Rol:** proxy "full-diffusion" chico y barato para depurar el harness (loop único con contador de NFE, planners enchufables, trazas de revelado) en la 2060 antes de gastar tiempo de la 4090. Representa a LLaDA/Dream en la mecánica (máscara bidireccional, commit irreversible, canvas de largo fijo con `<|mask|>`), pero no en calidad: 0.6B convertido con SFT solo da respuestas pobres (Tabla 3).
- **Qué podemos observar:** orden de revelado con `histories`; cómo se comporta top-k por confianza respecto de límites de palabra (piezas `Ġincre|í|ble|mente`) usando el marcador `Ġ`; efecto de `block_size` y de EOS/relleno en cola; costo NFE nominal vs real. Todo en inglés al principio y en español a modo de prueba de humo.
- **Limitaciones:** capacidad en español desconocida (datos de SFT sin idioma declarado, `[hipótesis]` mayormente inglés); conclusiones sobre fertility/español hay que confirmarlas en LLaDA/Dream con la 4090; el tokenizer es el mismo que usan [[dream-7b]] y [[fast-dllm-v2]] pero distinto del de [[llada-8b]], así que el patrón de partición de palabras se transfiere a Dream y no a LLaDA; fp16 en Turing no medido contra bf16.
- **Relación con el hermano BD3LM:** mismo backbone, mismos datos, atención block-causal con `block_size=32` y entrenado a longitud 512; resulta mejor en la mayoría de los benchmarks reportados (T3). Útil como contraste (con KV cache por bloque), pero fuera de alcance de la comparación full-diffusion.

## No verificado / preguntas abiertas

- Idioma y composición de los datos de SFT (proporción de español): no reportado; no se contaron.
- Si `lm_head.weight` y `embed_tokens.weight` del safetensors son idénticos y cómo se resuelve el tying al cargar.
- Si `<|mask|>` (id 151669) ocupaba una fila entrenada o de relleno en Qwen3 antes del SFT.
- Settings exactos de decoding usados en la Tabla 3 del paper (el texto leído no los lista; `eval.sh` es la mejor pista).
- Por qué difieren las cifras de la model card y del paper (y MBPP de BD3LM en 6 pts); versión del paper vs revisión del eval.
- Estabilidad numérica en fp16 (2060) vs bf16: no medido.
- VRAM real en 6 GB (todo lo de §8 es estimación).
- Comportamiento de EOS/relleno bajo `low_confidence` en este modelo.
- Compatibilidad de `modeling_qwen3.py` con transformers distinto de 4.57.x y funcionamiento en Windows.
- Contenido de PR #106 (entropy-priority scheduling) y si ya está en `main` (el pin ca17675 sí lo incluye si fue merged; no lo leímos).
- Si el paper tuvo versiones posteriores a v1 (arXiv muestra solo v1 al 2026-10-17, leído desde la página de abstract).
- Lo que importa para decisiones está consolidado en [[open-questions]]; la comparación con los otros modelos, en [[models-comparison]].

## Fuentes

- Paper dLLM: https://arxiv.org/abs/2602.22661 (PDF leído: §2 ec. 2-3, §3.2-3.3, §4.2.2, Tabla 3).
- MDLM: https://arxiv.org/abs/2406.07524 (solo título verificado; objetivo tomado de la ec. 2 del paper dLLM) `[no verificado contra el paper MDLM]`.
- Modelo: https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1 (README, config.json, generation_config.json, tokenizer_config.json, special_tokens_map.json, added_tokens.json, vocab.json, tokenizer.json, modeling_qwen3.py, cabecera de model.safetensors).
- Hermano: https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1 (config.json, modeling_qwen3.py).
- API de revisión: https://huggingface.co/api/models/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1
- Código: https://github.com/ZHZisZZ/dllm @ ca176752fbceec49c6b4777a2c18ae88e4eb10ed: `dllm/core/samplers/{mdlm,base,utils}.py`, `dllm/core/trainers/mdlm.py`, `dllm/core/schedulers/alpha.py`, `dllm/pipelines/a2d/{convert,eval}.py`, `dllm/utils/{models,data}.py`, `examples/a2d/README.md`, `examples/a2d/mdlm/{sft.py,chat.py,eval.sh}`, `pyproject.toml`.
- Issues/PRs: https://github.com/ZHZisZZ/dllm/issues/{45,46,48,76,81,88,91,93,100,103,105} y PR #106.
- W&B report de entrenamiento (enlazado en la model card): no abierto `[no verificado]` (el issue #98 indica que el reporte falta).
