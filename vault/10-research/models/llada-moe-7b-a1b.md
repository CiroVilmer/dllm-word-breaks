---
type: model
id: llada-moe-7b-a1b
status: draft
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [model, dllm, moe, full-diffusion, different-tokenizer]
stage: both
hf_id: ["inclusionAI/LLaDA-MoE-7B-A1B-Instruct", "inclusionAI/LLaDA-MoE-7B-A1B-Base", "inclusionAI/LLaDA-MoE-7B-A1B-Instruct-TD"]
hf_revision: ["783d3467f108d28ac0a78d3e41af16ab05cabd8d", "daccaf1ccbf263a427bc9ac2a23b0b004fb275bf", "b38560399ec5580e2f0bd275ae10cfdaa880be18"]
params_total: "7.36B (7,356,880,896)"
params_active: "1.4B reportado por los autores (paper Tabla 2)"
paradigm: full-diffusion
origin: "from-scratch (MoE, ~20T tokens)"
tokenizer: "propio de Ant Group / inclusionAI, byte-level BPE (no es el de LLaDA-8B ni el de Dream)"
vocab_size: 157184
mask_token_id: 156895
context_length: "4096 de pretraining/SFT; 8192 en config tras Annealing 2 (ver sección 3)"
license: "apache-2.0"
paper: "https://arxiv.org/abs/2509.24389"
code_url: "https://github.com/inclusionAI/dInfer"
verified_against: [paper, code, config, model-card]
related: ["[[planner]]", "[[count-rule]]", "[[grouping-rule]]", "[[fertility]]", "[[nfe]]", "[[ref-dllm-resumen]]", "[[ref-extension-fastdllm]]", "[[open-questions]]", "[[llada-8b]]", "[[fast-dllm-v1]]", "[[models-comparison]]", "[[ADR-0008-model-set]]"]
---

# LLaDA-MoE-7B-A1B

## Resumen

LLaDA-MoE es un masked diffusion LM con Mixture-of-Experts (64 expertos, 8 activos por token, 16 capas), entrenado desde cero con unos 20T tokens. Sus autores reportan 1.4B parámetros activos de 7B totales. `[fuente: paper Abstract, Tabla 2]`

Para nosotros es el modelo del "tokenizer distinto": usa su propio BPE byte-level de 157k tokens, no el de LLaDA-8B ni el de Dream, así que la fertility en español y la forma de marcar el inicio de palabra no se pueden heredar de los otros modelos del set. Además es el único del set con una ruta de inferencia rápida oficial (dInfer) que ya trae decodificación por umbral y cache dual, pero esa ruta exige vLLM y una GPU grande. No hay ninguna ruta viable sin cuantizar en 6 GB (sección 8).

El paper no reporta el idioma de los datos de pretraining ni ningún benchmark en español. `[fuente: paper §3.1, §4]`

## Identidad y versiones

| Variante | HF id | SHA (API de HF, 2026-10-17) | Qué es |
|----------|-------|-----------------------------|--------|
| Instruct | `inclusionAI/LLaDA-MoE-7B-A1B-Instruct` | `783d3467f108d28ac0a78d3e41af16ab05cabd8d` | Pretrain + SFT. Es la que usaría el proyecto por defecto. |
| Base | `inclusionAI/LLaDA-MoE-7B-A1B-Base` | `daccaf1ccbf263a427bc9ac2a23b0b004fb275bf` | Solo pretrain + annealing. |
| Instruct-TD | `inclusionAI/LLaDA-MoE-7B-A1B-Instruct-TD` | `b38560399ec5580e2f0bd275ae10cfdaa880be18` | Instruct con Trajectory Distillation, "decodifica varios tokens por forward". |

- Las tres variantes tienen `config.json`, `modeling_lladamoe.py` y `special_tokens_map.json` byte a byte iguales; todas pesan 7,356,880,896 parámetros en BF16 (3 shards safetensors, 14.71 GB). `[fuente: HF API `safetensors`, diff de archivos hecho al escribir esta nota]`
- La licencia es Apache-2.0 en HF y en dInfer. `[fuente: model card, repo dInfer]`
- Trajectory Distillation (TD) está descrita en el paper de dInfer, Apéndice C.1: fine-tuning que entrena transiciones de varios pasos sobre trayectorias "doradas" (filtradas con un verificador, ejemplo de 200k problemas de matemática). `[fuente: dInfer arXiv:2510.08666v3, App. C.1]` `[hipótesis]` Un modelo que aprendió a "saltar" pasos probablemente tiene una confianza distinta (calibración) que Instruct; si es así, los planners no serían comparables entre Instruct y TD. No lo verificamos.
- El README de las tres variantes es el mismo texto. `[fuente: diff de READMEs]` El README de Instruct-TD no da instrucciones de decodificación propias.
- Los pesos cambiaron desde que se escribieron los issues de dInfer (el issue #4 cita el commit `c9b8483` de Instruct, distinto del SHA actual), por lo que conviene fijar el SHA en cada run. `[fuente: dInfer issue #4, HF API]`
- Paper: Zhu et al., "LLaDA-MoE: A Sparse MoE Diffusion Language Model", arXiv:2509.24389v1, 29 sep 2025 (única versión). Equipo de Renmin University of China y Ant Group. `[fuente: arxiv.org/abs/2509.24389, PDF]`

## Arquitectura

Valores de `config.json` (idénticos en las tres variantes) salvo indicación.

| Campo | Valor | Fuente |
|-------|-------|--------|
| Capas | 16 | config `num_hidden_layers` |
| Hidden size | 2048 | config `hidden_size` |
| Heads de atención / KV heads | 16 / 16 (sin GQA) | config |
| Head dim | 128 (2048/16) | derivado del config, `[hipótesis]` solo aritmética |
| Intermedio dense | 8192, no se usa: `moe_layer_freq` = 1 en las 16 capas | config `dense_intermediate_size`, `moe_layer_freq` |
| Expertos | 64, top-8 por token | config `num_experts`, `num_experts_per_tok` |
| Tamaño de cada experto | 1024 (SwiGLU: gate, up, down) | config `expert_intermediate_size` |
| Experto compartido | no (`shared_expert_intermediate_size: null`) | config |
| Router | softmax sobre 64 logits, top-k de las probabilidades, sin renormalizar | `modeling_lladamoe.py:LLaDAMoESparseMoeBlock.forward` (`norm_topk_prob = False` fijo en el código; el config dice `null`) |
| Aux loss | `router_aux_loss_coef` 0.01 | config |
| Normalización | RMSNorm, eps 1e-5, más QK-layernorm (`qk_layernorm: true`) | config; paper §3.1 |
| Activación | SiLU (SwiGLU) | config `hidden_act` |
| Posiciones | RoPE, `rope_theta` 50000, `rope_scaling: null`, `partial_rotary_factor` 1 | config |
| `max_position_embeddings` | 8192 | config |
| Embeddings atados | no (`tie_word_embeddings: false`; `lm_head.weight` y `embed_tokens.weight` separados en el índice) | config, `model.safetensors.index.json` |
| Vocab | 157184 | config |
| dtype publicado | bfloat16 | config `torch_dtype`, HF API |
| `use_cache` | `false` | config |

Atención: es bidireccional (sin máscara causal), full-diffusion. En el código de HF la máscara se pone en `None` a mano en tres sitios (`LLaDAMoEAttention.forward` línea ~404, `LLaDAMoESdpaAttention.forward` línea ~629-631 con `is_causal = False`, `LLaDAMoEDecoderLayer.forward` línea ~770-772) y `LLaDAMoEModel.forward` emite el aviso de que el `attention_mask` pasado queda ignorado. `[fuente: modeling_lladamoe.py]` Consecuencias: no hay soporte de padding (un batch con prompts de distinto largo no se enmascara), y `use_cache=True` o `past_key_values` disparan un `assert` (línea ~948). `[fuente: modeling_lladamoe.py:LLaDAMoEModel.forward]`

Conteo de parámetros:
- 7.36B totales: reproducimos la cifra sumando 64 expertos x 3 matrices x 2048 x 1024 x 16 capas (6.44B), atención 16 x 4 x 2048² (0.27B) y 2 x 157184 x 2048 embeddings/lm_head (0.64B). `[hipótesis]` Es aritmética nuestra desde el config; coincide con el total de HF.
- Activos: 8 expertos por capa dan 0.81B, más 0.27B de atención y 0.32B de `lm_head`, unos 1.4B, igual que la cifra reportada. `[hipótesis]` Aritmética propia, no del paper. Observación útil: el `lm_head` (vocab 157k) es un 23% del cómputo activo por posición, así que calcular logits para toda la secuencia no es barato.
- El README de HF dice "7.03B non-embedding", cifra que cuadra solo si se excluye el embedding de entrada y se deja el `lm_head`; el paper (Tabla 2) dice "Non-embedding 7B". `[fuente: model card; paper Tabla 2 p.5]`

Diferencias con un transformer AR estándar: atención bidireccional con RoPE, el FFN es un MoE con router por token (y en diffusion cada posición enmascarada ocupa un token del router), y el modelo predice todas las posiciones a la vez. `[fuente: paper §3.1]`

Discrepancia a tener presente: el README de HF dice "Context Length: 4,096" y el config dice 8192; el paper explica que el pretraining fue a 4k, que Annealing 2 subió a 8k (con `rope_base` 10,000 a 50,000), y que el SFT se limitó a 4k. `[fuente: model card; config; paper §3.1 y §3.2 p.6]`

## Tokenizer

- Familia: BPE byte-level, `tokenizer.json` con 156,891 entradas de vocab y 156,635 merges, más 262 tokens añadidos (`added_tokens`), `PreTrainedTokenizerFast`. Normalizador NFC. `[fuente: tokenizer.json, tokenizer_config.json]`
- No es el tokenizer de LLaDA-8B (otros ids: en dInfer los defaults de `mask_id=126336` y `eos_id=126081` son los de LLaDA-8B, y los tests de LLaDA-MoE pasan `mask_id=156895, eos_id=156892`) ni el de Dream. `[fuente: dInfer `parallel_strategy.py:ParallelDecoder`, `tests/test_llada_moe.py` línea 59]` Ningún otro modelo del set lo comparte: el tamaño del vocabulario es distinto (157184 filas, frente a 126464 en [[llada-8b]] y 151936 / 152064 en la familia Qwen; ver [[models-comparison]]). `[fuente: config.json de cada modelo]`
- Pre-tokenizer: un `Split` por regex (estilo GPT-4/Qwen: `'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+`) seguido de `ByteLevel(add_prefix_space=False, use_regex=False)`. Los dígitos van de a uno (`\p{N}`). `[fuente: tokenizer.json]`
- Tokens especiales: `<|startoftext|>` 156891 (bos; `add_bos_token: false`), `<|endoftext|>` 156892 (eos y pad a la vez), `[CLS]` 156893, `[gMASK]` 156894, `<|mask|>` 156895 (token de máscara, `special_tokens_map.json`), `<tool_call>` y compañía 156896-156899, `<|role_end|>` 156900, `<role>` 157151, `</role>` 157152, y tokens `<|reserved_token_N|>` entre medio. El mayor id del tokenizer es 157152; los ids 157153-157183 existen en el embedding (vocab 157184) pero no en el tokenizer. `[fuente: tokenizer.json, special_tokens_map.json, config]`
- Marcador de inicio de palabra: el prefijo byte-level `Ġ` (U+0120, el espacio previo) pegado al token, no `▁`. En el vocab existe `Ġel`=1415, `Ġde`=473 y no existe `▁el`. `[fuente: tokenizer.json, consultado con la librería `tokenizers` 0.22.2]`
- Pero el `Ġ` no marca todos los inicios de palabra. Por el regex, el prefijo opcional de un token puede ser cualquier carácter que no sea letra, dígito ni salto de línea, y `add_prefix_space=False`. Observado codificando `tokenizer.json` (frases sueltas, n pequeño, solo para ilustrar la regla, no es una medición del proyecto):
  - `El río, ¿no?` da `El`, `Ġrío`, `,`, `Ġ¿`, `no`, `?` (la primera palabra de la cadena no lleva `Ġ`; `¿` absorbe el espacio y la palabra siguiente `no` queda sin marcador).
  - `(hola)\nmundo` da `(h`, `ola`, `)`, `Ċ`, `m`, `undo` (la pieza inicial absorbe el paréntesis; tras `\n` no hay `Ġ`).
  - `¿Cómo estás?` da `¿Cómo`, `Ġestás`, `?` (el `¿` se funde con la palabra).
  - Conclusión `[hipótesis]` derivada de esos ejemplos: detectar inicios de palabra con "empieza con `Ġ`" falla tras puntuación inicial, tras `\n` y en la primera palabra; para un grouping rule por palabra hace falta un criterio propio (por ejemplo, reconstruir el texto y segmentar con un regex) y validarlo.
- Fragmentación en español, ejemplos con el mismo tokenizer: `El gobierno increíblemente inmediatamente comunicación` da `El`, `Ġgo`, `b`, `ierno`, `Ġincreíble`, `mente`, `Ġin`, `med`, `iat`, `amente`, `Ġcomunic`, `ación`; `hola mundo` da `Ġh`, `ola`, `Ġmundo`. Palabras frecuentes como `estás`, `niños` salen en una pieza. `[fuente: tokenizer.json, ejecutado al escribir la nota]` No hay fertility medida: la medición pertenece a [[fertility]] y al experimento del proyecto.
- Plantilla de chat (`chat_template` en `tokenizer_config.json`): `<role>SYSTEM</role>...detailed thinking off<|role_end|>`, `<role>HUMAN</role>...<|role_end|>`, y `<role>ASSISTANT</role>` al agregar el generation prompt. `thinking_option` está fijo en `'off'`. `[fuente: tokenizer_config.json]`

## Entrenamiento

Todo "reportado por los autores" salvo aclaración.

- Pipeline (paper §3.1 pp.3-4, Figura 3): Pretrain Stage 1, 10T tokens desde cero, "large mixed text corpus"; Pretrain Stage 2, otros 10T "resampled from the same underlying corpus" con más peso de matemática y código; Annealing Stage 1, 500B tokens de texto de alta calidad desde el mejor checkpoint de Stage 2; Annealing Stage 2, 500B tokens, RoPE base 10,000 a 50,000 y contexto 4k a 8k; SFT sobre pares pregunta-respuesta curados. `[fuente: paper §3.1 pp.3-4]`
- Composición de los datos, idiomas, parte de español o multilingüe: no reportado. El paper nunca menciona idiomas del corpus. Los benchmarks sí incluyen chino (CEval, CMMLU), lo que sugiere datos en chino, pero eso es una inferencia nuestra. `[hipótesis]` `[fuente: paper Tablas 1 y 3]`
- Compute reportado (GPU-horas, hardware de entrenamiento): no reportado.
- Objetivo de pretraining (Eq. 2, p.5), con `t ~ U[0,1]`, cada posición enmascarada de forma independiente con probabilidad `t` (Eq. 1):

$$\mathcal{L}_{\text{Pretrain}}(\theta) = -\mathbb{E}_{y\sim p_{\text{data}}}\,\mathbb{E}_{t\sim U[0,1]}\,\mathbb{E}_{y_t\sim q(y_t\mid t,y)}\left[\frac{1}{t}\sum_{i=1}^{L}\mathbf{1}[y_t^i=\mathbf{M}]\,\log p_\theta(y^i\mid y_t)\right]$$

- SFT (Eq. 5, p.5): igual pero el ruido se aplica solo a la respuesta `y` y el prompt `x` queda limpio:

$$\mathcal{L}_{\text{SFT}}(\theta) = -\mathbb{E}_{(x,y)}\,\mathbb{E}_{t}\,\mathbb{E}_{y_t}\left[\frac{1}{t}\sum_{i=1}^{|y|}\mathbf{1}[y_t^i=\mathbf{M}]\,\log p_\theta(y^i\mid x,y_t)\right]$$

- Longitud: pretraining a 4k fijo; en el 1% de los pasos se muestrea una longitud en [8, 4096] (variable-length training) para reducir el desajuste train-test. `[fuente: paper §3.2 p.5]`
- Regularización del router (Eq. 3-4, p.5): load balancing con peso 0.01 y z-loss con peso 0.001, ambos reportados. El config trae `router_aux_loss_coef: 0.01`. `[fuente: paper §3.2 p.5; config]`
- Padding con EOS en SFT: las respuestas más cortas se rellenan con `|EOS|` hasta el máximo del batch, y esos EOS se enmascaran y entran en la pérdida. Los autores limitan el SFT a 4k porque rellenar hasta 8k "puede hacer que el modelo genere demasiados EOS". `[fuente: paper §3.2 p.6]`

## Inferencia y decodificación

### Función de generación oficial (ruta transformers)

- El repo de HF no trae ninguna función `generate`: el único código de decodificación oficial en HF es el snippet del README (`generate(model, prompt, steps=128, gen_length=128, block_length=128, temperature=0., cfg_scale=0., remasking='low_confidence', mask_id=156895)`), copia del `generate` de LLaDA-8B con otro `mask_id`. No es un método del modelo. `[fuente: model card README; ausencia de `generate` en `modeling_lladamoe.py`]`
- El ejemplo del README lo llama con `steps=128, gen_length=128, block_length=32, temperature=0., cfg_scale=0., remasking='low_confidence'`. El paper evalúa con generation length 1024 y block length 64 (pasos no reportados). `[fuente: model card; paper §4 p.7]`
- Mecánica (snippet): se arma `x` con el prompt y `gen_length` máscaras, se divide en `num_blocks = gen_length // block_length`, `steps` por bloque = `steps // num_blocks`. En cada paso: un `model(x)` completo, `x0 = argmax(logits + gumbel)`, confianza `x0_p` = prob softmax del token elegido (`remasking='low_confidence'`) o aleatoria, `x0_p[:, prompt_len + (num_block+1)*block_length:] = -inf`, y se revelan los top-k.
- `num_transfer_tokens` sale de `get_num_transfer_tokens(mask_index, steps)`: reparto uniforme (`mask_num // steps`, el resto en los primeros pasos). `[fuente: model card README]`

Mapeo a nuestro vocabulario de dos ejes `[hipótesis]`: count rule `top-k` con k fijo por paso (= tokens del bloque / pasos del bloque, con resto), grouping rule `co-reveal` (cada posición se trata por separado, sin conocimiento de palabras). Es la correspondencia de [[ref-extension-fastdllm]] / [[glossary]] para LLaDA, no verificada contra este código más que por la lectura del snippet.

### Dónde se engancha un planner propio (ruta transformers)

En el snippet del README: el bucle `for j in range(confidence.shape[0]): _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i]); transfer_index[j, select_index] = True`, justo después de `confidence = torch.where(mask_index, x0_p, -np.inf)`. Las variables de entrada: `x0` (predicción argmax por posición), `x0_p`/`confidence` (confianza, `-inf` fuera de las máscaras y fuera del bloque actual) y `x`. Un planner devuelve `transfer_index` (bool). `[fuente: model card README]`

Conteo de NFE en esta ruta: un `model(x)` por paso interno, `steps` en total; con `cfg_scale > 0` hay dos secuencias en el mismo forward (no se duplican forwards, sí el cómputo). `[fuente: model card README]` Nuestro arnés debe contar NFE en su propio loop, no por fórmula (AGENTS.md).

### Ruta rápida: dInfer

- dInfer (`github.com/inclusionAI/dInfer`, Apache-2.0, rama `master`, HEAD leído `1ffeb961cd258bede74fcf5ca8a416ae6d57b18f`, paper arXiv:2510.08666v3) es el camino oficial rápido; el modelo de HF debe convertirse antes con `python -m tools.transfer --input ... --output ...-fused` (expertos en formato FusedMoE). `[fuente: dInfer README, tools/transfer.py]`
- Decodificación por umbral al estilo Fast-dLLM: `ThresholdParallelDecoder(temperature, threshold, mask_id=126336, eos_id=126081, use_float64=False)` en `python/dinfer/decoding/parallel_strategy.py`. El paper de dInfer lo cita como "Threshold decoding (from Fast-dLLM)". Regla: `actual_threshold = (max(confidence) - 1e-5).clamp(-1000, threshold)`; se revelan todas las posiciones enmascaradas con `confidence >= actual_threshold`, o sea las que superan el umbral y, si ninguna lo supera, solo la más confiable. `[fuente: parallel_strategy.py:get_transfer_index_threshold; dInfer arXiv §2.2]` Mapeo `[hipótesis]`: count rule `threshold` x grouping rule `co-reveal`.
- Otros decoders en el mismo archivo: `FixedParallelDecoder` (top-k con pasos fijos por bloque), `CreditThresholdParallelDecoder` y `HierarchyDecoder` (propios de dInfer, no son Fast-dLLM). `[fuente: parallel_strategy.py; dInfer arXiv §2.2]`
- Cache: `KVCacheFactory('prefix' | 'dual')`, `BlockIteratorFactory`, y `VicinityCacheDiffusionLLM` (refresh de vecindad, propio de dInfer). El README de LLaDA-MoE usa `ThresholdParallelDecoder(0, threshold=0.9)` + `BlockWiseDiffusionLLM(..., cache_factory=KVCacheFactory('dual'))`. El benchmark de ejemplo para LLaDA-MoE usa `--gen_len 1024 --block_length 64 --threshold 0.8 --cache dual`. `[fuente: dInfer README; model card]`
- Además existe una implementación de Fast-dLLM propiamente dicha dentro de dInfer (`generate_fastdllm.py`, `modeling_llada_fastdllm.py`) y el paper de dInfer compara contra Fast-dLLM sobre LLaDA-MoE (TPF 2.82, TPS 63.61 de Fast-dLLM en su Tabla 1). `[fuente: dInfer repo, dInfer arXiv Tabla 1]` No encontré soporte de LLaDA-MoE en el repo `NVlabs/Fast-dLLM` (búsqueda de código sin resultados al escribir la nota; no verificado exhaustivamente).
- Hook de un planner en dInfer: subclase de `ParallelDecoder` que sobrescribe `decode(self, logits, block_start, block_end, x, iter_threshold=None)`; recibe los logits del bloque y escribe en `x[:, block_start:block_end]`. La selección está en `get_transfer_index_threshold` (devuelve `x0, transfer_index`). `[fuente: parallel_strategy.py]`
- NFE en dInfer: `BlockWiseDiffusionLLM.num_forwards` suma un forward por llamada a `BaseDiffusionIteration.forward`, y con cache suma también el forward completo de refresco de bloque (`self.num_forwards += 1` en ambos). `[fuente: generate_uniform.py:BaseDiffusionIteration.forward]` Cuidado, `[hipótesis]` por lectura de código sin correr: (1) forwards completos y parciales (bloque solo con dual cache) cuentan igual aunque cuesten distinto, así que hace falta ponderar por costo (AGENTS.md); (2) `BlockRunner.decode` desenrolla hasta `maximum_unroll=4` iteraciones sin chequear si el bloque ya terminó dentro del desenrollado (`unroll_k = max(min(masks // expected_tpf, maximum_unroll), 1)`), de modo que puede contar forwards que ya no revelan nada.

### Qué cambia con el TD

`LLaDA-MoE-7B-A1B-Instruct-TD` usa los mismos pesos en tamaño, config y código. Se espera (no verificado) que cambie la distribución de confianza y por tanto qué hace cada planner. No lo usaría como baseline de comparación de planners.

## Claims del paper

Todo "reportado por los autores", sin reproducir. Idioma de los benchmarks: inglés, más chino (CEval, CMMLU); no hay ningún benchmark en español ni multilingüe más allá de eso. `[fuente: paper Tablas 1 y 3 pp.4 y 6]`

- Evaluación generativa: semi-autoregressive sampling con generation length 1024 y block length 64; para los MDM con resultados publicados citan los números originales. `[fuente: paper §4 p.7]`
- Instruct, Tabla 3 (p.6), fila Avg: LLaDA-MoE-7B-A1B-Instruct 53.12, LLaDA-8B-Instruct 42.65, LLaDA-1.5 45.56, Dream-v0-Instruct-7B 46.51, Qwen2.5-3B-Instruct 53.51 (AR). Ejemplos del Instruct: GSM8K 82.41, MATH 58.68, HumanEval 61.59, MBPP 70.02, MMLU 67.18. `[fuente: paper Tabla 3]`
- Base, Tabla 1 (p.4), promedio: LLaDA-MoE-Base 46.94, LLaDA-8B-Base 43.53, Dream-v0-Base-7B 46.66, Qwen2.5-3B-Base 50.34. `[fuente: paper Tabla 1]`
- Velocidad de dInfer sobre LLaDA-MoE (paper de dInfer, no de LLaDA-MoE): más de 1,100 tokens por segundo en HumanEval y más de 800 de promedio en seis benchmarks con batch 1 y 8x H800; 10x frente a Fast-dLLM a performance similar; 2-3x frente a Qwen2.5-3B en vLLM (Tabla 1: 680.71 vs 63.61 TPS promedio con cache, 53.96 vs 53.52 de accuracy). Generation length 1024, block 64, PyTorch 2.9.0.dev y vLLM 0.10.1. `[fuente: dInfer arXiv Abstract, §4.1, §4.2, Tabla 1]`
- El paper de LLaDA-MoE no reporta ninguna medición de velocidad, NFE ni VRAM. `[fuente: paper completo]`

## Requisitos y VRAM

Versiones y dependencias:
- HF: `trust_remote_code=True` obligatorio (`auto_map` apunta a `configuration_lladamoe.LLaDAConfig` y `modeling_lladamoe.LLaDAMoEModelLM`; el `model_type` del config es `"llada"`, el mismo nombre que LLaDA-8B). `config.json` registra `transformers_version: 4.53.2`; no hay pin explícito de torch ni transformers en el model card. El modelo importa `is_flash_attn_greater_or_equal_2_10` y `transformers.modeling_rope_utils`, símbolos que han cambiado entre versiones de transformers; compatibilidad con transformers más nuevos: no verificado. `[fuente: config.json, modeling_lladamoe.py líneas 1-42]`
- flash-attn: no es requisito; hay clases `eager`, `sdpa` y `flash_attention_2` y las tres fuerzan atención completa. `[fuente: modeling_lladamoe.py]`
- dInfer: la ruta de LLaDA-MoE importa `vllm` (`FusedMoE`, `fused_moe`, `vllm.distributed`) en `modeling_fused_olmoe.py`, y los tests la usan con vLLM; el README pide `vllm==0.10.2` (comentado en `setup.py`, el paper usó 0.10.1) y `setup.py` declara `ext_modules`. `[fuente: modeling_fused_olmoe.py líneas 46-68; README; setup.py]` Windows: `[hipótesis, no verificado]` vLLM no ofrece soporte nativo en Windows, por lo que dInfer/LLaDA-MoE probablemente exige Linux o WSL2 con CUDA.
- dtype: pesos en bf16. En Turing (RTX 2060) no hay bf16 nativo, así que sería fp16 `[hipótesis]`; no sabemos si fp16 es estable con este modelo (rango de activaciones, logits de 157k clases); no reportado por los autores.

VRAM, todas las cifras `[hipótesis]` salvo el tamaño de pesos:
- Pesos: 7,356,880,896 parámetros x 2 bytes = 14.71 GB (13.7 GiB). `[fuente: HF API `total_size` 14713761792]`
- Logits: `vocab x L x 4` bytes en fp32 = 628,736 bytes por posición. Para L = 256: 161 MB; L = 1024: 644 MB; L = 1152 (prompt de 128 + 1024 generados): 724 MB. El snippet del README calcula `softmax(logits)` completo en fp32 (otra copia), y `add_gumbel_noise` pasa a float64 si `temperature > 0` (el doble). dInfer con `use_float64=True` (como en sus tests) también duplica. Con `temperature = 0` el ruido no se aplica.
- KV cache de dInfer: 131,072 bytes por token en bf16 (16 capas x 2 x 2048 x 2 bytes), unos 150 MB para L = 1152.

| GPU | ¿Entra bf16 sin cuantizar? | Estimación |
|-----|----------------------------|------------|
| 24 GB (RTX 4090) | Sí | 14.7 GB de pesos + ~1 a 2 GB de logits/activaciones a L ~1150 deja holgura. Es la única placa del equipo donde corre sin trucos. |
| 12 GB | No | Los pesos (14.7 GB) no entran. |
| 6 GB (RTX 2060) | No | Faltan 8.7 GB. |

¿Hay una ruta viable en 6 GB? Ninguna que preserve la comparación de planners:
- Cuantizar (GGUF vía llama.cpp, que tiene arquitectura `llada-moe`, o bitsandbytes) cambia las distribuciones de confianza y por tanto los planners; la regla del proyecto es comparar solo en bf16/fp16 sin cuantizar. Con GGUF Q4 cabría en 6 GB `[hipótesis, 7.36B x ~4.5 bits ≈ 4.1 GB]`. Sirve a lo sumo para probar el arnés (plumbing), no para resultados. `llama-diffusion-cli` de llama.cpp trae sus propios algoritmos (`--diffusion-algorithm` 0 a 4, `--diffusion-block-length`); si LLaDA-MoE usa la misma ruta, es no verificado, y un issue de usuario reporta un error de logits con un GGUF Q4_K_M. `[fuente: llama.cpp `examples/diffusion/README.md`, `src/models/llada-moe.cpp`; issue #17249 de llama.cpp]`
- Offload de expertos a CPU con `device_map`/accelerate: en teoría posible para depurar. `[hipótesis]` En un forward con L de cientos de tokens, cada capa probablemente activa casi todos los 64 expertos (los 8 por token cubren muchos), así que habría que mover del orden de los 13 GB de expertos por forward por PCIe, del orden de un segundo o más por forward, y el código de HF recorre los 64 expertos en un loop de Python por capa. Sin medir. No lo recomiendo para benchmarks.
- Opción práctica `[hipótesis]`: desarrollar y probar la lógica del planner en un modelo chico (otro del set) y correr LLaDA-MoE solo en la 4090.

## Trampas de implementación

- Defaults de dInfer: `ThresholdParallelDecoder` y `HierarchyDecoder` traen `mask_id=126336, eos_id=126081` (ids de LLaDA-8B). El snippet de inicio del README de dInfer lo crea como `ThresholdParallelDecoder(0, threshold=0.9)` sin pasar ids, y los tests de LLaDA-MoE sí pasan `mask_id=156895, eos_id=156892`. `[hipótesis]` Con los defaults el decoder compararía contra un id de máscara que no existe en este vocab (no lo corrimos). `[fuente: parallel_strategy.py; dInfer README; tests/test_llada_moe.py]`
- El `attention_mask` se ignora en HF: sin padding en batch, prompts de distinto largo no son comparables en un batch con left o right padding. Trabajar con batch 1 o secuencias de igual largo. `[fuente: modeling_lladamoe.py:LLaDAMoEModel.forward]`
- No hay KV cache en la ruta de HF (assert). `[fuente: modeling_lladamoe.py línea ~948]`
- MoE en HF: loop de Python sobre los 64 expertos por capa (`for expert_idx in range(self.num_experts)` en `LLaDAMoESparseMoeBlock.forward`), sin kernel fusionado; la velocidad `[hipótesis]` será muy inferior a dInfer. El README de HF lo reconoce: "No Speedup: transformers".
- `norm_topk_prob` está fijo en `False` en el código aunque el config dice `null`; los pesos de los 8 expertos suman menos de 1. `[fuente: modeling_lladamoe.py línea 663; config]`
- Predicción del token `<|mask|>`: el snippet del README no prohíbe que `argmax` devuelva el id de máscara; dInfer sí (`rm_mask=True` en `get_transfer_index_threshold`). Hay que decidir y documentar cuál se usa. `[fuente: README; parallel_strategy.py]`
- EOS: el SFT rellena con EOS y los incluye en la pérdida (paper §3.2 p.6), así que el modelo genera muchos `<|endoftext|>` al final; el pad y el eos son el mismo token (156892). dInfer corta con `early_stop` y rellena con EOS después del primer EOS de un bloque. Al medir NFE y calidad hay que decidir qué hacer con la cola de EOS (recortar al primer EOS). `[fuente: paper §3.2; generate_uniform.py:BlockRunner.decode]`
- Rutas de modelo: el model card habla de `AutoModel`, el README de dInfer de `dinfer.model.AutoModelForCausalLM`, y un usuario (issue #37 de dInfer, abierto) reporta ImportError con `AutoModelForCausalLM`; el issue #4 (cerrado) muestra que cargar el modelo fusionado con `LLaDAModelLM` en vez del loader de MoE falla. Cargar con `LLaDAMoeModelLM`/`FusedOlmoeForCausalLM`. `[fuente: dInfer issues #4, #37; README]`
- Issues de dInfer abiertos relevantes a la reproducción: #8 ("How to reproduce 1000 TPS"), #38 (omitir captura de CUDA graph). #9, #15 y #22 (batch > 1, gsm8k_llada_moe, CUBLAS) están cerrados. Solo leí títulos y tres cuerpos. `[fuente: dInfer issues]`
- Discusiones en HF: solo 2 (library tag y mejora del model card), ninguna técnica. `[fuente: HF discussions API]`
- Cuidado con la comparación de números: los TPS de dInfer son con vLLM, fusión de MoE, TP/EP en 8 GPUs y `torch.compile`; no son comparables con el loop de HF. `[fuente: dInfer arXiv §3, §4.1]`

## Relevancia para nuestro proyecto

- Rol en el set: modelo con tokenizer distinto y arquitectura MoE, para ver si un efecto de grouping por palabra aparece más allá de la familia LLaDA-8B y Dream. Es el único candidato del set cuyos tokens salen de un BPE propio de 157k; los efectos de fertility en español son una pregunta separada de la del planner (ver [[fertility]]). `[hipótesis]`
- Qué podríamos observar: qué piezas de una palabra española se revelan juntas con un `top-k` y con un `threshold`, y con qué confianza, usando los hooks de la sección 6. Para agrupar por palabra hay que resolver el inicio de palabra (sección 4) y el hecho de que, en una posición todavía enmascarada, solo se conoce la predicción `x0` y no el token final. `[hipótesis]`
- Relación proxy chico-grande: no hay una versión pequeña de esta familia en el set, y no es obvio qué modelo la sustituye en dev; con 6 GB el proxy no es posible (sección 8). Los efectos de MoE (routing por token) sobre la correlación entre piezas de una palabra son desconocidos. `[hipótesis]`
- Limitaciones: capacidad en español no reportada ni medida; el modelo fue evaluado en inglés y chino; MoE con 8 expertos activos hace que el costo por forward dependa poco de cuántas posiciones se revelan, por lo que NFE sigue siendo la unidad útil, aunque el costo real de un forward con cache dual o completo es distinto `[hipótesis]`.
- Los números de velocidad de dInfer no se pueden usar como resultados nuestros hasta reproducirlos.
- Esta nota nadie la revisó todavía; las inferencias y aritmética propia están marcadas `[hipótesis]` y no deben alimentar decisiones ni el paper sin revisión humana.

## No verificado / preguntas abiertas

- Idiomas y proporciones del corpus de pretraining y SFT (en particular español): no reportado; ¿hay una tabla de datos en el apéndice de otro documento de Ant Group? No lo encontré.
- Compute de entrenamiento y número de pasos de decodificación usados en las evaluaciones del paper: no reportado (solo length 1024, block 64).
- Si el tokenizer es compartido con otros modelos de inclusionAI (LLaDA2.0): no verificado. Con los del set: no (tamaño de vocabulario distinto).
- Si `modeling_lladamoe.py` carga sin cambios con la versión de transformers que fije el proyecto (el config registra 4.53.2): no probado; no se instaló ni se descargó ningún peso.
- Si dInfer + vLLM corren en Windows/WSL2 con una RTX 2060 y si el fp16 es estable con este modelo: no probado.
- Si el soporte de LLaDA-MoE en `llama-diffusion-cli` existe de punta a punta (arquitectura `llada-moe` sí está en llama.cpp; el CLI no lo verifiqué): no verificado.
- Calibración de la confianza de Instruct vs TD (¿cambia la distribución?): hipótesis sin probar.
- Cómo cuenta exactamente `num_forwards` de dInfer con desenrollado y dual cache (sección 6): leído, no ejecutado.
- Candidato para [[open-questions]]: ¿conviene usar la ruta de dInfer (necesita vLLM) o escribir el loop propio sobre HF (sin cache, lento) para el benchmark en la 4090? Cada opción cambia qué NFE se puede contar.

## Fuentes

- Paper LLaDA-MoE: https://arxiv.org/abs/2509.24389 (PDF https://arxiv.org/pdf/2509.24389, v1)
- Paper dInfer: https://arxiv.org/abs/2510.08666 (v3, 22 oct 2025)
- HF Instruct: https://huggingface.co/inclusionAI/LLaDA-MoE-7B-A1B-Instruct (`config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `modeling_lladamoe.py`, `configuration_lladamoe.py`, `model.safetensors.index.json`, README), API https://huggingface.co/api/models/inclusionAI/LLaDA-MoE-7B-A1B-Instruct
- HF Base: https://huggingface.co/inclusionAI/LLaDA-MoE-7B-A1B-Base
- HF Instruct-TD: https://huggingface.co/inclusionAI/LLaDA-MoE-7B-A1B-Instruct-TD
- dInfer: https://github.com/inclusionAI/dInfer (`python/dinfer/decoding/parallel_strategy.py`, `generate_uniform.py`, `python/dinfer/model/modeling_fused_olmoe.py`, `tools/transfer.py`, `tests/test_llada_moe.py`, `setup.py`, README, issues #4, #8, #9, #15, #37)
- llama.cpp: https://github.com/ggml-org/llama.cpp (`examples/diffusion/README.md`, `src/models/llada-moe.cpp`, issue #17249)
- Relacionado: [[ref-dllm-resumen]], [[ref-extension-fastdllm]]
