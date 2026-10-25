---
type: model
id: llada-8b
status: draft
created: 2026-10-17
updated: 2026-10-25
author: ciro
written_by: claude-code
tags: [model, dllm, llada, full-diffusion]
stage: both
hf_id: ["GSAI-ML/LLaDA-8B-Instruct", "GSAI-ML/LLaDA-8B-Base"]
hf_revision: ["08b83a6feb34df1a6011b80c3c00c7563e963b07", "0f2787f2d87eac5eed8a087d5ecd24277e6255b2"]
params_total: "8.02B (8,015,581,184 en safetensors, todo BF16)"
params_active: "8.02B (denso)"
paradigm: full-diffusion
origin: "from-scratch (no convertido de un modelo AR)"
tokenizer: "propio de LLaDA: byte-level BPE (pre-tokenizer estilo Llama-3 + ByteLevel), entrenado sobre sus datos"
vocab_size: 126464
mask_token_id: 126336
context_length: 4096
license: "MIT"
paper: "https://arxiv.org/abs/2502.09992"
code_url: "https://github.com/ML-GSAI/LLaDA"
verified_against: [paper, code, config, model-card]
related: ["[[planner]]", "[[count-rule]]", "[[grouping-rule]]", "[[nfe]]", "[[fertility]]", "[[ref-dllm-resumen]]", "[[fast-dllm-v1]]", "[[fast-dllm-v2]]", "[[dream-7b]]", "[[llada-moe-7b-a1b]]", "[[models-comparison]]", "[[open-questions]]"]
---

# LLaDA-8B (Base e Instruct)

## Resumen

LLaDA es un masked diffusion model de 8B entrenado desde cero, con atención bidireccional completa (sin máscara causal, MHA). Se entrena con una pérdida de cross-entropy sobre posiciones enmascaradas ponderada por 1/t, que acota por arriba el NLL. [fuente: paper §2.1 p.3, §2.2 p.4] El modelo oficial rechaza el KV cache exacto con un `assert`; Fast-dLLM v1 ([[fast-dllm-v1]]) agrega uno aproximado por fuera.
Es el modelo "de referencia" para el proyecto: `[hipótesis]` su decodificación oficial equivale al planner baseline (`top-k` de confianza con k fijo, sin noción de palabra; mapeo a nuestro vocabulario, ver "Inferencia"), y es uno de los modelos sobre los que Fast-dLLM v1 aplica sus técnicas (aquí solo se menciona, ver "Relevancia").
Dos hechos que condicionan el proyecto: la proporción de español en el preentrenamiento es **no reportada** (el paper solo itemiza 11% chino, 61% inglés, 28% código y menciona datos "multilingües") y el modelo no entra en una GPU de 6 GB sin cuantizar (los pesos solos son 16.0 GB).

Fuentes leídas por quien escribe: paper arXiv 2502.09992 v3 (PDF, fecha 2025-10-18), `generate.py`, `get_log_likelihood.py`, `chat.py`, `GUIDELINES.md`, `README.md`, `EVAL.md`, `eval_llada_opencompass.sh` del repo (main @ `9182493`, leído 2026-10-17), `modeling_llada.py`, `configuration_llada.py`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `generation_config.json`, model card y issues de GitHub.

## Identidad y versiones

| Campo | Instruct | Base |
|-------|----------|------|
| HF id | `GSAI-ML/LLaDA-8B-Instruct` | `GSAI-ML/LLaDA-8B-Base` |
| Revision SHA (HF API, `sha`) | `08b83a6feb34df1a6011b80c3c00c7563e963b07` | `0f2787f2d87eac5eed8a087d5ecd24277e6255b2` |
| Última modificación | 2025-10-21 | 2025-10-21 |
| Licencia | MIT | MIT |
| Rol en el paper | SFT sobre Base: 4.5M pares (Tabla 2) | pretrain 2.3T tokens (Tabla 1) |

[fuente: `https://huggingface.co/api/models/<id>` campos `sha`, `lastModified`, tags `license:mit`; paper Tablas 1-2 p.7]

- Base e Instruct tienen `config.json`, `modeling_llada.py`, `configuration_llada.py` y `generation_config.json` byte a byte idénticos (verificado con `cmp`). `tokenizer.json` difiere solo en los added tokens: el Base no registra `<|start_header_id|>` (126346), `<|end_header_id|>` (126347) ni `<|eot_id|>` (126348) (266 vs 269 added tokens; los ids siguen existiendo en la tabla de embeddings). Su `special_tokens_map.json` de Base no es JSON válido (falta una coma tras `"<|mdm_mask|>"`; ver Trampas). [fuente: comparación propia de los archivos de ambos repos]
- La única actualización anunciada en las model cards: "2025-10-21 modificamos modeling_llada.py para soportar `attention_mask`". [fuente: model card]
- Pinear el SHA en cada run (ver AGENTS.md, manifest). Los SHA de arriba son los vigentes al 2026-10-17; `trust_remote_code=True` ejecuta el `modeling_llada.py` de esa revisión.
- Existen otros modelos de la familia (LLaDA 1.5, LLaDA-MoE-7B-A1B, iLLaDA-8B con `mask_id=5`, LLaDA-V) que el README menciona; no se documentan acá. [fuente: README del repo, News]

## Arquitectura

Tabla desde `config.json` (Base e Instruct idénticos) y `modeling_llada.py`:

| Campo | Valor | Fuente |
|-------|-------|--------|
| Capas (`n_layers`) | 32 | config.json |
| Hidden size (`d_model`) | 4096 | config.json |
| Intermediate (`mlp_hidden_size`) | 12288 (SwiGLU: `ff_proj` y `up_proj`, ambas 4096 a 12288) | config.json; modeling_llada.py:`LLaDALlamaBlock` |
| Heads (`n_heads`) | 32 | config.json |
| KV heads (`n_kv_heads`) | 32 (MHA, sin GQA) | config.json; paper §2.2 p.4 |
| Head dim | 128 (4096/32) | modeling_llada.py:`LLaDALlamaBlock` (`d_model // n_heads`) |
| Máscara de atención | bidireccional: `is_causal=False` en SDPA; sin sesgo causal | modeling_llada.py:`_scaled_dot_product_attention`, `get_bidirectional_attention_bias` |
| Norm | RMSNorm (`layer_norm_type: rms`, eps 1e-5) | config.json |
| Activación | SiLU/SwiGLU (`activation_type: silu`, `block_type: llama`) | config.json |
| Posicional | RoPE, `rope_theta` 500000, RoPE en precisión completa | config.json |
| Embeddings atados | no (`weight_tying: false`; `wte` y `ff_out` separados) | config.json; model.safetensors.index.json |
| Bias | ninguno (`include_bias: false`, `include_qkv_bias: false`) | config.json |
| `max_sequence_length` | 4096 | config.json; paper §2.2 p.4 (secuencia fija de 4096 en preentrenamiento) |
| `vocab_size` / `embedding_size` | 126464 / 126464 (tabla de embeddings con padding; el tokenizer define 126349 ids) | config.json; tokenizer.json |
| Dtype de pesos publicados | BF16 (8,015,581,184 parámetros; `total_size` 16,031,162,368 bytes) | HF API `safetensors`; header de shard 1; index.json |
| `use_cache` | `false`; `flash_attention: false` | config.json |
| Parámetros (paper) | 8.02B totales, 6.98B no-embedding | paper Tabla 5 p.23 |

Qué cambia respecto de un transformer AR estándar:

- Se quita la máscara causal y el modelo ve toda la secuencia (prompt + posiciones enmascaradas). El mismo backbone es un "Transformer encoder" con los mismos parámetros que un decoder. [fuente: paper §2.2 p.4; GUIDELINES.md "Model Architecture"]
- El modelo no recibe el tiempo t como input; solo ve la secuencia con `[MASK]`. [fuente: paper Apéndice A.1 p.20 ("the time t need not be provided"); README FAQ 7]
- Usa MHA y no GQA "porque LLaDA es incompatible con KV cache"; por eso la capa de atención tiene más parámetros y el FFN se reduce a 12288. [fuente: paper §2.2 p.4]
- `modeling_llada.py` rechaza el KV cache de forma explícita: `assert (past_key_values is None and not use_cache), "The kvcache is not suppotred for MDM."` (`LLaDAModel.forward`). [fuente: modeling_llada.py:`LLaDAModel.forward`]
- Devuelve logits de todas las posiciones (`last_logits_only=False` por defecto) en el dtype del modelo. [fuente: modeling_llada.py:`LLaDAModel.forward`]
- `attention_mask` solo cuenta si contiene algún 0 (`if attention_mask is not None and 0.0 in attention_mask`); si no, pasa a `None`. Entonces, sin `attention_bias`, el bloque que arma el sesgo (`get_bidirectional_attention_bias`, una matriz de ceros) se saltea y SDPA recibe `attn_mask=None`. El sesgo de ceros más la máscara de padding se construyen solo cuando hay un 0 en la máscara (ver #136 en Trampas: ese camino cambia la memoria). Lectura propia del código, no ejecutada. [fuente: modeling_llada.py:`LLaDAModel.forward`]

## Tokenizer

- Familia: byte-level BPE propio ("adaptado a nuestros datos", cita [4] del paper). `tokenizer.json`: modelo BPE con 126080 entradas base y 125824 merges, 269 added tokens (ids 126080 a 126348), normalizer NFC. [fuente: paper §2.2 p.4; tokenizer.json]
- Pre-tokenizer: `Split` con regex estilo Llama-3 (`'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+`) seguido de `ByteLevel` con `add_prefix_space: false`. Decoder `ByteLevel`. [fuente: tokenizer.json]
- **Marca de inicio de palabra**: prefijo `Ġ` (espacio en byte-level). Verificado ejecutando `tokenizers` 0.23.3 sobre `tokenizer.json`: `Hello world` da `['Hello', 'Ġworld']` y `Ġworld` es el id 1931. [fuente: tokenizer.json, corrida ad hoc con la librería `tokenizers`, no es un experimento del proyecto]
- Casos que importan para agrupar piezas en palabras (todos de la misma corrida ad hoc, ejemplos sueltos, no una medición de fertility):
  - La primera palabra de la secuencia no lleva `Ġ` (`add_prefix_space: false`): `Hola mundo` da `['H', 'ola', 'Ġm', 'undo']`.
  - Tras puntuación sin espacio no hay `Ġ`: `(hola)` da `['Ġ(', 'hol', 'a', ')']`; `¿Qué` da `['Â¿', 'Qu', 'Ã©']`.
  - En los casos probados, `í`, `ó` y `é` salieron como token propio de 2 bytes (`í` es `ÃŃ`, id 6917; `ó` es `Ã³`, id 7191; `é` es `Ã©`), mientras que `ñ` se fusionó con la vocal siguiente (`año` da `['Ġa', 'Ã±o']`). No se generaliza a otras palabras.
  - Los dígitos van de a uno (`123` da `1`, `2`, `3`) y `\n\n` da dos tokens `Ċ`.
  - `increíblemente difícil` da `['Ġincre', 'ÃŃ', 'ble', 'mente', 'Ġdif', 'ÃŃ', 'cil']`.
  - El primer token de la respuesta, justo después de `<|start_header_id|>assistant<|end_header_id|>\n\n`, tampoco lleva `Ġ` (tras `Ċ Ċ` viene `H` sin prefijo en `...\n\nHola<|eot_id|>`): una regla de grupos basada en `Ġ` marca mal la primera palabra de cada respuesta.
  - Reproducción: `from tokenizers import Tokenizer; t = Tokenizer.from_file("tokenizer.json"); print(t.encode("Hola mundo, esto es increíblemente difícil.").tokens)` con el `tokenizer.json` del Instruct (revisión de arriba).
- Interpretación `[hipótesis]`: en español el tokenizer parece partir mucho más que en inglés (ver [[fertility]]); falta medirlo sobre un corpus. Detectar la frontera de palabra con "empieza con `Ġ`" tiene falsos negativos (inicio de secuencia, tras `(`, `¿`, comillas, saltos de línea).
- Especiales relevantes: `<|startoftext|>` BOS = 126080; `<|endoftext|>` EOS = pad = 126081; `[CLS]` 126082; `[gMASK]` 126083; **mask** `<|mdm_mask|>` = **126336**; `<role>` 126340, `</role>` 126341, `<|start_header_id|>` 126346, `<|end_header_id|>` 126347, `<|eot_id|>` 126348. [fuente: tokenizer_config.json `added_tokens_decoder`; special_tokens_map.json; config.json]
- EOS y pad son el mismo id (126081); `generation_config.json` declara `bos_token_id` 126080 y `eos_token_id` 126081. El `chat_template` es estilo Llama-3: `<|startoftext|><|start_header_id|>user<|end_header_id|>\n\n{msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n`. `add_bos_token: false` (el BOS lo agrega el template). [fuente: generation_config.json; tokenizer_config.json]
- ¿Compartido con otros modelos de nuestro set? No: Dream y la familia Qwen ([[dream-7b]], [[fast-dllm-v2]], [[qwen3-0.6b-mdlm]], [[sdar]]) usan el vocabulario Qwen2.5 (151643 tokens base, ids distintos de los de LLaDA) y [[llada-moe-7b-a1b]] tiene su propio BPE de 157k. `[fuente: notas de esos modelos; cotejo de archivos de HF de la familia Qwen en la integración 2026-10-17]` Dream y LLaDA marcan el inicio de palabra con el mismo prefijo `Ġ`, pero el regex de pre-tokenización es textualmente distinto (cuantificadores posesivos, `\s*[\r\n]` frente a `\s*[\r\n]+`); su efecto sobre texto en español no se verificó, y en sus ejemplos fallan en los mismos casos (inicio de secuencia, tras `¿`, `(` y saltos de línea). `[no verificado]` la equivalencia de segmentación.

## Entrenamiento

- **Preentrenamiento**: 2.3T tokens, secuencia fija de 4096, 0.13M horas H800; 1% de los datos con longitud aleatoria uniforme en [1, 4096]. [fuente: paper §2.2 p.4]
- **Datos**: web, libros, papers, redes sociales, enciclopedias, matemática y código; "aproximadamente 11% chino, 61% inglés y 28% código". [fuente: paper Apéndice B.1 p.22]
  - **Español (u otros idiomas): no reportado.** El texto dice que hay datos "multilingües" (§2.2 p.4), pero los tres porcentajes suman 100% y no itemizan otros idiomas. `[hipótesis]` el español es nulo o marginal, plegado en "inglés"; no se puede afirmar.
  - Hay un caso cualitativo multilingüe del Instruct (traducción a chino y alemán, Tabla 3 p.8); ninguna de las evaluaciones del paper es en español (ver "Claims").
- **Etapas**: preentrenamiento y SFT. No hay RL ni continued pretraining en estos dos checkpoints (el paper aclara que solo hay SFT, sin alineación RL: Tabla 2, pie p.7). [fuente: paper Tabla 2 p.7]
- **Objetivo y pérdida** (Eq. 3, p.3): con $t \sim U[0,1]$, cada token se enmascara independientemente con probabilidad $t$:

$$\mathcal{L}(\theta) \triangleq -\mathbb{E}_{t,x_0,x_t}\left[\frac{1}{t}\sum_{i=1}^{L}\mathbf{1}[x_t^i=\mathrm{M}]\log p_\theta(x_0^i \mid x_t)\right]$$

  y cota de verosimilitud (Eq. 4, p.3): $-\mathbb{E}_{p_{\text{data}}(x_0)}[\log p_\theta(x_0)] \le \mathcal{L}(\theta)$. [fuente: paper §2.1 p.3]
- Proceso de ruido: $q_{t|0}(x_t^i \mid x_0^i) = 1-t$ si $x_t^i = x_0^i$, y $t$ si $x_t^i = \mathrm{M}$; schedule lineal, "la información del texto es proporcional al número de tokens". [fuente: paper Apéndice A.1 Eq. 7-8 pp.19-20]
- Implementación vs fórmula: los Algoritmos 1 y 2 (p.19) normalizan además por $L$ ($\frac{1}{tL}$), y `GUIDELINES.md` usa `p_mask = (1-eps)*t + eps` con `eps=1e-3` y divide por `b*l` en preentrenamiento. En SFT divide cada token por la longitud de la respuesta (incluido el padding EOS). Son detalles del código de referencia, no de nuestros checkpoints. [fuente: paper Alg. 1-2 p.19; GUIDELINES.md]
- **SFT** (Eq. 5, p.4): igual pero el prompt no se enmascara y la suma corre solo sobre la respuesta (longitud $L'$). 4.5M pares (1M anotados por humanos + 3.5M sintéticos), 3 épocas, lr 2.5e-5, batch global 256. [fuente: paper §2.3 p.4-5; Apéndice B.1 p.22]
- **Padding con EOS en SFT** (clave para el Instruct): "se agregan tokens |EOS| al final de pares cortos en cada mini-batch"; el EOS de padding se enmascara y entra en la pérdida como parte de la respuesta; en muestreo se descartan los tokens posteriores al primer EOS. Los diálogos multi-turno se parten en pares (prompt acumulado, respuesta) y se muestrea uno. [fuente: paper §2.3 p.5; Apéndice B.1 p.22]
- Compute reportado: 0.13M horas H800 (preentrenamiento); el 8B se corrió una sola vez, sin tuning de hiperparámetros; un crash (NaN) a 1.2T tokens resuelto bajando lr de 4e-4 a 1e-4. [fuente: paper §2.2 p.4; README FAQ 4]
- Hiperparámetros de preentrenamiento: AdamW, wd 0.1, batch 1280, lr 4e-4 con Warmup-Stable-Decay (4e-4 hasta 1.2T, 1e-4 hasta 2.0T, lineal a 1e-5 hasta 2.3T). [fuente: paper §2.2 p.4]

## Inferencia y decodificación

**Función oficial**: `generate.py:generate(model, prompt, attention_mask=None, steps=128, gen_length=128, block_length=128, temperature=0., cfg_scale=0., remasking='low_confidence', mask_id=126336, logits_eos_inf=False, confidence_eos_eot_inf=False, end_think_*...)`. Repo `ML-GSAI/LLaDA` main @ `9182493`. [fuente: generate.py:`generate`, línea 95]

Defaults y demos:

| Fuente | steps | gen_length | block_length | remasking | cfg |
|--------|-------|------------|--------------|-----------|-----|
| firma de `generate()` | 128 | 128 | 128 (= pure diffusion, un solo bloque) | `low_confidence` | 0 |
| `main()` en generate.py y `chat.py` | 128 | 128 | **32** | `low_confidence` | 0 |
| paper, Instruct (Apéndice B.6 p.27) | = longitud de respuesta (3, 64, 256 o 512 según tarea) | 3 a 512 | pure diffusion (un bloque) | low-confidence | sin CFG |
| paper, Base (B.6) | 1024 | 1024 | pure diffusion | low-confidence | sin CFG |
| código de los autores, Instruct (`EVAL.md`, tabla "LLaDA-8B-Instruct") | = gen_length | MMLU 3, MMLU-Pro 256, Hellaswag 3, ARC-C 512, GSM8K 512, Math 512, GPQA 64, HumanEval 512, MBPP 256 | = gen_length (pure diffusion) | no listado | no listado |
| código de los autores, Instruct semi-AR (`EVAL.md`) | no listado | GSM8K 256, Math 512 | GSM8K 8, Math 64 | no listado | no listado |

Flags de EOS por tarea según `EVAL.md` (Instruct, pure diffusion): `confidence_eos_eot_inf=True` en GSM8K, Math, GPQA y MBPP; `logits_eos_inf=True` en HumanEval; ambos `False` en MMLU, MMLU-Pro, Hellaswag y ARC-C; y ambos `False` en las corridas semi-AR. El paper describe ese ajuste como "poner en cero la confianza de EOS" (B.4 p.25); que corresponda a estos flags de `generate.py` es nuestra lectura `[hipótesis]` (ni el paper ni `EVAL.md` lo dicen con esas palabras). `EVAL.md` no lista `temperature`, `steps` ni `remasking` (no reportado ahí). Con semi-AR `EVAL.md` reporta GSM8K 78.6 (bloque 8) y Math 42.2 (bloque 64) con su toolkit interno. [fuente: EVAL.md, tablas Instruct]
`eval_instruct/` del repo es un fork de lm-eval para Dream-Instruct (usado también para iLLaDA); no contiene la configuración de LLaDA-8B-Instruct. [fuente: eval_instruct/README.md, eval.sh]

No hay `threshold` en el código oficial. `temperature=0` es el default (argmax).

**Planner built-in, paso a paso** (`generate.py:generate`):
1. `steps = steps // num_blocks` (línea 131): los steps se reparten por bloque; exige `gen_length % block_length == 0` y `steps % num_blocks == 0`.
2. `get_num_transfer_tokens(block_mask_index, steps)` (línea 140; def. línea 22): precomputa cuántas posiciones se revelan en cada paso del bloque: `base = mask_num // steps`, y el `remainder` se reparte de a +1 en los primeros pasos. El docstring lo justifica por el schedule lineal (Eq. 8: se espera el mismo número de transiciones por paso).
3. Un forward del modelo sobre toda la secuencia (prompt + todos los bloques, incluso los futuros enmascarados): `logits = model(x, attention_mask=...).logits` (líneas 154/158). Con `cfg_scale>0` se concatena una copia con el prompt enmascarado y se calcula `un_logits + (cfg_scale+1)*(logits-un_logits)`.
4. `x0 = argmax(add_gumbel_noise(logits, temperature))` (líneas 174-175). Con `temperature=0` `add_gumbel_noise` devuelve `logits` sin copiar (línea 14).
5. Confianza: `p = F.softmax(logits, dim=-1); x0_p = gather(p, x0)` si `remasking='low_confidence'` (líneas 181-183), o `rand` si `'random'` (línea 185).
6. `x0_p[:, prompt_len + (num_block+1)*block_length:] = -inf` (línea 189): bloques futuros inelegibles. `confidence = where(mask_index, x0_p, -inf)` (línea 192): solo posiciones aún enmascaradas.
7. **Selección**: `_, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])` por muestra (línea 196) y `x[transfer_index] = x0[transfer_index]` (línea 198). El commit es irreversible: lo ya revelado no vuelve a ser candidato.

Mapeo al vocabulario de dos ejes `[hipótesis]` (nuestra clasificación; ver [[count-rule]] y [[grouping-rule]]):
- Count rule: `top-k` con k fijo y precomputado por bloque (k = block_length / steps_por_bloque, con resto en los primeros pasos). No depende del contenido.
- Grouping rule: ninguna, el código no conoce palabras; escoger las k de mayor confianza equivale a `co-reveal` irrestricto (piezas de una misma palabra pueden salir en el mismo paso). El glosario describe `co-reveal` con top-k como las k de mayor confianza "agrupando piezas contiguas"; el código oficial no agrupa nada, así que la equivalencia es una inferencia a confirmar en [[ADR-0001-planner-naming]].
- `remasking='random'` con el mismo k fijo da un orden aleatorio (baseline distinto del placebo `random-paced`, que iguala ritmo con `word-serial`).

**Dónde engancha un planner propio**: `generate.py:generate`, líneas 181-198, bloque "confianza, `topk`, `transfer_index`". Variables disponibles: `confidence` (b, L), `x0` (predicción por posición), `mask_index`, `num_transfer_tokens[j, i]` (k del paso), `block_start`/`block_end` (líneas 143-144) y `x` (tokens ya revelados, para agrupar por palabra). Un `threshold` o `factor` reemplazaría `num_transfer_tokens[j, i]` por un conteo dependiente de `confidence`, y el `for i in range(steps)` (línea 141) tendría que volverse un loop hasta que el bloque quede sin máscaras. `[hipótesis]` Un grouping basado en `Ġ` solo puede usar los tokens predichos `x0` para las posiciones aún enmascaradas (su frontera de palabra todavía no existe en `x`); es un problema de diseño del planner, no algo que el código resuelva.

**Contar NFE**: un forward por llamada `model(...)` en el loop (líneas 154/158). Con top-k fijo el NFE nominal es exactamente `steps` (más el término de CFG, que duplica el batch en la misma llamada: un forward pero ~2x de cómputo). Con bloques, cada paso sigue procesando la secuencia completa. Por la regla del proyecto ("contar NFE en el loop, no por fórmula") hay que incrementar un contador en el punto del forward. Con `steps_por_bloque > block_length`, `base=0` y algunos pasos revelan 0 posiciones (el docstring pide `steps <= gen_length`; el código no lo asserta). [fuente: generate.py; lectura propia del código, no ejecutado]

**KV cache**: no soportado por el modelo (assert en `modeling_llada.py`). Fast-dLLM v1 introduce un cache aproximado por bloques sobre este modelo ([[fast-dllm-v1]]). [fuente: modeling_llada.py; paper §2.2 p.4; README FAQ 3]

**EOS y bloques en el Instruct**: por el padding EOS del SFT, en pure diffusion la proporción de EOS en la salida "se vuelve muy alta", da generaciones extremadamente cortas y baja el rendimiento. Los autores ponen la confianza de EOS en 0 durante pure diffusion para HumanEval, MBPP, GSM8K, Math y GPQA; y el muestreo autoregresivo es "muy malo" para el Instruct porque cada dato SFT es una oración completa. [fuente: paper Apéndice B.4 p.25] En código esto son los flags `logits_eos_inf` y `confidence_eos_eot_inf` (ambos `False` por defecto). Con bloques de 32 (semi-AR) el efecto se evita en parte porque el EOS de cola no compite con las posiciones del bloque actual. `[hipótesis]` (mecanismo inferido; los autores solo reportan que semi-AR con L=32 rinde bien en el Instruct).

## Claims del paper

Todo "reportado por los autores" (Nie et al., 2025, arXiv v3), sin reproducir. Idiomas de las evaluaciones: inglés, chino (CMMLU, C-Eval) y código; **ninguna en español**. [fuente: paper Apéndice B.6 p.26]

- **Base vs LLaMA3 8B** (Tabla 1 p.7, 2.3T vs 15T tokens): MMLU 65.9 (5-shot) vs 65.4; GSM8K 70.3 (4) vs 48.7; Math 31.4 (4) vs 16.0; HumanEval 35.4 (0) vs 34.8; MBPP 40.0 (4) vs 48.8; CMMLU 69.9 (5) vs 50.7; C-Eval 70.5 (5) vs 51.7; ARC-C 45.9 (0) vs 53.1; Hellaswag 70.5 vs 79.1. Los autores lo resumen como "competitivo con LLaMA3 8B".
- **Instruct** (Tabla 2 p.7, solo SFT, vs modelos con SFT+RL): MMLU 65.5 (5), MMLU-Pro 37.0 (0), Hellaswag 74.6 (0), ARC-C 88.5 (0), GSM8K 69.4 (4), Math 31.9 (0), GPQA 33.3 (5), HumanEval 49.4 (0), MBPP 41.0 (4).
- **Reversal curse** (§3.3 p.8, Tabla 4 p.9, 496 pares de versos de poemas chinos): Instruct 51.8 forward / 45.6 reversal; GPT-4o 82.7 / 34.3; Qwen2.5-7B Instruct 75.9 / 38.0.
- **Sampling ablation, Instruct** (Tabla 8 p.24, bloque 32): semi-AR ("Block Diffusion LLaDA") rinde GSM8K 77.5 y Math 42.2 contra pure diffusion 69.4 y 31.9; en HumanEval, MBPP, GPQA, MMLU-Pro y ARC-C gana pure diffusion (49.4, 41.0, 33.3, 37.0, 88.5 contra 46.3, 34.2, 31.3, 34.8, 85.4). Autoregresivo da 0 en GSM8K. El texto del paper dice "pure diffusion logra el mejor rendimiento general"; la tabla muestra que en GSM8K y Math gana semi-AR. [fuente: paper Tabla 8 p.24, B.4 p.25] Bloque 8 sube GSM8K de 77.5 a 78.6 (p.25).
- **Base, bloques** (Tabla 7 p.24): pure diffusion 49.7 / 70.3 / 31.4 / 35.4 / 40.0 (BBH, GSM8K, Math, HumanEval, MBPP); semi-AR L=32 rinde 48.3 / 70.3 / 31.2 / 32.3 / 40.0.
- **Remasking** (Tabla 9 p.25, Base, longitud y steps 256): low-confidence 45.0 / 70.0 / 30.3 / 32.9 / 40.2 contra random 32.1 / 21.3 / 9.2 / 11.6 / 21.0.
- **Longitud de generación** (Tabla 10 p.25): resultados poco sensibles (256, 512, 1024).
- **CFG** (Tabla 6 p.23): mejora sostenida en el Base (ej. ARC-C 45.9 a 47.9), pero no se usa en los resultados principales por comparabilidad.
- **Velocidad** (Fig. 5, B.7 p.26-27, Base, A100-80GB, bf16, batch 1, gen 256): steps 32/64/128/256 equivalen a 8/4/2/1 tokens por forward; en GSM8K y Math LLaDA rinde comparable a LLaMA3 8B con KV cache con 1.5x y 1.8x de throughput; en MBPP queda atrás.
- **Memoria** (Tabla 11 p.27, Base, bf16): 17.03 GB con 512 de entrada y 512 de salida; 18.52 GB con salida 2048; 19.02 GB con entrada 1024 y salida 2048; constante respecto del número de steps.
- Los autores indican que la comparación con ARMs es parcial: no entrenaron un 8B AR con la misma arquitectura (se compara contra un 7B propio y LLaMA3 reevaluado). [fuente: paper Apéndice B.2 p.23]

## Requisitos y VRAM

- `trust_remote_code=True` es obligatorio (`auto_map` apunta a `configuration_llada.LLaDAConfig` y `modeling_llada.LLaDAModelLM`). Se carga con `AutoModel`. [fuente: config.json; README; generate.py `main`]
- Versiones: el README pide `transformers==4.38.2`; `config.json` fue guardado con 4.46.3. El repo no tiene `requirements.txt` en main (la lista de archivos no lo incluye). Con `4.38.2` un usuario en MPS obtuvo `all_tied_weights_keys` y lo resolvió con 4.57.1 (issue #130); con transformers >= 5 hay un segfault al cargar en Windows 11 (issue #133, abierto), que se evita con `transformers>=4.46,<5`. Torch no está pineado por los autores. Nuestro `pyproject.toml` todavía no declara torch ni transformers (lo decide la tarea del harness), así que el segfault de #133 es un riesgo de la elección de versiones: `[hipótesis]` fijar `transformers<5` y registrar la versión en el manifest. [fuente: README; config.json; issues GitHub #130, #133; pyproject.toml del repo del proyecto]
- flash-attn **no** es requisito: `flash_attention: false` y el camino por defecto es `F.scaled_dot_product_attention`. Si `flash_attention=true` solo se usa cuando no hay máscara. [fuente: config.json; modeling_llada.py:`_scaled_dot_product_attention`]
- Dtype: los autores cargan en `torch.bfloat16` y la config declara `precision: amp_bf16`. En fp16 (GPUs Turing como la RTX 2060): estabilidad numérica `[no verificado]`; el paper no la menciona. La corrida final en la 4090 sería bf16. [fuente: generate.py `main`; config.json]
- Precisión de la confianza: `softmax(logits)` corre en el dtype de los logits (bf16 con la carga oficial) cuando `temperature=0`; con `temperature>0` los logits pasan a float64 solo para el ruido de Gumbel (línea 14-19), pero la confianza se sigue calculando sobre `logits` originales. Puede haber empates y poca resolución en la confianza `[hipótesis]`. [fuente: generate.py:`add_gumbel_noise`, líneas 174-183]
- **VRAM**:
  - Pesos BF16: 16.03 GB (14.9 GiB). [fuente: model.safetensors.index.json `total_size`]
  - Logits: vocab x seq x bytes = 126464 x L x {2 (bf16), 4 (fp32), 8 (fp64)}. Para L=512: 0.13 / 0.26 / 0.52 GB; para L=1024: 0.26 / 0.52 / 1.04 GB, por tensor (el loop mantiene varios: logits, `p`, copias de Gumbel en fp64 si T>0), y x2 de batch con `cfg_scale>0`. `[hipótesis]` (cuenta aritmética, no medida).
  - 6 GB: no entra sin cuantizar (los pesos solos son 2.7x la memoria). Cuantizar a 8 o 4 bit invalida la comparación de planners (regla del proyecto: solo bf16/fp16 sin cuantizar). `[hipótesis]` de capacidad.
  - 12 GB: tampoco entra sin cuantizar.
  - 24 GB (4090): entra; el paper reporta 17-19 GB para 512-2048 tokens de salida en bf16 (Tabla 11, A100). `[hipótesis]` para nuestro harness con CFG y logits en fp32, sin medir.
  - No hay checkpoint 1B ni 3B en la organización `GSAI-ML` de HF: el listado `api/models?author=GSAI-ML` (consultado 2026-10-17, 18 modelos) incluye LLaDA-8B Base/Instruct, LLaDA-1.5, LLaDA-V, LLaDA-o, iLLaDA-8B, LLaDA-MoE-v2-30B-A3B y otros, pero ningún modelo chico; el paper entrena un 1B que no se publicó (issue #35 pide 1B y 3B, abierto). El README menciona LLaDA-MoE-7B-A1B en `inclusionAI` (~1B activos, pero sin verificar su tamaño en disco). [fuente: HF API; README; issue #35]
- Windows: sin restricciones declaradas por los autores más allá de lo anterior; no se probó. `[no verificado]`

## Trampas de implementación

- **Default no semi-AR**: la firma tiene `block_length=128 = gen_length` (pure diffusion), pero `main()` y `chat.py` usan `block_length=32`. El Instruct con pure diffusion y `gen_length` grande tiende a EOS (ver arriba): fijar siempre `block_length` explícito y registrar el valor. [fuente: generate.py líneas 95 y `main`; paper B.4 p.25]
- **`confidence_eos_eot_inf`** (issue #137, abierto): la línea `logits_with_noise[:, :, 126081] = logits[:, :, 126348] = -inf` ocurre después de calcular `x0` y la confianza sale de `logits`. El reporte dice que no suprime la confianza de EOS; mi lectura del código es que con `temperature=0` funciona por aliasing (`add_gumbel_noise` devuelve el mismo tensor `logits`) y con `temperature>0` solo afecta a EoT. `[hipótesis]`, sin ejecutar. `logits_eos_inf` sí prohíbe muestrear EOS. [fuente: issue #137; generate.py líneas 171-178]
- **Confianza sin temperatura** (issue #37): `x0_p` usa `softmax(logits)` sin dividir por temperatura; los autores lo consideran razonable pero sin evaluar. [fuente: issue #37]
- **Padding y RoPE** (issues #89, #120, #136): antes del 2025-10-21 el modelo ignoraba `attention_mask`; ahora lo aplica, pero RoPE se calcula con posiciones absolutas por forma del tensor, por lo que el padding a izquierda puede cambiar los logits (reporte de un usuario; los autores atribuyen las diferencias a no determinismo de operadores). Un solo 0 en la máscara activa otro camino de SDPA y puede disparar la memoria (#136, entrenamiento). Para nuestras corridas: batch 1 sin padding. [fuente: issues #89, #120, #136; modeling_llada.py]
- **Reproducibilidad entre GPUs** (issue #131): con los mismos pesos y código los logits difieren (~0.05) entre una 4090 y una Pro 6000, y la divergencia se amplifica en top-k; relevante para comparar planners entre la 2060 (fp16) y la 4090 (bf16). [fuente: issue #131]
- **EOS**: el texto tras el primer EOS se descarta en la decodificación; `tokenizer.batch_decode(..., skip_special_tokens=True)` quita todos los especiales. `chat.py` quita los EOS del prompt acumulado entre turnos (`out[out != 126081]`). [fuente: generate.py `main`; chat.py]
- **Tokenizer del Base**: su `tokenizer.json` no registra `<|start_header_id|>`, `<|end_header_id|>` ni `<|eot_id|>` como added tokens, y su `special_tokens_map.json` no es JSON válido (falta una coma tras `"<|mdm_mask|>"`). Para el Instruct usar el tokenizer del Instruct; no aplicar `chat_template` con el Base. [fuente: comparación propia de ambos repos; un comentario de generate.py `main` dice que el Base no necesita las líneas de chat template]
- **Pad = EOS** (126081): el `main()` asserta `pad_token_id != 126336`; con padding a izquierda en batches el pad coincide con EOS. [fuente: generate.py `main`; tokenizer_config.json]
- **`get_log_likelihood.py`** es solo para el Base y likelihood (Monte Carlo, `mc_num=128`); `forward_process` usa un `k` único por batch y reparte `x` de forma estratificada, no iid. No lo necesitamos para generación. [fuente: get_log_likelihood.py; paper B.6 p.27]
- **Algorithm 5 del paper**: reporte de posible typo en la condición de remasking (issue #129); el código oficial revela top-k sobre posiciones enmascaradas, que es lo que se documenta arriba. [fuente: issue #129; paper Alg. 5 p.21]
- **Seed**: `torch.rand_like` del ruido de Gumbel y `random` remasking dependen de la seed global; con `temperature=0` y `low_confidence` el camino es determinista salvo no determinismo numérico. `[hipótesis]`

## Estado en el harness (2026-10-25)

- Clave `llada-8b-instruct`: el adapter MDLM genérico (`models/mdlm.py`) con el loader `models/llada.py`. Bloques de 32 por defecto; `run.py` exige que `steps` reparta parejo los bloques (lo que pide el `generate()` oficial y donde coincide con el sampler de dLLM). Supresión de EOS/EOT de Instruct (`confidence_eos_eot_inf`) activada por defecto, desactivable con `--no-eos-suppress`.
- El tokenizer no define `mask_token_id`: el loader verifica `<|mdm_mask|>` = 126336 por su texto [medido: tokenizer real]. Es rápido, con `offset_mapping` y prefijo `Ġ` [medido: subagente, tokenizer real].
- Paridad con el sampler de dLLM (que porta el `generate()` de LLaDA; el código de LLaDA no tiene licencia y no se copia): 14 de 14 en bf16 en una NVIDIA L4 [medido: 2026-10-24, [[2026-10-25-ciro-gcp-l4-large-model-adapters]]].
- Las respuestas terminan en `<|eot_id|>` [medido: n = 2]. En español (n = 2, un token por paso) aparecen palabras no españolas y contenido incorrecto.

## Relevancia para nuestro proyecto

- Rol: modelo base de Etapa 1 y 2. `generate.py` da el baseline `top-k` + `co-reveal` y un punto de enganche limpio (líneas 181-198) para `threshold`, `factor` y las reglas de agrupamiento por palabra.
- Fast-dLLM v1 (arXiv 2505.22618) se aplica directamente a LLaDA y Dream (KV cache aproximado por bloques y decodificación por umbral de confianza; el abstract reporta hasta 27.6x de throughput). Aquí solo se menciona; el método está en [[fast-dllm-v1]]. [fuente: abstract arXiv 2505.22618 v3]
- Qué podríamos observar: orden y ritmo de revelado en español vs inglés con el mismo prompt traducido, concordancia entre confianza y cortes de palabra, efecto de `block_length` en el Instruct, costo de co-revelar piezas de la misma palabra, NFE real por planner.
- Limitaciones: (1) español sin datos reportados y sin benchmark; el Instruct puede responder mal o en inglés `[hipótesis]`; (2) 8B no entra en la 2060 de 6 GB ni en 12 GB, así que el desarrollo local necesita otro modelo (proxy) y la validación final va en la 4090; (3) el tokenizer parte el español en piezas pequeñas (acentos como token aparte), lo que aumenta el efecto de co-revelar pero hay que medirlo; (4) sin KV cache oficial, el costo por paso es el forward completo, lo que hace trivial contar NFE pero caro correr barridos.
- Proxy small to big: este es el "grande". Ningún otro modelo del set comparte su tokenizer (ver arriba), así que un proxy chico solo reproduce la mecánica full-diffusion (commit irreversible, ventana de largo fijo), no la partición de palabras: [[qwen3-0.6b-mdlm]] según [[ADR-0008-model-set]] (propuesto).

## No verificado / preguntas abiertas

- Cuánto español (u otros idiomas) hay en los 2.3T tokens: no reportado; no hay forma de saberlo con las fuentes leídas.
- Rendimiento del Instruct en español: sin benchmark ni evaluación; hay que medirlo.
- Fertility del tokenizer sobre español: solo se probaron ejemplos sueltos; falta medir sobre un corpus. Ver [[fertility]].
- Si la segmentación en palabras de LLaDA y Dream coincide en español (mismo prefijo `Ġ`, regex distinto): no verificado. Que no comparten vocabulario sí está verificado (ver Tokenizer).
- Estabilidad numérica en fp16 (Turing): no probada; `attention_mask` y RoPE con batch > 1: no probado.
- El efecto exacto de `confidence_eos_eot_inf` con `temperature>0`: leído en código e issue, no ejecutado.
- Si el Instruct con semi-AR de bloque 32 evita el colapso a EOS por el mecanismo supuesto o por otro: no verificado.
- Existencia de checkpoint 1B/3B de LLaDA fuera de la organización `GSAI-ML` (dentro no hay).
- `temperature`, `steps` y `remasking` usados por los autores en las corridas Instruct de `EVAL.md`: no listados; ver también el código de OpenCompass (no leído).
- Windows: solo hay un reporte de usuario (#133); no se probó la carga con las versiones elegidas.
- Las cifras de la sección "Claims" se leyeron en el PDF v3 (tablas 1-2 vistas como imagen, resto en texto extraído); no se reprodujo ninguna. Ningún humano revisó esta nota todavía.

## Fuentes

- Paper: https://arxiv.org/abs/2502.09992 (v3, PDF https://arxiv.org/pdf/2502.09992)
- Código: https://github.com/ML-GSAI/LLaDA (`generate.py`, `get_log_likelihood.py`, `chat.py`, `GUIDELINES.md`, `README.md`, `EVAL.md`, `eval_llada_opencompass.sh`, `eval_instruct/`; main @ `9182493720ed723ef8031210d85959364e51cbe0`)
- HF Instruct: https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct (`config.json`, `modeling_llada.py`, `configuration_llada.py`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `generation_config.json`, `model.safetensors.index.json`)
- HF Base: https://huggingface.co/GSAI-ML/LLaDA-8B-Base
- API de revisiones: https://huggingface.co/api/models/GSAI-ML/LLaDA-8B-Instruct y https://huggingface.co/api/models/GSAI-ML/LLaDA-8B-Base
- Issues: https://github.com/ML-GSAI/LLaDA/issues/32, /37, /89, /120, /129, /130, /131, /133, /136, /137
- Fast-dLLM v1: https://arxiv.org/abs/2505.22618 y https://github.com/NVlabs/Fast-dLLM
