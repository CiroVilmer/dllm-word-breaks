---
type: model
id: fast-dllm-v2
status: draft
created: 2026-10-17
updated: 2026-10-25
author: ciro
written_by: claude-code
tags: [model, dllm, block-diffusion, fast-dllm, qwen2-5]
stage: both
hf_id: ["Efficient-Large-Model/Fast_dLLM_v2_1.5B", "Efficient-Large-Model/Fast_dLLM_v2_7B"]
hf_revision: ["25093b6f63300adfd57f72145083c8a528fe4f16", "0661abf5f9f0ee338970d091052a26c8efa51974"]
params_total: ["1.54B", "7.62B"]
params_active: ["1.54B", "7.62B"]
paradigm: block-diffusion
origin: "converted from Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct (SFT con atención block-wise)"
tokenizer: "Qwen2.5 (byte-level BPE) + 1 token de máscara"
vocab_size: [151936, 152064]
mask_token_id: 151665
context_length: "entrenado a 2048 (paper A.1); config.json declara 32768 (heredado de Qwen2.5)"
license: "apache-2.0"
paper: "https://arxiv.org/abs/2509.26328"
code_url: "https://github.com/NVlabs/Fast-dLLM/tree/main/v2"
verified_against: [paper, code, config, model-card]
related: ["[[planner]]", "[[count-rule]]", "[[grouping-rule]]", "[[nfe]]", "[[fertility]]", "[[ref-dllm-resumen]]", "[[ref-extension-fastdllm]]", "[[ADR-0001-planner-naming]]", "[[open-questions]]", "[[fast-dllm-v1]]", "[[dream-7b]]", "[[llada-8b]]", "[[qwen3-0.6b-mdlm]]", "[[sdar]]", "[[models-comparison]]"]
---

# Fast-dLLM v2 (1.5B y 7B)

Convención de esta nota: `[fuente: ...]` = leído por quien escribe en el paper (arXiv HTML v1), en el código o en los archivos de HF, el 2026-10-17. `[hipótesis]` = inferencia nuestra, sin ejecutar. `[no verificado]` = no se pudo abrir o probar. No hay ninguna medición propia (`[medido]`): no se corrió ningún modelo. Las cifras del paper son "reportadas por los autores". Número de línea de `modeling.py` = revisiones fijadas abajo; los dos tamaños tienen `modeling.py` y `configuration.py` byte a byte idénticos (verificado con `diff`).

## Resumen

Fast-dLLM v2 es un block diffusion LM: un Qwen2.5-Instruct adaptado con SFT a atención bidireccional dentro de bloques de 32 posiciones y causal entre bloques, con cache KV exacto entre bloques. [fuente: paper §3.2-3.3] Se decodifica con una regla de umbral de confianza (el mismo estilo que Fast-dLLM v1, ver [[fast-dllm-v1]]) restringida a una ventana de 8 posiciones (sub-bloque). Para nosotros: el 1.5B es el modelo de desarrollo diario (cabe en 6 GB si fp16 anda, ver §8), el 7B es la contraparte de Etapa 2 en la 4090. Su planner nativo, los ganchos para planners propios y el conteo de NFE se describen en §6. El paper no declara datos en español; la habilidad en español es desconocida.

## Identidad y versiones

| | 1.5B | 7B |
|---|---|---|
| HF id | `Efficient-Large-Model/Fast_dLLM_v2_1.5B` | `Efficient-Large-Model/Fast_dLLM_v2_7B` |
| Revisión (sha) | `25093b6f63300adfd57f72145083c8a528fe4f16` (2026-01-22, "Update modeling.py") | `0661abf5f9f0ee338970d091052a26c8efa51974` (2026-01-22, "revise generate") |
| Base | Qwen2.5-1.5B-Instruct | Qwen2.5-7B-Instruct |
| Parámetros (safetensors BF16) | 1,543,714,304 (no-embedding 1.31B según el model card) | 7,615,616,512 |
| Licencia | apache-2.0 | apache-2.0 |

[fuente: `https://huggingface.co/api/models/<id>`, README de cada repo] El campo `safetensors.total` de la API del 7B dice 333312, que es incorrecto; se usa la suma BF16.

- Solo hay una variante por tamaño (ya es "instruct": SFT sobre chat). No hay base ni RL. [fuente: listado de archivos de HF]
- Los nombres que usa el README (`Fast_dLLM_1.5B`, `Fast_dLLM_7B`) redirigen (HTTP 307) a los `..._v2_...`. [fuente: respuesta HTTP de HF]
- El repo de HF cambió el 2025-10-11 y el 2026-01-22. La lógica de decodificación de `generate()` no cambió entre `200e3eff92` (7B, 2025-10-11) y la revisión fijada: solo se agregaron `max_length`, `return_dict_in_generate`, `output_scores`, `output_hidden_states` y formato (`diff` completo leído). Aun así, fijar la revisión: el issue #64 cita líneas 753-785 del archivo viejo, que hoy son 834-866. [fuente: historial de commits de HF; GitHub issue #64]
- Código oficial: `NVlabs/Fast-dLLM`, carpeta `v2/`, rama `main` en `a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b` (2026-05-30), Apache-2.0. [fuente: API de GitHub]

## Arquitectura

Qwen2.5 sin cambios en bloques, normas ni MLP; lo nuevo es la máscara de atención y el manejo de cache. [fuente: modeling.py; config.json]

| Campo | 1.5B | 7B |
|---|---|---|
| Capas (`num_hidden_layers`) | 28 | 28 |
| `hidden_size` | 1536 | 3584 |
| `intermediate_size` | 8960 | 18944 |
| Heads de query / KV (GQA) | 12 / 2 | 28 / 4 |
| `head_dim` | 128 (no está en config; `hidden/heads`, modeling.py L165) | 128 (ídem) |
| Norma | RMSNorm, eps 1e-6 | ídem |
| Activación | silu (SwiGLU) | ídem |
| Posición | RoPE, `rope_theta` 1,000,000, sin scaling | ídem |
| Sesgo QKV | sí; `o_proj` sin sesgo (L170-173) | ídem |
| `tie_word_embeddings` | true | false |
| `vocab_size` (filas de embedding) | 151936 | 152064 |
| `max_position_embeddings` | 32768 | 32768 |
| Sliding window | desactivado | desactivado |
| `bd_size` | 32 | 32 |
| dtype publicado | bfloat16 | bfloat16 |
| Otros | `max_window_layers` 21 (sin efecto: sliding off) | 28; clave extra `"conplemenrary_mask": true` (typo, no la lee `modeling.py`) |

`generation_config.json` (T=0.7, top_p=0.8, top_k=20, `repetition_penalty` 1.1 en 1.5B y 1.05 en 7B) no lo lee el `generate()` custom (ver §6). [fuente: generation_config.json; modeling.py L653-672]

**Qué cambia frente a un transformer AR estándar**

- **Máscara en inferencia = block-causal.** `eval_block_diff_mask`: `block_q >= block_kv` con `block = posición_absoluta // 32` (L89-94, L424-432). Dentro de un bloque la atención es bidireccional (incluye posiciones `[MASK]`); hacia bloques previos es causal. Los bloques están alineados a la posición absoluta desde el inicio del prompt, sin padding a izquierda: el bloque en curso comparte posiciones con la cola del prompt (`len(prompt) % 32`). [fuente: modeling.py; paper §3.3, A.2]
- **Máscara en entrenamiento** (solo para fine-tuning): `x_t` (ruidoso) y `x_0` (limpio) concatenados, longitud 2L, con tres sub-máscaras: block-diagonal M_BD, offset block-causal M_OBC y block-causal M_BC (L44-87; paper A.2, Fig. 7). Se implementa con `flex_attention` solo en `self.training` (L233-235).
- **Token shift:** el logit de la posición `i-1` predice el token `i`. En inferencia se aplica explícitamente: `logits = cat([logits[:, :1], logits[:, :-1]])` (L775, L788, L797); el logit de la última posición del bloque predice la primera posición del bloque siguiente. [fuente: paper §3.2 "Token shift"; modeling.py]
- **Atención en inferencia fija a `sdpa`** (`ALL_ATTENTION_FUNCTIONS["sdpa"]`, L237) con máscara booleana; no depende de flash-attn. [fuente: modeling.py]
- **`bd_size` del config no se usa en inferencia.** `generate(block_size=32)` es un argumento independiente; `bd_size` solo entra en el forward de entrenamiento y en `gen_mask` (L404, L586, L491).

## Tokenizer

- Familia: Qwen2.5, `Qwen2Tokenizer`, BPE a nivel de byte, normalizador NFC. `vocab.json` es **byte a byte igual** al de `Qwen/Qwen2.5-1.5B-Instruct` y `Qwen/Qwen2.5-7B-Instruct` (md5 `613b8e4a…`); `merges.txt` difiere solo en la línea de cabecera `#version: 0.2`; `tokenizer.json` suma únicamente el token de máscara. Los dos tamaños de Fast-dLLM v2 tienen tokenizer idéntico entre sí. [fuente: archivos de HF comparados con md5 y `tokenizers` 0.22.2]
- Tamaño real: 151666 ids (0 a 151665) en el tokenizer; las filas de embedding sobran (151936 / 152064, relleno típico de Qwen). [fuente: tokenizer.json; config.json]
- **Token de máscara:** `|<MASK>|`, id **151665** (`additional_special_tokens`, `added_tokens.json`). Es también el default `mask_id` de `forward` y `generate`. [fuente: special_tokens_map.json; modeling.py L576, L659]
- EOS = `<|im_end|>` (151645); pad del tokenizer = `<|endoftext|>` (151643); `config.pad_token_id` = 151645; `bos_token` = null. `generate()` solo corta con `stop_token=151645` (L663); los EOS de `generation_config.json` (151645 y 151643) no se usan. [fuente: tokenizer_config.json; special_tokens_map.json; config.json; modeling.py]
- Chat template Qwen (`<|im_start|>role\n…<|im_end|>\n`, system por defecto "You are a helpful assistant."), idéntico en ambos repos. [fuente: chat_template.jinja]

**Marcador de inicio de palabra (importante para nosotros).** El marcador de espacio es `Ġ` (U+0120) como prefijo del token (53021 entradas de `vocab.json` empiezan con `Ġ`; ninguna con `▁`). Pero `Ġ` **no equivale** a "inicio de palabra". Ejemplos ilustrativos (3 a 4 oraciones, no un estudio): [fuente: tokenizer.json + ejecución local de `tokenizers` 0.22.2]

- `Increíblemente, la velocidad es inmediatamente mayor.` da `Incre|Ã­|ble|mente|,|Ġla|Ġvelocidad|Ġes|Ġin|medi|at|amente|Ġmayor|.` (14 tokens, 6 palabras). La `í` se parte en bytes (`Ã­`).
- `dijo ¿Cómo estás? ¡Hola!`: `¿` y `¡` llevan `Ġ` (`Ġ¿`, `Ġ¡`) y la palabra siguiente **no** (`Cómo`, `Hola`).
- `(hola) "casa"\nHola`: `(h|ola|)|Ġ"|c|asa|"Ċ|Hola`; las palabras tras salto de línea, comilla o paréntesis no llevan `Ġ`; la primera palabra del texto tampoco.

Consecuencia `[hipótesis]`: para armar grupos de piezas por palabra en español (¿, ¡, comillas, saltos, números que el regex parte en un dígito por token) conviene derivar los límites de palabra a partir de offsets de caracteres (`return_offsets_mapping`) y no del prefijo `Ġ`. Para comparar con los otros modelos del set: el `tokenizer.json` de LLaDA-8B-Instruct es otro (vocab 126349 vs 151666; ids casi todos distintos); el `vocab.json` de Dream-v0-Instruct-7B ([[dream-7b]]) tiene otro md5 pero el mismo mapa token→id (151643 entradas; solo cambia la serialización del JSON) y su `merges.txt` es byte a byte igual al de Fast-dLLM v2. Lo mismo vale para [[qwen3-0.6b-mdlm]] y [[sdar]]: `vocab.json`, `merges.txt` y regex de pre-tokenización iguales; solo cambian los especiales añadidos (ids y strings de la máscara). [fuente: archivos de HF; comparación local, un único ejemplo para la longitud en tokens: 16 en LLaDA vs 14 en Qwen; cotejo de `vocab.json` / `merges.txt` / `tokenizer.json` de Dream, Qwen3-mdlm y SDAR en las revisiones fijadas, integración 2026-10-17]. Eso es una frase, no una medición de fertility: ver [[fertility]].

## Entrenamiento

- **Datos:** subconjunto del dataset post-training de Llama-Nemotron (Bercovich et al., 2025), SFT de instrucciones. Idioma de los datos y proporción de español: **no reportado**. [fuente: paper §4.1, A.1]
- **Etapas:** una sola, SFT de adaptación AR→block diffusion sobre un modelo Qwen2.5-Instruct ya existente. Sin pretrain propio ni RL. [fuente: paper §3.2]
- **Hiperparámetros:** contexto 2048, batch 256, AdamW, warmup lineal de 500 pasos; 1.5B: lr 2e-5, 6000 pasos; 7B: lr 1e-5, 2500 pasos; bloque 32 fijo en todos los experimentos; DeepSpeed ZeRO-3. [fuente: paper §4.1, A.1]
- **Tokens:** el abstract dice "~1B tokens". El Apéndice A.1 calcula 6000×524,288 ≈ 3.15B (1.5B) y 2500×524,288 ≈ 1.31B (7B). Inconsistencia interna del paper; no la resolvemos. [fuente: paper Abstract, A.1]
- **Cómputo:** 64 A100; ~8 h el 1.5B y ~12 h el 7B. [fuente: paper §4.1]
- **Empaquetado:** cada muestra se completa con `[MASK]` hasta múltiplo de 32 (sin pérdida) y luego se empaqueta, para que un bloque no cruce muestras. [fuente: paper §3.2 "Block-wise organization"]
- **Pérdida** (paper §3.2 "Training objective", A.3): suma sin normalización por `t`, solo sobre posiciones enmascaradas:

$$\mathcal{L}_{\text{block}}(\theta)=-\mathbb{E}_{x,m}\Big[\sum_{i=1}^{L}\mathbf{1}[x_t^i=\texttt{[MASK]}]\,\log p_\theta\big(x_0^i\mid x_{<i},x_{\text{block}(i)}\big)\Big]$$

  Cada muestra se duplica en dos vistas con máscaras complementarias `m` y `1-m` (complementary masking, tomado de LaViDa), de modo que cada token se supervisa una vez enmascarado. El paper justifica así la ausencia de `1/t`. La pérdida estándar de masked diffusion del §3.1 sí tiene `1/t`.
- **Lo que muestra el código y el paper no dice** (`ForCausalLM.forward`, rama `self.training`, L580-613): `t ~ U(0,1)` **por bloque** de `bd_size` posiciones, `p_mask = (1-1e-3)·t + 1e-3`; solo se enmascaran posiciones con label ≠ -100 (los tokens del prompt nunca se enmascaran); la vista complementaria usa `~mask_indices` exacto; ambas vistas se apilan en el batch. La pérdida la calcula `self.loss_function` de HF (L641). `ForCausalLMLoss` de transformers v4.53.1 desplaza los labels una posición y promedia sobre tokens no ignorados; esto implementa el token shift, pero que `self.loss_function` resuelva a `ForCausalLMLoss` en este modelo es `[no verificado]` (no se ejecutó), y el promedio contrasta con la suma del paper. [fuente: modeling.py; transformers v4.53.1 `loss_utils.py`]
- **Ablación** (Tabla 2, 1.5B): token shift ingenuo avg 41.3; "+pad" 42.2; "+pad + CM" 45.0. [reportado por los autores]
- El código de entrenamiento está en `v2/train_scripts/`; el issue #62 (según el título) pide el script de reproducción exacto, y #30 (respuesta en el issue) confirma que la máscara complementaria y la pérdida viven en el `modeling.py` de HF.

## Inferencia y decodificación

Función oficial: `Fast_dLLM_QwenForCausalLM.generate(self, input_ids, max_new_tokens=None, max_length=None, tokenizer=None, mask_id=151665, threshold=1, small_block_size=8, block_size=32, stop_token=151645, stopping_criteria=None, top_p=0.95, temperature=0, use_block_cache=False, return_dict_in_generate=False, output_scores=False, output_hidden_states=False, **kwargs)` en `modeling.py` L653-831 (reemplaza al `generate` de `GenerationMixin`; `**kwargs` traga en silencio argumentos desconocidos como `do_sample`, `eos_token_id`; `tokenizer` y `stopping_criteria` no se usan). La variante batcheada del eval es `batch_sample` en `v2/generation_functions.py`. [fuente: modeling.py; generation_functions.py]

**Flujo (por posición en el código)**

1. Prefill (L684-702): forward sobre `prompt[: len//32*32]` con `update_past_key_values=True`; llena el cache KV por bloque ("block-level cache" del paper). Si `len % 32 == 0`, el primer token de respuesta es el argmax del último logit del prefill (L698-699).
2. Por bloque (L706): se completan las posiciones faltantes hasta múltiplo de 32 con `mask_id` (`32 - prompt_length%32`; 31 máscaras si el bloque arranca con un token de commit).
3. Sub-bloques (L749-754): `small_block_size=8`, 4 sub-bloques por bloque, de izquierda a derecha; `start`/`end` definen la ventana de 8 posiciones (relativas al final de `x_t`).
4. Paso de denoising (L756-815): forward → desplazar logits → muestrear → elegir qué revelar.
5. Commit (L729-747): con el bloque lleno, un forward extra sobre el bloque con `update_past_key_values=True` actualiza el cache y su último logit da, por **argmax simple sin umbral**, el primer token del bloque siguiente (`next_token`, L745-746).
6. Corte (L707, L720-724, L760-763, L819-822): al aparecer `<|im_end|>` y quedar sin máscaras todo lo previo, se corta; el resultado se trunca después del primer `<|im_end|>`. El largo generado no es exactamente `max_new_tokens`: hay `max_new_tokens // 32` bloques, el primero parcial, y un token extra de commit al final `[hipótesis]` (derivado de leer el código, no ejecutado).

**Planner nativo (descripción en nuestro vocabulario, mapeo `[hipótesis]` según ADR-0001, provisional)**

- **Count rule = `threshold`:** `unmask_idx = (x1_p > threshold)` (estricto, L810) más "al menos uno": se fuerza el argmax de `x1_p` (L811-812). Entonces cada paso revela ≥1 posición.
- **Confianza** `x1_p` = probabilidad del token elegido `x_1` bajo `p_1t` (L805-807). Con `temperature=0` es `softmax(logits)` en el dtype del modelo, sin upcast a fp32 (L839-841); con `temperature>0` es la distribución recortada por top-p y renormalizada (L843-863).
- **Candidatas:** solo posiciones aún enmascaradas (`x1_p = -inf` en las demás, L808) **dentro del sub-bloque actual** (el `logits[:, start:end]`, L798/L776/L787). Esto es una restricción de ventana semi-autoregresiva de 8 posiciones, un eje que **no está** en nuestra taxonomía count × grouping.
- **Grouping rule ≈ `co-reveal`:** nada mira palabras ni vecinas; cualquier conjunto de posiciones por encima de τ se revela junto, incluidas piezas contiguas de una misma palabra. Una palabra que cruza un borde de sub-bloque (8) o de bloque (32) queda forzada a revelarse de izquierda a derecha en ese borde `[hipótesis]`.
- **Con `threshold=1` (default de `generate()`)** ninguna probabilidad supera 1, así que solo actúa el argmax forzado: 1 token por forward, equivalente a `top-k` con k=1 dentro del sub-bloque; el NFE del paso de denoising ≈ nº de tokens (+1 forward de commit por bloque) `[hipótesis]`, derivado del código.

**Tabla de defaults de `threshold` (no son consistentes):**

| Dónde | Valor |
|---|---|
| `modeling.py` `generate()` (L660) | 1 |
| `generation_functions.py` `batch_sample` (L27) y `mdm_sample_with_visualization` (L178) | 0.95 |
| `eval.py` constructor (L62) y README quickstart (`threshold=0.9`) | 0.9 |
| `eval_script.sh` (gsm8k, minerva_math, ifeval) | 1 (explícito) |
| MMLU/GPQA en `eval_script.sh` | no se pasa; sin efecto (loglikelihood, issue #38) |

Los resultados de calidad del paper (Tabla 1) son con **threshold=1** y bloque 32 / sub-bloque 8; el speedup se reporta con τ=0.9 (Fig. 4). Ambas cosas deben mantenerse separadas. [fuente: paper §4.1, A.4, §4.2; eval_script.sh]

**Cache.** Dos niveles, con nombres que se confunden:

- *Block-level cache* del paper = `past_key_values` (prefijo, siempre activo), actualizado solo en prefill y en el forward de commit. Exacto, porque la atención entre bloques es causal.
- *Sub-block cache* del paper = en el código `use_block_cache` (**default False**; no confundir con el block-level). Con `True` (L765-788): si la primera posición del sub-bloque sigue enmascarada se hace un forward del bloque entero (32 tokens) que refresca `block_past_key_values`; si no, el forward es solo del sub-bloque (8 tokens) y sobrescribe K/V en `replace_position` (sin máscara de atención, L493-494). Las demás posiciones del bloque usan K/V del último refresco, por lo que es una aproximación `[hipótesis]` (lo plantea el issue #83, abierto y sin respuesta); el paper reporta que no cambia la exactitud (Fig. 6a) y que acelera sobre todo con batch grande (bs 32) (§4.3). [fuente: modeling.py; paper §4.3]

**Dónde engancha un planner propio**

- **Sitio 1 (revelado por umbral), `modeling.py` L805-815.** Variables: `x_1` (token elegido), `p_1t`, `x1_p` (confianza, `-inf` fuera de máscara), `mask_idx[:, start:end]`, `unmask_idx`. Reemplazar L810-813 por una función `planner(x1_p, x_1, mask_idx_window, ...) -> unmask_idx`. Con `use_block_cache=False` el forward ya calcula las 32 posiciones y recién después se corta `logits[:, start:end]` (L798): ampliar la ventana a todo el bloque es cambiar `start/end` (costo cero). Con cache de sub-bloque no: el forward parcial calcula solo 8 posiciones.
- **Sitio 2 (primer token de cada bloque), L745-746:** argmax directo del forward de commit, sin umbral ni planner. Un planner que solo reemplace L805-815 deja esa posición sin planificar. Para comparar planners hay que decidir si se la trata como parte del planner o se la fija.
- Hay que copiar `generate()` al harness en vez de monkeypatchear: es una sola función con 4 puntos de forward.

**Conteo de NFE.** El código oficial no devuelve ningún contador. `nfe` en `mdm_sample_with_visualization` solo se incrementa en prefill y commit (L198, L242) y **nunca** en el forward de denoising, y no se devuelve (es un generador): no reutilizarlo. Hay que contar en los tres sitios de forward: (a) prefill (L685), (b) commit (L730), (c) cada paso de denoising (L767, L778 o L790). Con `use_block_cache=True` los forwards tienen costos distintos (32 vs 8 tokens vs prompt completo), por lo que además del NFE crudo hay que reportar un costo ponderado por tokens procesados o FLOPs, y tiempo de pared (AGENTS.md). Si se usa `output_scores=True`, `scores_list` recibe un tensor por forward (L694, L741, L801), pero con logits de forma distinta según el tipo y reteniendo todos en memoria `[hipótesis]`; mejor un hook sobre `forward`.

## Claims del paper

Todo "reportado por los autores". [fuente: paper v1, 30 sep 2025; solo existe v1] Todos los benchmarks son estándar (HumanEval, MBPP vía EvalPlus; GSM8K, MATH, IFEval, MMLU, GPQA vía lm-eval); el paper no declara su idioma y el model card lista `language: en`. No hay benchmark multilingüe ni en español. Evaluación con greedy; GPQA 5-shot, el resto 0-shot. [fuente: paper §4.1, A.4; README de HF]

- **Tabla 1** (threshold=1): 1.5B: HumanEval 43.9 (base) / 40.2 (plus), MBPP 50.0 / 41.3, GSM8K 62.0, Math 38.1, IFEval 47.0, MMLU 55.1, GPQA 27.7, promedio **45.0**; Qwen2.5-1.5B 44.3, Qwen2.5-1.5B-Nemo-FT 44.3. 7B: 63.4 / 58.5, 63.0 / 52.3, GSM8K 83.7, Math 61.6, IFEval 61.4, MMLU 66.6, GPQA 31.9, promedio **60.3**; Qwen2.5-7B 58.2, Qwen2.5-7B-Nemo-FT 59.6, Dream 57.6.
- **Velocidad (cada cifra con su base):** 2.54× vs Qwen2.5-7B-Instruct en A100 (Fig. 1a, abstract: "hasta 2.5×"); 2.6× con τ=0.9 vs τ=1 en GSM8K, 39.1 → 101.7 tokens/s, "caída mínima de exactitud" (§4.2, Fig. 4); vs AR con τ=0.9 y sub-block cache, hasta 1.5× (A100) y 1.8× (H100) a batch 64 (§4.2, Fig. 5). No se reportan velocidades por tamaño de modelo en tabla.
- **Tabla 3** (tamaño de sub-bloque en inferencia, 1.5B; sub-bloque 2/4/8/16/32): GSM8K 62.8/61.8/62.0/61.3/60.2; HumanEval 42.7/43.3/43.9/39.6/38.4; HumanEval+ 39.6/40.2/40.2/36.0/34.8. **Tabla 4** (tamaño de bloque en inferencia desalineado con el entrenamiento, bloque 2/4/8/16/32): GSM8K 53.2/56.8/58.5/59.7/60.2; HumanEval 37.8/43.3/43.3/38.4/38.4. Conclusión del paper: cambiar el bloque de inferencia degrada; el sub-bloque da granularidad sin romper la consistencia. (El texto cita dos veces "Table 4"; aquí se identifican por pie de tabla.)
- Todas las ablaciones son del 1.5B, en 3 o 4 benchmarks, un solo run, sin barras de error. El paper no reporta métricas de NFE ni de pasos.

## Requisitos y VRAM

- `trust_remote_code=True` obligatorio (`auto_map` a `modeling.py` / `configuration.py`). [fuente: config.json]
- Versiones de los autores: `transformers==4.53.1` (`requirements.txt` y `config.json`); Python 3.9 en el README y 3.10 en `requirements.txt`; torch 2.8.0+cu128 según un comentario en el issue #55. Con transformers más nuevos el código custom puede romper (usa `DynamicCache.__getitem__` y `key_cache`) `[hipótesis]`. [fuente: requirements.txt; README; issue #55]
- `modeling.py` importa a nivel de módulo `torch.nn.attention.flex_attention` (exige torch moderno, ≥2.5 `[hipótesis]`) y `einops`, que el README no lista en su `pip install`. `@torch.compile` solo se dispara al llamar (entrenamiento). Que importe en Windows con torch estable es `[no verificado]` (no hay torch instalado en esta máquina; instalarlo o bajar pesos cae en "preguntar primero" de AGENTS.md).
- flash-attn: no hace falta en inferencia (sdpa fijo, L237). [fuente: modeling.py]
- **dtype:** pesos publicados en bf16; los autores evalúan en `torch.bfloat16` (`eval.py` L81). En Turing (RTX 2060, sin bf16 nativo) hay que cargar en fp16. Riesgos `[hipótesis]`: (a) overflow en activaciones al convertir bf16→fp16 (primer chequeo: `isfinite(logits)`); (b) el softmax se calcula en el dtype del modelo sin upcast (L839), así que los cruces de umbral en fp16 (2060) y bf16 (4090) pueden no coincidir exactamente; sugerencia: castear logits a fp32 antes del softmax en el harness y registrar el dtype en el manifest. RMSNorm y RoPE sí operan en fp32 internamente (L267-271, L388-395).
- 2026-10-19: primeras corridas manuales en la 2060: fp16 corre y bf16 emulado también. En fp16 la salida en español parece peor que en bf16, pero con n = 1 prompt es `[hipótesis]`; si se confirma, la calidad debe medirse en bf16. Detalle en [[2026-10-19-ciro-fast-dllm-v2-first-runs]].
- **Estimaciones de VRAM `[hipótesis]`** (aritmética sobre config; no medidas):

| | 1.5B | 7B |
|---|---|---|
| Pesos fp16/bf16 | 1,543,714,304 × 2 B = 3.09 GB | 7,615,616,512 × 2 B = 15.23 GB |
| KV cache por token (28 capas × 2 × kv_heads × 128 × 2 B) | 28.7 KB (2048 tok ≈ 59 MB) | 57.3 KB (2048 tok ≈ 117 MB) |
| Logits del prefill (`logits_to_keep=0` calcula todas las posiciones del prompt) | 2048 tok × 151936 × 2 B ≈ 0.62 GB (×4 B: 1.24 GB, cota superior) | 2048 × 152064 × 2 B ≈ 0.62 GB |
| Logits por paso de denoising | 32 × vocab × 2 B ≈ 10 MB | ≈ 10 MB |

  6 GB (2060): 1.5B plausible (3.1 GB de pesos + logits + contexto CUDA); 12 GB: 1.5B holgado y 7B **no entra** en 16 bits (15.2 GB); 24 GB (4090): 7B entra con ~8 GB libres. Cuantizar queda excluido por el proyecto. Se puede reducir el costo del prefill pidiendo solo el último logit (`logits_to_keep=1`) en un harness propio.

## Trampas de implementación

- `generate()` tiene `threshold=1` por defecto: sin pasar `threshold`, hay un token por forward (§6). El README usa 0.9, `batch_sample` 0.95.
- Solo batch 1: `.nonzero()[0][1]` en el corte y `torch.multinomial(p_1t[0])` (L864). Con batch>1 y `temperature>0` el issue #64 reporta `IndexError`; el bug sigue en la revisión fijada (L864). Para batch está `batch_sample` (eval), no `generate`.
- `use_block_cache` no es el "block cache" del paper (ver §6) y es aproximado; compararlo entre planners solo con el mismo modo.
- `block_size ≠ 32` en `generate()`: los forwards dentro del bloque (L765-798) no pasan `block_size=` y heredan el default 32 de `forward` (L452, L572), por lo que la máscara usa bloques de 32 aunque se pida otro tamaño `[hipótesis]` (derivado del código, no ejecutado). El paper entrena solo a 32 (A.1) y la Tabla 4 muestra degradación con tamaños distintos: no variar el bloque; `small_block_size` sí es un parámetro de inferencia.
- Bordes de bloque anclados a la posición absoluta: `len(prompt) % 32` cambia el tamaño del primer bloque y qué cae en el primer sub-bloque; con prompts ≤ 32 tokens el prefill no corre y la posición 0 usaría un logit sin desplazar (L684-702, L775) `[hipótesis]`. Prompts de chat típicos superan 32 tokens.
- El primer token de cada bloque sale por argmax del commit, no del planner (§6).
- 2026-10-19: con un prompt de exactamente 32 tokens no hay prefill y el prompt no entra al contexto del primer bloque `[fuente: modeling.py L684-710]`; ver [[open-questions]].
- El corte por `<|im_end|>` espera a que no haya máscaras antes del primer EOS revelado, aunque el EOS esté lejos dentro del bloque; las posiciones posteriores al EOS no cuentan en la salida pero sí gastan forwards compartidos `[hipótesis]`.
- `generation_config.json` se ignora; `temperature`, `top_p` solo los toma el argumento de `generate()`.
- `config.pad_token_id`=151645 (= EOS) se usa como `padding_idx` del embedding (L402, L406), distinto del pad del tokenizer (151643). Importa solo si se re-entrena.
- Issue #81 (abierto, sin respuesta): con 1.5B, τ=0.9 y salidas de 20-30 tokens, el usuario no ve speedup frente al Qwen base; coherente con la explicación del propio usuario de que cada paso cuesta un forward de ventana de bloque y el paralelismo se degrada a ~1 token/paso, pero no está confirmado.
- Issue #38 (cerrado): cambiar `threshold` en MMLU no cambia el resultado; la respuesta en el issue dice que MMLU predice una sola letra por confianza. El comentario del issue #36 (de usuarios, no de los autores) discute que el cache de sub-bloque congela K/V de sub-bloques posteriores.
- Issue #55 (cerrado): fine-tuning con `block_size` 32 falla; el `block_size` del script de entrenamiento es el largo de contexto del empaquetado (2048 en el paper), no el bloque de difusión.

## Estado en el harness (2026-10-25)

- Adapter `src/dllm_planners/models/fast_dllm_v2.py`, claves `fast-dllm-v2-1.5b` y `fast-dllm-v2-7b` en `configs/models.yaml`. El 7B usa el mismo `modeling.py`, `configuration.py`, tokenizer y plantilla de chat que el 1.5B (byte-idénticos) [fuente: API de HF en ambas revisiones, comparado por un subagente, [[2026-10-24-large-model-adapters]]].
- Paridad con el `generate()` oficial: 1.5B 14 de 14 en fp16 (RTX 2060) [medido: [[2026-10-20-ciro-harness-gpu-parity]]]; 7B 15 de 15 en bf16 (NVIDIA L4) [medido: 2026-10-24, [[2026-10-25-ciro-gcp-l4-large-model-adapters]]].
- 7B en español (n = 2 prompts, τ 0,9): fluido, con palabras deformadas y duplicadas; ver [[H-001-co-reveal-broken-words]].
- Pesos del 7B: 15,23 GB en bf16 [fuente: `model.safetensors.index.json` @0661abf5]; memoria pico en la L4 sin medir todavía.

## Relevancia para nuestro proyecto

- **Rol:** el 1.5B es el modelo diario de Etapa 1 (observación de cómo se revelan tokens en español vs inglés) y el 7B su contraparte de Etapa 2 en la 4090. Son el mismo código, el mismo tokenizer y el mismo `generate()`: lo aprendido con el chico en el harness se traslada sin tocar nada, salvo dtype y VRAM. Que los hallazgos del 1.5B se trasladen al 7B es `[hipótesis]`, no una propiedad conocida.
- **Qué permite observar:** trazas por paso de confianza y posiciones reveladas con un planner `threshold × co-reveal` real y fácil de reemplazar (sitio 1); contrafactual de co-revelar (snapshot del estado de `x_t` y rama serializada) es viable porque el estado es `x_t` + `past_key_values` (+ `block_past_key_values` si se usa).
- **Regímenes:** es el régimen "bloques + τ + cache" que planeamos para Etapa 2, con la ventana de 8 como factor adicional que interactúa con los grupos (palabras cortadas por bordes de sub-bloque).
- **Limitaciones:** (1) habilidad en español desconocida: SFT con datos de idioma no reportado sobre una base Qwen2.5 cuyo soporte multilingüe no verificamos aquí; (2) el modelo es AR-friendly por construcción (token shift, bloques causales), así que su comportamiento de unmasking puede diferir de LLaDA/Dream, que son bidireccionales completos; (3) tokenizer distinto del de LLaDA (fertility no comparable sin remedir, ver [[fertility]]); (4) el paper no da NFE ni pasos, y su calidad principal se reporta sin decodificación paralela.

## No verificado / preguntas abiertas

- Si `self.loss_function` resuelve a `ForCausalLMLoss` en este modelo (token shift en entrenamiento) y si la reducción es promedio o suma.
- Si el modelo corre en fp16 en la 2060 sin NaN/inf y cuánto difieren los cruces de umbral de bf16 (4090). Torch no está instalado en esta máquina; no se ejecutó nada.
- Si `modeling.py` importa y corre en Windows (`flex_attention`, torch estable) y con qué rango de versiones de transformers.
- Cuánto afecta `use_block_cache` (aproximado) a las decisiones del planner frente a cache solo entre bloques.
- Habilidad real en español (generación, no benchmarks) y si el SFT incluye español (paper: no reportado). Soporte multilingüe de la base Qwen2.5: no leído su model card.
- Resolver la inconsistencia ~1B vs 3.15B/1.31B tokens (abstract vs A.1).
- Si el comportamiento con `block_size≠32` es el inferido de L765-798 (probar).
- Issues #62, #60 y #69 solo se conocen por el título (sin leer cuerpo).
- ~~Por qué el `vocab.json` de Dream difiere del de Qwen2.5~~: resuelto, difiere solo la serialización (mismo mapa token→id).
- Lo que importa para decisiones está consolidado en [[open-questions]]; la comparación con los otros modelos, en [[models-comparison]].

## Fuentes

- Paper: https://arxiv.org/abs/2509.26328 (HTML v1: https://arxiv.org/html/2509.26328v1; solo v1 al 2026-10-17).
- HF 1.5B: https://huggingface.co/Efficient-Large-Model/Fast_dLLM_v2_1.5B (API: https://huggingface.co/api/models/Efficient-Large-Model/Fast_dLLM_v2_1.5B; archivos `config.json`, `generation_config.json`, `tokenizer_config.json`, `special_tokens_map.json`, `added_tokens.json`, `modeling.py`, `configuration.py`, `chat_template.jinja`, `vocab.json`, `merges.txt`, `tokenizer.json`, README).
- HF 7B: https://huggingface.co/Efficient-Large-Model/Fast_dLLM_v2_7B (ídem).
- Código: https://github.com/NVlabs/Fast-dLLM/tree/main/v2 (`generation_functions.py`, `eval.py`, `eval_script.sh`, `requirements.txt`, README) y `https://github.com/NVlabs/Fast-dLLM/issues/{83,81,64,55,38,36,30}` (cuerpo leído); #62, #60, #69 solo título.
- Comparación de tokenizers: `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, `GSAI-ML/LLaDA-8B-Instruct`, `Dream-org/Dream-v0-Instruct-7B` (archivos de tokenizer en HF).
- transformers v4.53.1 `src/transformers/loss/loss_utils.py` (`ForCausalLMLoss`).
- Fondo interno: [[ref-dllm-resumen]] (§4, notas de lectura; no se usó como fuente de cifras aquí).
