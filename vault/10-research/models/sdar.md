---
type: model
id: sdar
status: draft
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [model, dllm, block-diffusion, qwen3]
stage: 2
hf_id: ["JetLM/SDAR-1.7B-Chat", "JetLM/SDAR-4B-Chat"]
hf_revision: ["14fcc4b796f05b9a11aa565b2353199af757d079", "56bca3c8d927410589a86e7996ee281b6764fa37"]
params_total: "2.03B (1.7B-Chat), 4.41B (4B-Chat), segun metadata safetensors"
params_active: "same (dense)"
paradigm: block-diffusion
origin: "converted from Qwen3-1.7B-Base / Qwen3-4B-Base (continued pretraining + SFT)"
tokenizer: "Qwen2/Qwen3 byte-level BPE (Qwen2Tokenizer)"
vocab_size: 151936
mask_token_id: 151669
context_length: 32768
license: "apache-2.0 (HF model cards); MIT (repos JetAstra/SDAR and Labman42/JetEngine)"
paper: "https://arxiv.org/abs/2510.06303"
code_url: "https://github.com/JetAstra/SDAR"
verified_against: [paper, code, config, model-card]
related: ["[[planner]]", "[[count-rule]]", "[[grouping-rule]]", "[[nfe]]", "[[fertility]]", "[[ref-dllm-resumen]]", "[[project-overview]]", "[[fast-dllm-v2]]", "[[dream-7b]]", "[[qwen3-0.6b-mdlm]]", "[[models-comparison]]", "[[ADR-0008-model-set]]"]
---

# SDAR (JetLM/SDAR-1.7B-Chat y 4B-Chat)

> Borrador escrito por un agente. Ningun humano lo reviso. Nada aca es `[medido]`: no corrimos el modelo. Los numeros del paper son "reportados por los autores".

## Resumen

SDAR convierte un LLM autoregresivo (Qwen3 base) en un modelo de block diffusion con ~50B tokens de continued pretraining (CPT) mas ~4B tokens de SFT, cambiando la mascara de atencion (block-causal) y el objetivo (NELBO por bloque). `[fuente: paper §3.1, §5.1.1]` Dentro de cada bloque (default 4 tokens) se revelan posiciones en paralelo; entre bloques es autoregresivo, con KV cache exacto. `[fuente: paper §3.2, §10.2]`
Para nosotros es un chequeo de robustez opcional: una segunda receta block-diffusion, distinta de Fast-dLLM v2, con tokenizer Qwen2-family y un planner propio de dos reglas (static / dynamic threshold). No es proxy de un modelo grande especifico. Hay una trampa fuerte de entorno: el codigo HF exige `flash_attn` (Ampere+), y no corre tal cual en la RTX 2060 (ver Requisitos).

## Identidad y versiones

| Item | Valor |
|------|-------|
| Modelo principal | `JetLM/SDAR-1.7B-Chat`, revision `14fcc4b796f05b9a11aa565b2353199af757d079` (2026-07-27) `[fuente: api HF /api/models, campo sha]` |
| Mencionado | `JetLM/SDAR-4B-Chat`, revision `56bca3c8d927410589a86e7996ee281b6764fa37` (2026-02-13). Ver trampa: su `modeling_sdar.py` en `main` es el de entrenamiento |
| Variantes de bloque | `-b8`, `-b16`, `-b32`, `-b64` para 1.7B, 4B, 8B y 30B-A3B. 1.7B: b8 `61c436af`, b16 `8ffce276`, b32 `2c83c05d`, b64 `e98192d1` `[fuente: api HF]` |
| Otros del mismo org | 8B-Chat, 30B-A3B-Chat, 30B-A3B-Sci, MDM-1.7B, SDAR-VL (no leidos) |
| Tipo | Solo Chat (SFT). No hay "Base" publicado para 1.7B/4B/8B (solo `30B-A3B-Sci-Base`) `[fuente: lista de modelos del org en HF]` |
| Licencia | HF: apache-2.0. Repo SDAR y JetEngine: MIT. Los Qwen3 base de origen: no verificado |
| Codigo | https://github.com/JetAstra/SDAR, commit `4c2749ba103448f45520e8411533710a1e66574d` (2026-07-29); JetEngine https://github.com/Labman42/JetEngine commit `bf8cb318...` (2026-04-12) |

Como se obtienen las variantes de bloque: CPT siempre con bloque 4; para b8..b64 se sube el bloque directamente en SFT. `[fuente: README GitHub, "Training Setup"; paper §1 dice que el bloque puede aumentarse con SFT minimo]` El bloque NO esta en `config.json` de ningun checkpoint leido: hay que pasarlo a mano (`block_length`). `[fuente: config.json 1.7B-b16 y b64, sin clave de bloque]`

## Arquitectura

Tabla de `config.json` de 1.7B-Chat (4B-Chat entre parentesis donde difiere). `[fuente: config.json]`

| Campo | Valor |
|-------|-------|
| Clase | `SDARForCausalLM` (custom code, `auto_map` -> `modeling_sdar.py`) |
| Capas | 28 (4B: 36) |
| hidden_size / intermediate_size | 2048 / 6144 (4B: 2560 / 9728) |
| Heads / KV heads / head_dim | 16 / 8 / 128 (4B: 32 / 8 / 128) |
| Normalizacion | RMSNorm eps 1e-6 + QK-norm (`q_norm`, `k_norm`) `[fuente: modeling_sdar.py:SDARAttention.forward]` |
| Activacion | SiLU (SwiGLU) |
| Posicional | RoPE, `rope_theta` 1000000, sin rope_scaling; `max_position_embeddings` 32768 |
| Embeddings atados | No (`tie_word_embeddings: false`) |
| dtype publicado | bfloat16 (safetensors BF16: 2,031,739,904 params; 4B: 4,411,424,256) `[fuente: api HF]` |
| vocab_size | 151936 (ids de tokenizer usados: 0..151669) |
| bias de atencion / sliding window | no / no |

`params_total` 2.03B vs el nombre "1.7B": el nombre sigue a Qwen3-1.7B (embeddings atados); aca `lm_head` va separado (151936 x 2048 = 311M). `[hipótesis]` (aritmetica nuestra; no leimos la config de Qwen3-1.7B).
`config.json` de 4B incluye `attn_implementation: "flex_attention"`, `use_cache: false` y campos de entrenamiento (`ep_size`, `use_deepep`, `micro_forward`): vestigios de la config de entrenamiento. `[fuente: config.json 4B]`

Diferencias con un transformer AR estandar:
- **Mascara block-causal.** Un token de un bloque atiende a todos los bloques anteriores y es bidireccional dentro de su bloque. En inferencia: `torch.tril` sobre bloques, expandido con `repeat_interleave` `[fuente: generate.py:block_diffusion_generate, L83-86]`. En entrenamiento: se concatenan secuencia ruidosa y limpia (2n x 2n); los bloques limpios usan atencion block-causal y los corruptos atienden a si mismos y a los limpios previos. `[fuente: paper §3.1; GitHub issue #28 confirma el 2n x 2n]`
- **Sin logit shift** (la posicion i predice el token i, no el i+1) y **sin attention-mask annealing** en la conversion. `[fuente: paper §3.1 y Fig. 1; issue #22, respuesta de los autores]`
- El forward recibe `store_kv` (kwarg): `True` guarda KV del bloque en el `DynamicCache`; `False` lo usa pero no lo guarda. `[fuente: modeling_sdar.py:SDARAttention.forward, L260-273]`
- Atencion en el modelo HF (revision 14fcc4b): si la mascara es toda `True` (decode) usa `flash_attn_func(causal=False)`; si no (prefill) usa `F.scaled_dot_product_attention` con mascara y `enable_gqa=True`. RMSNorm siempre via `flash_attn.ops.triton.layer_norm.rms_norm_fn`. `[fuente: modeling_sdar.py L49, L83-86, L275-298]`

## Tokenizer

- Familia: `Qwen2Tokenizer` (byte-level BPE, pre-tokenizer `Split` regex + `ByteLevel`), con clases custom `tokenization_qwen2*.py` via `auto_map` (requiere `trust_remote_code`). `[fuente: tokenizer_config.json, tokenizer.json]`
- Marca de inicio de palabra: prefijo `Ġ` (espacio byte-level) pegado a la primera pieza. Verificado codificando texto en español con la libreria `tokenizers` 0.23.3 sobre `tokenizer.json` (prueba puntual de quien escribe la nota, no registrada como experimento): `" información"` -> `ĠinformaciÃ³n`; `" inmediatamente"` -> `Ġin|medi|at|amente` (4 piezas); `"increible mente"` sin espacio inicial -> `incre|ÃŃ|ble|mente`. Caso a vigilar: tras `¿` el espacio se pega al signo (`ĠÂ¿`) y `cómo` queda `c|Ã³mo` sin `Ġ`, asi que una regla "pieza con `Ġ` = inicio de palabra" falla despues de `¿` y otros signos. `[hipótesis]` generalizacion; solo se probaron 3 oraciones.
- Mask token: id **151669**. Hay 3 strings distintos en los archivos: `tokenizer_config.json` -> `"<|MASK|>"` (en `added_tokens_decoder` y `mask_token`), pero `added_tokens.json` y `special_tokens_map.json` -> `"<MASK>"`. `[fuente: los tres archivos]` `tokenizer.json` NO contiene el id 151669 ni 151665-151668 (su vocab llega a 151664; `token_to_id("<|MASK|>")` devuelve `None` al cargarlo solo con `tokenizers`). `[fuente: tokenizer.json]` Que `AutoTokenizer` los incorpore desde `tokenizer_config.json` en runtime: `[no verificado]` (no instalamos transformers). Los autores confirman 151669 como mask id y que no choca con Qwen3 (issue #9). Recomendacion `[hipótesis]`: hardcodear 151669 y asertar su round-trip en el harness.
- Especiales: `<|endoftext|>` = 151643 es eos y pad; `bos_token: null`; `<|im_start|>`/`<|im_end|>` (151644/151645) del chat template ChatML; `<think>`/`</think>` 151667/151668. `config.json` dice `eos_token_id: 151643`; `generation_config.json` dice `[151645, 151643]`. `[fuente: config.json, generation_config.json, tokenizer_config.json]`
- Compartido con otros modelos de nuestro set: sí, con [[fast-dllm-v2]], [[dream-7b]] y [[qwen3-0.6b-mdlm]]: `vocab.json`, `merges.txt` y regex de pre-tokenización iguales; cambian el id y el string de la máscara y los especiales añadidos `[fuente: cotejo de archivos de HF en las revisiones fijadas, integración 2026-10-17]`. No comparte con LLaDA-8B ni LLaDA-MoE.
- Filas 151670..151935 de `lm_head`/embeddings no corresponden a ningun token del tokenizer; samplear sin recortar puede dar ids invalidos (ver issue #19 abajo).

## Entrenamiento

- **Receta principal (Qwen3 -> SDAR)**: CPT sobre un subset aleatorio de 50B tokens del corpus de 1T tokens ("general web, STEM, and code"), contexto 4096 con packed sequences; luego SFT con 4B tokens de instrucciones. Bases: Qwen3-1.7B/4B/8B/30B-A3B-Base. `[fuente: paper §5.1.1, §4.1]` Probaron presupuestos de 20B/30B/40B: funcionan con algo menos de calidad y menos flexibilidad para subir el bloque en SFT. `[fuente: paper §5.1.2 "Highly Efficient Adaptation"]`
- Todo el CPT usa datos "de calidad relativamente baja" de fuentes abiertas. `[fuente: paper §5.1.2; README]` Idiomas del corpus y proporcion de español: **no reportado**.
- Perturbacion: en CPT se enmascara toda la secuencia; en SFT el prompt queda limpio y se perturba la respuesta. Schedule lineal $\alpha_t = 1-t$, $t \sim U(0,1)$ (MDLM). `[fuente: paper §3.1, §2.2]` Si t se muestrea por bloque o por secuencia: no reportado.
- **Loss** (NELBO por bloque, paper Eq. 5, §2.3):

$$\mathcal{L}_{\text{blockwise}}(\theta)=\mathbb{E}_{x\sim p_{\text{data}},\,b\sim U[1,B],\,t}\left[-\frac{1}{t}\sum_{\ell=1}^{L'}\mathbf{1}[x_t^{b,\ell}=\text{[MASK]}]\;\log p_\theta\left(x_0^{b,\ell}\mid x_t^b,\,x^{<b}\right)\right]$$

  La Eq. 7 de §3.1 se escribe como esperanza de $\log P$ sin el peso $1/t$ ni el signo; es una notacion abreviada y la Eq. 5 es la forma completa. `[fuente: paper §2.3 y §3.1]`
- Aclaración de issue #33: en CPT toda la muestra entra a la loss (prompt + respuesta son labels). `[fuente: GitHub issue #33, respuesta de un autor]`
- Experimento controlado de §4: dos modelos de ~2B entrenados **desde cero** con 1T tokens, +100B de annealing, +4B SFT, luego convertidos a block diffusion con bloque 16. Estos NO son los checkpoints publicados. `[fuente: paper §4.1]` Discrepancia interna: §5 (intro) describe esos experimentos como "1.7B parameter model trained on 1T tokens"; §4.1 dice 2B. `[fuente: paper §4.1 vs §5]`
- Compute (GPU-horas, LR, batch): no reportado. Se menciona que el entrenamiento procesa version limpia y ruidosa, con velocidad efectiva ~la mitad de AR. `[fuente: paper §10.1]`

## Inferencia y decodificacion

**Funcion oficial (ruta HF)**: `generate.py:block_diffusion_generate` (repo JetAstra/SDAR, commit `4c2749ba`, sha256 `2855a9c3...`). Firma `[fuente: generate.py L58-72]`:

```python
block_diffusion_generate(model, prompt, mask_id, gen_length=128, block_length=8,
    denoising_steps=8, temperature=1.0, top_k=0, top_p=1.0,
    remasking_strategy='low_confidence_dynamic', confidence_threshold=0.85,
    eb_threshold=None, stopping_criteria_idx=None)
```

Defaults del CLI (`parse_args`) difieren: `block_length=4`, `denoising_steps=4`, `gen_length=20480`, `prompt_length=4096`, `eb_threshold=0.35`, dtype `float16`. `[fuente: generate.py L205-242]`

**Flujo.** Prefill de los bloques completos del prompt (`prefill_blocks = prompt_length // block_length`, L92-106, `store_kv=True`); para cada bloque restante, loop `for step in range(denoising_steps + 1)` (L119): forward de denoise con `store_kv=False` (L132), muestreo (L140), seleccion de posiciones, commit (L196). Cuando no quedan mascaras, un forward extra con `store_kv=True` (L123) guarda el KV del bloque y sale. El resto del prompt (si `prompt_length` no es multiplo del bloque) cae en el primer bloque de decode, junto a las mascaras. `[fuente: generate.py L92-129]`

**Selecciona posiciones: planner incorporado** (`remasking_strategy`, L147-194), en nuestro vocabulario (mapeo `[hipótesis]`, no verificado contra el paper de planners):

| Estrategia | count rule | grouping rule | Detalle |
|------------|-----------|---------------|---------|
| `low_confidence_static` | `top-k` con k = `num_transfer_tokens[step]` (reparte `block_length` en `denoising_steps` con resto en los primeros pasos, L49-54) | `co-reveal` (ciego a palabras) | Con bloque = pasos = 4: 1 token por forward. `[fuente: generate.py L160-166]`. El paper dice $\lceil B/T\rceil$ por paso `[fuente: paper §3.2]` |
| `low_confidence_dynamic` (default) | `threshold` con piso: revela todas las posiciones con `confianza > tau` si hay al menos `num_transfer_tokens[step]`; si no, las top-k | `co-reveal` | `[fuente: generate.py L168-179]`; paper §3.2 "Dynamic Low Confidence Remasking" |
| `sequential` | `top-k` fijo | orden izquierda a derecha dentro del bloque | L148-158 |
| `entropy_bounded` | umbral acumulado de entropia | `co-reveal` | Roto por lectura (ver trampas) |

La confianza es `x0_p`, la probabilidad del token **muestreado** (post temperatura/top-k/top-p), no la del argmax (`sample_with_temperature_topk_topp`, L29-46). El paper define confianza como la probabilidad del token mas probable. `[fuente: paper §3.2 vs generate.py L44]`

**Donde engancha un planner propio**: en `generate.py:block_diffusion_generate`, reemplazar la cadena `if remasking_strategy ...` (L147-194) por una funcion que devuelva `transfer_index` (bool `[1, block_length]`). Entradas disponibles ahi: `x0` (token propuesto por posicion), `x0_p` (su probabilidad), `mask_index` (posiciones aun enmascaradas), `cur_x` (bloque actual con prompt-tail y commits), `num_transfer_tokens[step]`, `logits`. El commit es `cur_x[transfer_index] = x0[transfer_index]` (L196). `[fuente: generate.py]` Para un grouping rule por palabra haria falta leer el prefijo `Ġ` de `x0` en cada posicion (la palabra se infiere de las predicciones, no de lo ya commiteado) y mirar tokens ya fijados a la izquierda, incluidos los del bloque previo. `[hipótesis]` Restriccion estructural: solo se pueden tocar las posiciones del bloque actual, asi que una palabra que cruza el borde de bloque no se puede serializar globalmente. `[hipótesis]`

**KV cache**: funciona en la ruta HF simple (`DynamicCache` + `store_kv`), exacto por la mascara block-causal; el paper lo describe como "mathematically identical" al de un AR. `[fuente: generate.py L77,101-137; paper §10.2]` No hace falta JetEngine para tenerlo. JetEngine (basado en nano-vllm, PagedAttention, CUDA graphs, TP) es para batch y throughput. `[fuente: README GitHub; JetEngine README]` El generate.py solo soporta batch 1. `[fuente: issue #5, respuesta de los autores]`

**Contar NFE** `[hipótesis]` (propuesta): envolver las 3 llamadas a `model(...)`: prefill (L101), denoise (L132), guardado de cache (L123). Por bloque: `n_denoise + 1` forwards; el `+1` es el forward de guardado, que el paper trata aparte (TGS usa $(\gamma+1)$, Eq. 13). La metrica del paper TPF = $\beta/\gamma$ (Eq. 15) **excluye** ese +1, aunque §5.2.1 la define como tokens generados / forwards totales. `[fuente: paper §5.2.1, §5.2.4 Eq. 11-15]` Hay que reportar ambos conteos. Los autores midieron TPF con `generate.py` (issue #9). En JetEngine el denoise y el cache-fill se tratan "de forma unificada" `[fuente: paper §10.2]`, asi que su NFE no es comparable sin inspeccionar el codigo (`[no verificado]`).

## Claims del paper

Todo "reportado por los autores" (paper v3, 18-oct-2025). Benchmarks en ingles y chino; el unico con componente multilingüe es MMMLU-lite, y el paper no dice que idiomas incluye (`[no verificado]`). No hay evaluacion en español.

- **Tabla 1 (§4.2), controlado, ~2B desde cero, bloque 16, static 16/16**: AR-2B-Chat vs AR-BD-2B-Chat (SDAR): MMLU 48.7 -> 50.9, MATH 29.9 -> 26.8, GSM8K 61.8 -> 59.4, HumanEval 42.1 -> 40.0, MBPP 44.4 -> 42.9, GPQA 26.3 -> 28.2; MDLM-2B-Chat queda por debajo (MATH 12.6, HumanEval 21.3).
- **Tabla 2 (§5.1.2), Qwen3 -> SDAR, greedy static, bloque = pasos = 4**, SDAR-1.7B vs Qwen3-1.7B† (mismo CPT+SFT, en AR): MMLU 62.9 (-0.9), GSM8K 80.1 (-1.0), Math500 63.2 (+1.2), HumanEval 61.6 (-4.3), MBPP 61.1 (-0.8), IFEval 43.4 (+0.1), GPQA-diamond 29.8 (+1.2), MMMLU-lite 40.9 (+4.2), CMMLU 60.2 (-0.5). 4B: MMLU 74.9, GSM8K 89.9, HumanEval 72.8.
- **Tabla 3 (§5.1.2)**: SDAR-8B MMLU 78.6 vs LLaDA-8B 65.9 y Dream-7B 69.5 (cifras de LLaDA/Dream citadas de sus papers).
- **Robustez al bloque y al umbral (§5.2.2, Figs. 3-4)**: los modelos chicos (1.7B, 4B) "exhiben sensibilidad significativa" al subir el bloque, con degradacion marcada para $B>4$; los grandes (8B, 30B-A3B) no. Barrido $\tau \in \{0.80, 0.85, 0.90, 0.95\}$. Esto afecta a nuestro caso: 1.7B/4B son el rango fragil.
- **Eficiencia (§5.2.3, Figs. 5-6)**: TPF crece monotonicamente con el bloque y con el tamaño del modelo; con $\tau$ la relacion es "no monotona y dependiente de la tarea" (umbral bajo puede bajar TPF por propagacion de error).
- **Throughput (§5.2.4, Fig. 7)**: SDAR-8B en LMDeploy, 1 H200, TGS maximo 6600 / 5510 / 4236 / 2520 / 1509 tok/s para bloques 4/8/16/32/64 (dinamico, $\tau=0.9$); la ventaja sobre AR cae al subir el batch.
- README: "SDAR-1.7B-Chat on par con Qwen3-1.7B-AR-SFT en la mayoria de benchmarks"; ">2x speedup" en 30B-A3B con dynamic, "con perdida de precision despreciable" (Fig. 1 README, no leida en detalle). La velocidad para 1.7B no esta separada en el README.

## Requisitos y VRAM

- `trust_remote_code=True` obligatorio (modelo y tokenizer). README: `transformers>=4.52.4`; `config.json` registra 4.52.4. HF discussion #1 (abierta) pide "remove LossKwargs", lo que sugiere incompatibilidad con transformers recientes: `[no verificado]`.
- **`flash_attn` es requisito duro en la ruta HF**: `modeling_sdar.py` hace `from flash_attn.ops.triton.layer_norm import rms_norm_fn` sin `try` (L49) y `SDARRMSNorm.forward` lo usa siempre; el decode llama `flash_attn_func`. Sin el paquete el modulo ni importa. `[fuente: modeling_sdar.py L49, L83-86, L280]` El README de flash-attention exige GPU Ampere, Ada o Hopper; para Turing remite a un fork aparte (`flash-attention-turing`). Sobre Windows: "linux; might work for Windows starting v2.3.2", sin wheels oficiales; en `setup.py` el extra de Triton para win32 es `triton-windows`. `[fuente: README flash-attention (commit 965c9212), setup.py]`
- Consecuencia para la **RTX 2060 (Turing, sm_75)**: la ruta HF oficial no deberia correr; `[hipótesis]` plan B: copia local parcheada de `modeling_sdar.py` (RMSNorm en torch, ya hay una version comentada en el archivo L87-94; decode via SDPA con la misma mascara, que ya es la rama de prefill). Equivalencia numerica y que `enable_gqa` exista en el torch instalado: sin verificar. Esa copia hay que versionarla con su hash y no tocar el archivo oficial.
- **RTX 4090 (Ada)**: FA2 soportado y bf16 nativo; es la unica ruta oficial plausible. `[hipótesis]` (sin probar).
- **JetEngine**: depende de flash-attn >= 2.5, `triton>=3`, `flashinfer-python`, `liger-kernel`; Python 3.10-3.12; usa CUDA graphs y TP. `[fuente: pyproject.toml y README de JetEngine]` Windows: `[hipótesis]` no viable; no lo necesitamos para planners.
- dtype: pesos en bf16; `generate.py` usa `float16` por default. Que fp16 no desborde en un modelo entrenado en bf16: `[no verificado]`. Comparar planners solo en fp16/bf16 sin cuantizar.
- **VRAM `[hipótesis]`** (aritmetica a partir de config.json; sin medir):
  - Pesos fp16/bf16: 1.7B 2.03e9 x 2 = 4.06 GB; 4B 4.41e9 x 2 = 8.82 GB.
  - KV cache por token = capas x 2 x kv_heads x head_dim x 2 B: 1.7B 114,688 B (4096 tokens: 0.47 GB); 4B 147,456 B (4096 tokens: 0.60 GB).
  - Logits: 151936 x 2 B = 0.30 MB por posicion en fp16. En decode son solo `block_length` posiciones (despreciable). **En prefill `generate.py` no pasa `logits_to_keep`, y el default 0 equivale a `slice(0, None)`**: se materializan logits de todo el prompt (512 tokens: 156 MB; 4096: 1.24 GB en fp16). `[fuente: modeling_sdar.py:SDARForCausalLM.forward]`
  - `block_diffusion_attention_mask` es un tensor float32 de `total_length^2` en GPU (`torch.ones` sin dtype): con `gen_length=20480` (default del CLI) son ~1.7 GB solo para la mascara. Con `gen_length` 256-1024 es despreciable. `[fuente: generate.py L83-86]`
  - 6 GB (RTX 2060): 1.7B entra con prompts y generacion cortos (pesos 4.06 GB + contexto CUDA + KV); 4B no entra en fp16. 12 GB: 4B entra (8.8 GB + KV + logits). 24 GB: 4B comodo en bf16; 8B no leido (no verificado).

## Trampas de implementacion

- **`generate.py` (commit `4c2749ba`) no corre tal cual, por lectura (no ejecutado)**: `parse_args` usa `args` (L243, L247) antes de definirlo (falta `args = parser.parse_args()`), asi que deberia lanzar `NameError`. Hay que parchear una copia.
- **`entropy_bounded` roto, por lectura**: no inicializa `transfer_index` en esa rama (L180-190) y calcula "entropia" sobre `x0_p`, que es la probabilidad del token muestreado por posicion (`[batch, block]`), no una distribucion sobre el vocabulario. No usar.
- **El default no es confidence-argmax**: `temperature=1.0` muestrea; la confianza es la del token muestreado. `generation_config.json` (temp 0.6, top_k 20, top_p 0.95) no se usa en generate.py salvo para los eos ids. `[fuente: generate.py, generation_config.json]`
- **"Greedy" de los autores es `top_k=1`** con temperatura > 0 (JetEngine no admite 0), static, bloque=pasos=4 (issue #1, respuesta de un autor). `[fuente: issue #1]` En `generate.py`, `top_k=1` deja la distribucion one-hot y entonces `x0_p = 1.0` en todas las posiciones: el ranking por confianza queda empatado y `torch.topk` decide por desempate. `[hipótesis]` por lectura del codigo; no ejecutado. Para planners propios, calcular la confianza como `softmax(logits).max()` aparte del muestreo.
- **El bloque no esta en la config**: cargar un `-b16` y correr con `block_length=4` no da error y degrada en silencio. Pasar el bloque del checkpoint. Para el modelo default los autores advierten que bloque/pasos distintos de 4 dan "output could be weird" (issue #1). `[fuente: issue #1]`
- **Thresholds inconsistentes**: funcion 0.85; README JetEngine 0.9; paper barre 0.80-0.95 y usa 0.9 en throughput. Fijar el nuestro explicitamente.
- **Piso del conteo**: en dynamic nunca se revelan menos de `num_transfer_tokens[step]` (1 si bloque=pasos), distinto de "al menos 1" generico; con bloque 8 / pasos 4 el piso es 2. `[fuente: generate.py L108, L174-179]`
- **EOS**: el chequeo de stop ocurre al final de cada bloque (L199); el texto posterior al EOS dentro del mismo bloque queda en la salida. La salida decodificada se limpia con `replace('<|MASK|>', '')` (L316). Truncar nosotros. El mask id nunca se excluye del muestreo: `[hipótesis]` el modelo podria predecir `<|MASK|>` y dejar una posicion sin resolver; no verificado si pasa.
- **Revision HF**: el commit `97cf0dc9` (2026-02-13) de 1.7B-Chat metio atencion FlexAttention en inferencia y rompio (issue #37: `'Tensor' object has no attribute 'BLOCK_SIZE'`); se arreglo en `14fcc4b7` (2026-07-27). Pinear. `[fuente: issue #37 y diff de modeling_sdar.py]` **4B-Chat `main` (`56bca3c8`) todavia es el archivo de entrenamiento**: usa `fused_flex_attention`, importa `einops` y `.fused_linear_diffusion_cross_entropy` (archivo que no esta en el repo HF) y `TransformersKwargs`. `[fuente: diff de modeling_sdar.py 1.7B vs 4B]` Por lectura, la ruta de inferencia HF de 4B en `main` no deberia andar; el commit `d8a00c3e1f` (2025-10-21) tiene `flash_attn_func` y `store_kv`. `[hipótesis]` no probado.
- Static con bloque 32 muy lento (issue #35, abierto, sin respuesta). Batch >1 no soportado en `generate.py` (issue #5). JetEngine: deadlocks reportados con `max_active > 8` (issue #14) y `invalid multinomial distribution` por ids fuera de vocab (issue #19; sugerencia de un autor: `top_p<1` y `top_k>0`).
- Sin `generate` AR: `SDARForCausalLM` hereda `GenerationMixin`, pero `model.generate` seria AR y no sirve; usar siempre el loop de bloques.

## Relevancia para nuestro proyecto

- **Rol**: chequeo de robustez opcional de Stage 2. Segunda receta block-diffusion (conversion desde AR con block-causal) contra Fast-dLLM v2; sirve para ver si el ranking de planners se sostiene fuera de un solo modelo. No es proxy de un modelo grande. `[hipótesis]`
- **Que permite observar**: el planner por default ya es la combinacion `threshold` (con piso) x `co-reveal`; los otros (`word-serial`, `one-per-word`, etc.) se enchufan en un solo lugar (L147-196). TPF y NFE con y sin el forward de guardado. Efecto de bloque 4 vs 8/16/32/64 con checkpoints equivalentes.
- **Limites**: (1) español desconocido; el corpus de CPT es "web, STEM, code" sin idiomas ni proporciones y los benchmarks no incluyen español, asi que la fertility de `inmediatamente` (4 piezas) es medible pero la calidad en español no esta soportada por nada leido. (2) Con bloque 4 y pasos 4, el margen es chico: maximo 4 tokens por forward; los planners se diferencian solo cuando se revela mas de uno. `[hipótesis]` (3) Las palabras largas cruzan bordes de bloque, donde el planner no puede mirar hacia adelante. (4) 1.7B/4B son los tamaños mas sensibles al bloque (§5.2.2). (5) Setup fragil: flash-attn en Turing/Windows, 4B `main` roto, `generate.py` con errores. El 4090 es la ruta realista.
- Prioridad sugerida: baja hasta que haya resultados en LLaDA/Dream/Fast-dLLM v2.

## No verificado / preguntas abiertas

- Que `AutoTokenizer` cargue 151669 como `mask_token` (tokenizer.json no lo trae; hay `<MASK>` vs `<|MASK|>`).
- Ejecucion real de `generate.py` (con el parche de `args`) y del plan B sin flash-attn; equivalencia numerica con la ruta oficial.
- Como JetEngine calcula la confianza bajo `top_k=1` y como cuenta forwards.
- Si `transformers` reciente rompe `modeling_sdar.py` (`LossKwargs`).
- Idiomas de MMMLU-lite y del corpus de CPT; capacidad en español de SDAR.
- Si `t` se muestrea por bloque o por secuencia en entrenamiento; compute total.
- ~~Tokenizer identico (vocab y merges) al de Fast-dLLM v2~~: verificado (ver Tokenizer); falta solo confirmar qué carga `AutoTokenizer` para la máscara (primera pregunta de esta lista).
- 8B-Chat y 30B-A3B: no leidos (config, revisiones).
- Fig. 1 y tablas del README son imagenes: no cotejadas.
- Discrepancia 2B vs 1.7B en el paper (§4.1 vs §5).

## Fuentes

- Paper: https://arxiv.org/abs/2510.06303 (v3, 18-oct-2025; leido en https://arxiv.org/html/2510.06303v3)
- Codigo: https://github.com/JetAstra/SDAR (`generate.py`, README, issues #1, #5, #9, #14, #19, #22, #28, #33, #35, #37)
- JetEngine: https://github.com/Labman42/JetEngine (`pyproject.toml`, README)
- HF: https://huggingface.co/JetLM/SDAR-1.7B-Chat y https://huggingface.co/JetLM/SDAR-4B-Chat (`config.json`, `generation_config.json`, `tokenizer_config.json`, `special_tokens_map.json`, `added_tokens.json`, `tokenizer.json`, `modeling_sdar.py`, README); API https://huggingface.co/api/models/JetLM/SDAR-1.7B-Chat
- flash-attention README y `setup.py`: https://github.com/Dao-AILab/flash-attention
- Qwen3 report (base de origen, no leido): https://arxiv.org/abs/2505.09388
