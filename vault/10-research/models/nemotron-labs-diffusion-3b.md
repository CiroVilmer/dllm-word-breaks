---
type: model
id: nemotron-labs-diffusion-3b
status: draft
created: 2026-11-28
updated: 2026-12-01
author: ciro
written_by: claude-code
tags: [model, dllm, block-diffusion, nemotron, ministral3, tri-mode]
stage: both
hf_id: ["nvidia/Nemotron-Labs-Diffusion-3B"]
hf_revision: ["0d51902da1f8869f83413ce642fab402fa5641e0"]
params_total: ["3.83B"]
params_active: ["3.83B"]
paradigm: block-diffusion
origin: "converted from Ministral 3 base models: 1T tokens AR + 300B joint AR-diffusion, then SFT 45B tokens [fuente: paper §5.1-5.2]"
tokenizer: "byte-level BPE propio (no Qwen), marca de inicio de palabra Ġ, 131072 ids"
vocab_size: [131072]
mask_token_id: 100
context_length: "max_position_embeddings 262144 (config); entrenado a 4096 en pretraining y 16k en SFT (paper §5.1-5.2)"
license: "nvidia-nemotron-open-model-license (cardData: other)"
paper: "https://arxiv.org/abs/2607.05722"
code_url: "https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-3B/tree/0d51902da1f8869f83413ce642fab402fa5641e0"
verified_against: [paper, code, config, model-card]
related: ["[[models-comparison]]", "[[fast-dllm-v2]]", "[[planner]]", "[[nfe]]", "[[fertility]]", "[[open-questions]]", "[[ADR-0007-claims-and-evidence]]", "[[ADR-0008-model-set]]", "[[nemotron-labs-diffusion-paper]]", "[[2026-11-26-nemotron-language-curve-design]]", "[[2026-11-25-nemotron-next-steps]]", "[[2026-11-28-nemotron-smoke]]"]
---

# Nemotron-Labs-Diffusion-3B

> Convención de la nota: `[fuente: ...]` = leído por quien escribe en el paper (arXiv 2607.05722 v1; sección, tabla o ecuación), en el código remoto del revisión fijada (archivo y líneas) o en los archivos de HF. `[derivado: ...]` = cuenta o inferencia sobre lo leído, sin ejecutar. `[medido: ...]` = corrida nuestra enlazada, no revisada por una persona. `[hipótesis]` = inferencia sin verificar. `[no verificado]` = no se pudo abrir o probar. Las cifras del paper son "reportadas por los autores". Lo que ninguna fuente dice es "no reportado". Ninguna cifra de esta nota fue revisada por una persona todavía.
>
> Abreviaturas de líneas: **MND** = `modeling_nemotron_labs_diffusion.py`, **MIN** = `modeling_ministral.py`, **CFG** = `configuration_nemotron_labs_diffusion.py`, todos del revisión `0d51902d`.

## Resumen

Nemotron-Labs-Diffusion-3B es un LM de 3.83B parámetros (BF16) de NVIDIA que usa **los mismos pesos** en tres modos: AR, difusión por bloques y self-speculation [fuente: README; paper §1, §3]. Cambia solo la máscara de atención del forward (un flag por capa). Para nosotros es el ancla del experimento A: el mismo modelo decodificado en AR y en difusión, sin cambiar pesos. El paper no reporta lista de idiomas de entrenamiento ni benchmarks multilingües para el 3B [fuente: paper §5-6]. Corre en bf16 con transformers 4.57.6 en la L4 [medido: check_env, 2026-11-28]. Los pesos no entran en la GPU de 6 GB del portátil [derivado]. Su tokenizer no es el de Qwen: la fertility del español hay que medirla con este tokenizer [medido: token_cost].

## Identidad y versiones

| Campo | Valor | Fuente |
|---|---|---|
| HF id | `nvidia/Nemotron-Labs-Diffusion-3B` | README |
| Revisión (sha) | `0d51902da1f8869f83413ce642fab402fa5641e0` | `/api/models/...`, campo `sha` (coincide con el directorio de caché) |
| Parámetros | 3 831 659 520 (BF16) | `safetensors` de la API; ver derivación abajo |
| Pesos | un solo `model.safetensors`, 7 663 347 000 bytes (7.14 GiB) | listado del árbol del revisión |
| Licencia | NVIDIA Nemotron Open Model License (cardData `license: other`) | README, cardData |
| Código remoto | `modeling_nemotron_labs_diffusion.py`, `modeling_ministral.py`, `configuration_nemotron_labs_diffusion.py` | listado del revisión |
| Familia reportada | 3B, 8B y 14B; base, instruct y VLM | [fuente: paper Abstract, §5] |

- **Derivación de parámetros** [derivado de config.json, aritmética exacta]: 26 capas × (atención 31 457 280 + MLP 84 934 656 + 2 normas de 3072) + embedding 131072 × 3072 + cabeza de difusión 131072 × 3072 (no atada, `tie_word_embeddings: false`, MND L182) + norma final 3072 = 3 831 659 520, igual al total de la API. El "3B" es el nombre; la suma real incluye 0.81B de embedding y cabeza.
- **Peso en disco:** 7.66 GB decimales. El plan `docs/plans/2026-11-27-nemotron-experiment.md` (Global Constraints) dice 7.76 GB: hay que corregirlo [derivado de la API].
- **Variante del repo:** el paper distingue base e instruct por tamaño, y la fila de 3B de la Tabla 7 es la instruct [fuente: paper Tabla 7]. El repo no declara cuál es. Tiene `chat_template.jinja` y el README muestra chat [hipótesis: instruct] [no verificado].
- El repo también trae `linear_spec_lora/` (adapter de 95 MB), que el README usa para self-speculation con LoRA [fuente: listado del revisión; README]. Nuestro código no lo carga.

## Arquitectura

Desde `config.json` (todos los valores leídos):

| Campo | Valor |
|---|---|
| `num_hidden_layers` | 26 |
| `hidden_size` | 3072 |
| `intermediate_size` / `hidden_act` | 9216 / silu (SwiGLU), `mlp_bias` false |
| `num_attention_heads` / `num_key_value_heads` | 32 / 8 (GQA 4:1) |
| `head_dim` | 128 |
| Normas | RMSNorm, `rms_norm_eps` 1e-5 |
| Posiciones | RoPE `rope_theta` 1e6; `rope_type` yarn, factor 16 sobre `original_max_position_embeddings` 16384, `beta_fast` 32, `beta_slow` 1, `mscale` 1, `mscale_all_dim` 1 |
| Escala de consulta por posición | `llama_4_scaling_beta` 0.1: factor = 1 + 0.1·log(1 + ⌊pos/16384⌋), igual a 1 para pos < 16384 [derivado de MIN L104-106] |
| `max_position_embeddings` / `sliding_window` | 262144 / null |
| Embeddings | no atados; `diffusion_head` = `nn.Linear(3072, 131072, bias=False)` (MND L182) |
| `attn_implementation` / dtype publicado | sdpa / bfloat16 |
| `block_size` / `dlm_paradigm` | 32 / `"bidirectional"` |

- **Qué cambia frente a un decoder AR estándar:** una segunda cabeza lineal sobre el mismo hidden state (`diffusion_head`, MND L300) y un flag por capa `self_attn.diffusion_lm` [fuente: MIN L127, L168-192]. Con el flag en True, la atención no recibe máscara y usa `is_causal=False` sobre la cache más la entrada: bidireccional sobre todo lo que se le pase. Con False, causal (MIN L181-192).
- **Atención por bloques en inferencia:** dentro de un bloque de 32 consultas la atención es bidireccional; hacia los bloques anteriores ve la cache (solo el prefijo ya confirmado); no ve bloques futuros. Es una consecuencia de qué entra en la cache, no una máscara explícita [derivado de MND L422-511; paper §2.1 y Fig. 3].
- **Máscara de entrenamiento por bloques** (`NemotronLabsDiffusionFlexAttention.compute_block_mask`, MND L56-92): solo se usa si `dlm_paradigm == "block_diff"` (MND L172-173). El config publicado usa `"bidirectional"`: ver Trampas, punto 8.

## Tokenizer

- **Familia:** BPE byte-level propio. `tokenizer.json`: modelo BPE de 131072 entradas, 269 443 merges, pre-tokenizer con regex y ByteLevel, decoder ByteLevel [fuente: tokenizer.json]. No es Qwen (los modelos Qwen2.5 del set tienen 151 936 a 152 064 filas de embedding) [derivado].
- **Especiales** [fuente: tokenizer.json `added_tokens`, tokenizer_config.json]: `<unk>` 0, `<s>` 1 (BOS), `</s>` 2, `[INST]` 3, `[/INST]` 4, `[AVAILABLE_TOOLS]` 5 a `[TOOL_CALLS]` 9, `<|im_start|>` 10, `<|im_end|>` 11 (EOS), `<SPECIAL_99>` 99, `<SPECIAL_100>` 100 (máscara), `<SPECIAL_101>` 101.
- **Máscara:** id 100, string `<SPECIAL_100>`. `tokenizer.mask_token` es None: el id hay que pasarlo a mano. Nuestro loader lo verifica (`src/dllm_planners/models/nemotron.py` L77, L283).
- **EOS y pad:** EOS = `<|im_end|>` = 11 (`generation_config.json`, `tokenizer_config.json`, config). Pad: ninguno (`pad_token_id` null en el config y sin `pad_token` en el tokenizer). Nosotros rellenamos con 0 (`<unk>`) bajo máscara de atención propia [fuente: config; nuestro código, `nemotron.py` L40].
- **Inicio de palabra:** `Ġ` (U+0120). 74 417 entradas del vocabulario empiezan con `Ġ`; ninguna con `▁` [medido: conteo sobre tokenizer.json, esta sesión].
- **Casos de borde** [medido: prueba ad hoc con `AutoTokenizer` del snapshot fijado, 2026-11-28; no guardada en el repo]:
  - `¿Cómo estás?` → `Â¿` · `CÃ³mo` · `ĠestÃ¡s` · `?`: el signo inicial y la primera palabra no llevan `Ġ`.
  - `Hola, ¿qué tal?` → `H` · `ola` · `,` · `ĠÂ¿` · `quÃ©` · `Ġtal` · `?`: el espacio antes de `¿` queda pegado al signo y `qué` no lleva `Ġ`.
  - `Línea\nsiguiente` → `L` · `ÃŃ` · `nea` · `Ċ` · `s` · `igu` · `iente`: tras salto de línea no hay `Ġ`; `í` es un token de 2 bytes completo en estos ejemplos.
  - Consecuencia [hipótesis de diseño]: una regla de límites de palabra basada solo en `Ġ` falla en la primera palabra, tras `¿` y tras salto de línea. Hace falta offsets de caracteres sobre el texto reconstruido.
- **Fertility en español** [medido: `results/nemotron/token_cost/token_cost.md`, 250 pares MGSM, no revisado]: tokens(es)/tokens(en) = 1.158 (IC95 1.141-1.174); te = 2.074. Con el tokenizer de Qwen2.5 el mismo cociente para es es 1.269. Son cocientes dentro de cada tokenizer: no comparan costos absolutos.

## Entrenamiento

Todo lo de esta sección viene del paper, §5 y §2; el paper describe la familia base sin desglose por tamaño [fuente: §5.1].

- **Origen:** los modelos base Ministral 3 [fuente: §5.1, ref. [21]]. Qué checkpoint de Ministral 3 corresponde al 3B no se dice [no verificado].
- **Etapa 1 (AR puro, α = 0):** 1T tokens; LR 1e-5 a 3e-6 (WSD), AdamW con weight decay 0.1; batch global 512; secuencia 4096; 256 H100 [fuente: §5.1; Ec. 3 con α = 0 en §2.1].
- **Etapa 2 (AR + difusión, α = 0.3):** 300B tokens [fuente: §5.1].
- **SFT (instruct):** 45B tokens del dataset de la ref. [24]; batch 256; secuencia 16k; LR 2.5e-6 a 2.5e-7 (WSD); α = 0.3 durante todo el SFT; sin enmascarar el prompt, la pérdida solo cae sobre la respuesta [fuente: §5.2].
- **Objetivo:** L = L_AR + α·L_diff (Ec. 3). L_AR es next-token (Ec. 1). L_diff es denoising bloque por bloque con peso 1/t sobre los tokens enmascarados (Ec. 2). α = 0.3 se elige para alinear las magnitudes de ambas pérdidas [fuente: §2.1]. La Fig. 3 muestra la copia ruidosa junto a la copia limpia en la misma secuencia.
- **Promediado de pérdida:** global sobre tokens (Ec. 5), no por secuencia (Ec. 4) [fuente: §2.2]. También varía la tasa de enmascarado por rango DP [fuente: §2.2].
- **Ablación (Tabla 1, pretraining continuo de 25B tokens desde Ministral3-8B, §2.3; promedio de 6 benchmarks de código y matemática):** bloques 54.23; + pérdida global 56.35; + tasas por rango DP 57.06; + dos etapas 62.80; + pérdida AR 70.28 [fuente: Tabla 1]. Es el 8B, no el 3B.
- **Cómputo:** 256 H100 [fuente: §5.1, §5.2]. No hay FLOPs ni horas.
- **Idiomas: no reportado.** El paper no nombra la lista de idiomas del pretraining ni del SFT. Las tablas del 3B (Tabla 7) no tienen benchmarks multilingües. La única mención es la categoría `multilingual` de SPEED-Bench, con la mayor cota SOL (11.26×) [fuente: §6, texto y Tabla 4, análisis del 8B].
- **Sampler entrenado** (§3.2, Apéndice A): un transformer de 4 capas, 384 de dimensión, unos 4.8M de parámetros sobre el backbone 8B, entrenado con ~20M trayectorias del 8B [fuente: App. A]. No aparece en el código de este revisión (cero coincidencias de "sampler" en los tres archivos [derivado]). Para el 3B no se reporta.

## Inferencia y decodificación

### `generate` (difusión por bloques)

Firma en MND L380-391: `generate(prompt_ids, max_new_tokens, block_length, threshold=None, causal_context=True, temperature=0.0, eos_token_id=None, max_thinking_tokens=None, end_think_token_id=None)`, decorada con `@torch.no_grad()` (L379). Devuelve `(output_ids, nfe)`; el resultado incluye el prompt. El README llama `generate(prompt_ids, max_new_tokens=512, block_length=32, threshold=0.9, eos_token_id=...)`.

1. Prefill causal con difusión apagada y cache (MND L422-427). El prefill **no suma a `nfe`** (L424).
2. Semilla: argmax del último logit, que se fuerza en la posición 0 del primer bloque (L429-442). Greedy con `temperature = 0`.
3. Por bloque: 32 posiciones `[MASK]` a partir del fin del prompt, `block_start = prompt_len + k·32` (L445). No está alineado a múltiplos de 32 absolutos.
4. Denoise: forward del bloque con difusión encendida y `use_cache=False`. La cache no cambia y el bloque se recalcula en cada paso (L477-481; MIN L159-162). Suma 1 a `nfe` (L476).
5. Selección, `_get_transfer_index` (L835-861): `x0` = argmax del logit; `conf` = softmax(logits)[x0] (L845-846).
   - Sin `threshold` (default): reparto fijo con `_get_num_transfer_tokens` (L824-832). Con 32 pasos y 32 máscaras son 1 token por paso, elegido por confianza (top-k, L855). No es de izquierda a derecha.
   - Con `threshold`: el top-1 siempre se confirma. Los demás de la lista ordenada se confirman mientras `conf ≥ τ` (L856-860; se descartan solo los `<`).
6. Corte temprano dentro del bloque (L491-498): para si alguna fila tiene EOS y ninguna máscara antes de su primer EOS.
7. Commit forward: causal, difusión apagada, cache actualizada con el bloque (L502-511). Suma 1 a `nfe` (L511). El argmax de su último logit es la semilla del bloque siguiente (L513-519).
8. Parada: solo si **todas** las filas tienen EOS, devuelve el prefijo hasta el mayor primer EOS (L521-527). Con B = 1 es el primer EOS.

### `ar_generate` (AR)

MND L534-623. Firma: `ar_generate(prompt_ids, max_new_tokens=128, temperature=0.0, eos_token_id=None, ...)`. Pone `diffusion_lm = False` en todas las capas (L553-555) y **no lo restaura**. Prefill y un token por forward sobre la cache (L563-619), argmax sobre los logits crudos. `nfe` cuenta tokens generados (L581, L603-604). Devuelve `(output_ids, nfe)`.

### `linear_spec_generate` (self-speculation)

MND L627-798. No lo usamos. Borrador con difusión (con LoRA si está cargado) y verificación causal. Deja el flag en False al salir.

### Dónde engancha nuestro código

- `src/dllm_planners/models/nemotron.py`: `diffusion_mode` (L56-72) fija el flag y lo restaura también ante excepciones; `block_view` (L81-115) reproduce el argmax y la `conf` de L841-846; `NemotronAdapter` con `prefill` (L225), `forward_window` (L233, difusión encendida) y `after_window` (L250, difusión apagada con cache).
- El planner corre en el bucle único `src/dllm_planners/decoding/loop.py`, sobre las ventanas de bloque. El batch con padding está en `models/nemotron_batch.py`; la atención con padding, en `models/nemotron_attention.py`.
- AR: `src/dllm_planners/models/nemotron_ar.py` (`NemotronARAdapter`, hook `_last_logits` sobre `model.encoder` y `diffusion_head`).

### NFE

- Nuestro `counters.nfe_total` cuenta prefill, decodes y commits (`loop.py` L125; `types.py` L74-77).
- Difusión oficial: no cuenta el prefill, sí decodes y commits (MND L424, L476, L511). Por eso el test compara `nfe_total - prefill` (`tests/gpu/test_nemotron_gpu.py` L92-96).
- AR oficial: `nfe` = tokens generados, y eso coincide con los forwards incluido el prefill. El test compara `nfe_total` directamente (L115).
- Cada forward de decode y de commit procesa 32 consultas, pero el de decode recalcula el bloque contra el prefijo [derivado de MND L477-481, L504-509]. El costo ponderado por forward no es NFE (ver [[nfe]]).

## Claims del paper (reportados por los autores)

Fila 3B de la **Tabla 7** (instruct, página 13), promedio de 10 benchmarks (GPQA, IFEval, HumanEval, MBPP, Math500, GSM8K, AIME24, AIME25, MMLU, LCB-CPP) [fuente: paper Tabla 7]:

| Modelo | Modo | Avg Acc | Avg TPF |
|---|---|---|---|
| Nemotron-Labs-Diffusion-3B (Tri-Mode) | AR | 55.50 | 1.00 |
| | Diff. | 52.90 | 1.91 |
| | Linear SS (LoRA) | 55.00 | 4.36 |
| | Quad. SS | 55.80 | 5.42 |
| Qwen3-4B | AR | 53.23 | 1.00 |
| Ministral3-3B-Instruct-2512 | AR | 47.97 | 1.00 |
| Phi-4-mini-Instruct | AR | 49.20 | 1.00 |
| Llama-3.2-3B-Instruct | AR | 39.90 | 1.00 |

- §6.2: Linear SS con LoRA da +1.77 de accuracy sobre Qwen3-4B y 4.36× de TPF [fuente: §6.2; 55.00 - 53.23 = 1.77].
- **Tabla 6:** sin LoRA, TPF promedio del 3B = 3.81; LoRA suma 14.4% relativo [fuente: Tabla 6 y §6.1; 4.36 / 3.81 = 1.144].
- **Tabla 3** (8B instruct, distinto modelo): con la pérdida de difusión, Avg 63.18 → 63.61 e IFEval 71.66 → 68.65 [fuente: Tabla 3].
- Las cifras de velocidad del README (DGX Spark, GB200) son del 8B, no del 3B [fuente: README].
- **No reproducido por nosotros.** Estas cifras no pasaron por nuestro harness.

## Requisitos y VRAM

- `trust_remote_code=True` y carga con `AutoModel` (CFG `auto_map`; `configs/models.yaml`, clave `nemotron-labs-diffusion-3b`).
- transformers: el README pide `>=5.0.0` [fuente: README]. Nuestro entorno corre con **4.57.6** [medido: check_env --forward, 2026-11-28]. MND importa `torch.nn.attention.flex_attention` a nivel de módulo (L12), y el import funciona en ese entorno [medido].
- Sin flash-attn: `attn_implementation` sdpa (config; MIN L164-166).
- dtype: bf16 es lo publicado y lo que usamos. fp16 no probado [no verificado].
- **Pesos:** 7.14 GiB en bf16 [derivado]. No entran en la GPU de 6 GB del portátil.
- **Medido** [medido: vault/30-experiments/2026-11-28-nemotron-smoke.md, escrita por el lead, no revisada]: forward de check_env en la L4 con logits `(1, 13, 131072)` y pico de 7.16 GiB. Con 512 tokens nuevos y B = 64 el pico fue 15.7 GiB asignado en PARD y 13.4 GiB en AR. Entra en 24 GB, no en 12 GB [derivado de ese pico].
- **Logits completos:** el forward devuelve logits de todas las posiciones (MND L300). Con L = 4096 son 4096 × 131072 × 2 bytes = 1 GiB solo de logits [derivado].

## Trampas de implementación

1. **El modo por defecto es difusión.** `diffusion_lm` arranca en True (MND L169-170; MIN L127). Un `model(ids)` directo atiende bidireccional, no causal. Hay que usar `diffusion_mode` (nuestro) o los métodos del modelo.
2. **La rama de difusión no aplica máscara de atención.** MIN L168-178 pasa `None` con `is_causal=False`, así que el padding nunca llega a la atención. `nemotron_attention.py` lo resuelve con una función de atención registrada (`dllm_padded_sdpa`). Sin eso, un batch con padding cambia los logits.
3. **Flag del modo mal dejado.** `ar_generate` no restaura el flag (MND L553-555). `generate` lo deja en True (L427, L514). Nuestro `diffusion_mode` lo restaura en todos los caminos, incluido el de excepción.
4. **PAD:** `pad_token_id` null y sin pad en el tokenizer. Usamos 0 (`<unk>`) con máscara propia; las posiciones de pad no se atienden [nuestro código].
5. **NFE distinto según el camino** (ver NFE arriba). Comparar el `nfe` oficial sin cuidar el prefill da un corrimiento de 1.
6. **EOS:** `generate` corta solo cuando todas las filas tienen EOS (MND L521-527). El corte dentro del bloque se dispara con cualquier fila (L494, L497). Para NFE en paradas, la diferencia oficial − nuestro cae en {0, 1, 2}: 1 o 2 cuando el bloque termina por el stop y el bucle nuestro omite el commit o el denoise que el oficial sí corre [derivado del docstring de `NemotronAdapter`, `nemotron.py` L140-149, y del código]. Medido ±1: en bf16, nuestro NFE quedó 1 por encima del oficial en 1 de 4 prompts MGSM, con tokens idénticos [medido: docstring de `tests/gpu/test_nemotron_gpu.py`, corrida 2026-11-28 en head 954c54f]. La causa probable es un corrimiento numérico cerca del umbral [hipótesis, no aislada].
7. **Tokens idénticos en bf16 pero no siempre:** 30 de 32 prompts con 512 tokens idénticos en diffusion; las dos divergencias (tokens 44 y 299) desaparecen en fp32 (4 de 4 idénticos) [medido: [[2026-11-28-nemotron-smoke]], escrita por el lead, no revisada].
8. **`dlm_paradigm = "bidirectional"` no es el entrenamiento del paper.** En `forward` con `labels`, esa rama solo calcula la pérdida de difusión (MND L335-347). No hay término AR. El término AR con copia limpia y atención causal (Fig. 3) está en la rama `block_diff` (MND L283-304, L349-365), que el config publicado no selecciona. Quien reentrene con este código no obtiene la pérdida del paper. Si el checkpoint se entrenó por `block_diff` es [no verificado].
9. **`logits_to_keep` no existe.** `forward` no lo recibe como parámetro (MND L235-255); si se pasa, queda en `**kwargs` y se ignora. Los logits se calculan para todas las posiciones [derivado de MND L300 y MIN L391-401].
10. **RoPE yarn.** CFG L157-160 duplica `rope_scaling` para transformers 4.55 (`rope_config_validation`, L166). En 4.57.6 el `attention_factor` de yarn es `get_mscale(16,1)/get_mscale(16,1) = 1.0` (`modeling_rope_utils.py` L307-324, con `mscale = mscale_all_dim = 1`) [derivado]. El aviso de `rope_scaling` que pueda salir al cargar no lo capturamos [no verificado].
11. **Escala de consulta = 1 por debajo de 16384 posiciones** (MIN L104-106). Nuestro batch decoder rechaza lienzos más largos [`nemotron_attention.py`, docstring].
12. **`threshold=None` no es L2R.** Es 1 token por paso, ordenado por confianza (MND L824-832, L855). Para planners, el default oficial no es el "left-to-right" de la familia `threshold-prefix`.
13. **Mask id a mano.** `tokenizer.mask_token` es None. Pasar 100 explícito y verificar el string `<SPECIAL_100>` (`nemotron.py` L283).
14. **Plan con tamaño de pesos equivocado:** 7.76 GB en `docs/plans/2026-11-27-nemotron-experiment.md`; el archivo mide 7.66 GB.

## Relevancia para nuestro proyecto

- **Experimento A** (`vault/10-research/investigations/2026-11-26-nemotron-language-curve-design.md` §3): es/en con MGSM y FLORES+, en modo AR, L2R (`threshold-prefix` τ 1.0), PARD (τ 0.9) y top-k con k = 2 y 4 [fuente: diseño §3].
- **Ancla AR** (diseño §3.1): mismos pesos en AR y en difusión. Aísla la decodificación respecto del modelo. No es un AR puro: el término de difusión mueve el modo AR (Tabla 3, 8B). Además la base es Ministral 3, no Qwen, así que la diferencia con Fast-dLLM v2 mezcla modelo y decodificación [fuente: diseño §3.1; Tabla 3].
- **Ventana de planificación:** el top-k de Nemotron elige entre 31 posiciones del bloque; el de Fast-dLLM v2 entre 8 del sub-bloque [fuente: diseño §3; [[fast-dllm-v2]]].
- **Experimento B:** curva por idioma en MGSM (11 idiomas) con AR y PARD [fuente: plan, Global Constraints].
- **Hardware:** solo en la L4 de 24 GB. El portátil no entra [derivado].
- **Tokenizer:** no comparte vocabulario con los Qwen del set, así que la fertility no es comparable sin remedir [derivado; [[fertility]]].
- **Español:** el paper no lo reporta; el ratio de tokens es 1.158 [medido].

## No verificado / preguntas abiertas

- Si el repo es base o instruct (ver Identidad).
- Qué checkpoint de Ministral 3 es el origen del 3B, y cuántos tokens corresponden al 3B. El paper da cifras de la familia.
- Identidad y mezcla de datos del pretraining y del SFT: respondido en parte en [[2026-12-01-training-data-nemotron-fastdllm]]. [22] es Nemotron Nano 2 y [24] es Nemotron 3 Super; multilingual pesa 4,4-5,0 % en las mezclas de Nano 2. Qué mezcla usó NLD sigue sin estar publicado.
- Si el checkpoint se entrenó con `block_diff` (dual stream) o con la rama `bidirectional` del config.
- Sampler entrenado: no está en el código de este revisión; su versión para 3B no se reporta.
- Adapter `linear_spec_lora`: existe en el revisión, no lo probamos.
- Aviso de `rope_scaling` en nuestro entorno: sin log.
- La diferencia de ±1 en NFE: hipótesis numérica, no aislada.
- Calidad y velocidad del 3B: solo las reportadas por los autores; no reproducidas.
- fp16: no probado.
- Idiomas: sin datos del 3B.
- Si el "modo AR" equivale a un decoder AR entrenado solo con pérdida AR: no lo sabemos [no verificado].

## Fuentes

- **Paper:** arXiv 2607.05722 v1, PDF local leído con pymupdf: §1-3 (Ec. 1-5; Fig. 3; §3.1-3.3), §2.3 y Tabla 1, §5.1-5.2, §6.1-6.2 (Tablas 3, 6, 7), §6.3 (Tabla 8), Apéndice A. Tabla 4 solo por el texto. Referencias [22] y [24] no leídas. Apéndices B-C no leídos.
- **Código:** `nvidia/Nemotron-Labs-Diffusion-3B` @ `0d51902da1f8869f83413ce642fab402fa5641e0`. `modeling_nemotron_labs_diffusion.py` leído completo (871 líneas). `modeling_ministral.py`: L104-198 y L372-467 leídos; resto por grep. `configuration_nemotron_labs_diffusion.py`: campos de rope, tamaños y `block_size` por grep.
- **Config:** `config.json`, `tokenizer_config.json`, `special_tokens_map.json`, `generation_config.json` (web, mismo revisión). `tokenizer.json`: leído con json y probado con `AutoTokenizer`. `chat_template.jinja`: presente, no leído.
- **Model card:** README del revisión (web), leído completo.
- **HF API:** `/api/models/nvidia/Nemotron-Labs-Diffusion-3B` (sha, safetensors, cardData); listado del árbol del revisión.
- **transformers 4.57.6** (entorno principal): `modeling_rope_utils.py` L307-324.
- **Nuestros:** `src/dllm_planners/models/nemotron.py`, `nemotron_ar.py`, `nemotron_attention.py`; `src/dllm_planners/decoding/loop.py`, `types.py`; `configs/models.yaml`; `tests/gpu/test_nemotron_gpu.py`; `results/nemotron/token_cost/token_cost.md`; `docs/plans/2026-11-27-nemotron-experiment.md`; `vault/10-research/investigations/2026-11-26-nemotron-language-curve-design.md` §3 y §3.1.
- **Medidas que citamos de otras notas:** [[2026-11-28-nemotron-smoke]] (en escritura por el lead).
