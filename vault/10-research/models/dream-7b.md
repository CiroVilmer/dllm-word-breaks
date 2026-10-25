---
type: model
id: dream-7b
status: draft
created: 2026-10-17
updated: 2026-10-25
author: ciro
written_by: claude-code
tags: [model, dllm, full-diffusion, ar-initialized, qwen2-5]
stage: both
hf_id: ["Dream-org/Dream-v0-Instruct-7B", "Dream-org/Dream-v0-Base-7B"]
hf_revision: ["05334cb9faaf763692dcf9d8737c642be2b2a6ae", "6572adb5535263e4d1a337b56942ba48b6dee2a9"]
params_total: "7.62B"
params_active: "7.62B"
paradigm: full-diffusion
origin: "converted from Qwen2.5-7B (AR), shifted prediction"
tokenizer: "Qwen2.5 byte-level BPE (custom slow DreamTokenizer)"
vocab_size: 152064
mask_token_id: 151666
context_length: "no reportado en el paper; README: 2048; config.json: 131072"
license: "apache-2.0"
paper: "https://arxiv.org/abs/2508.15487"
code_url: "https://github.com/HKUNLP/Dream"
verified_against: [paper, code, config, model-card]
related: ["[[planner]]", "[[count-rule]]", "[[grouping-rule]]", "[[nfe]]", "[[fertility]]", "[[ref-dllm-resumen]]", "[[ref-extension-fastdllm]]", "[[project-overview]]", "[[fast-dllm-v1]]", "[[fast-dllm-v2]]", "[[llada-8b]]", "[[qwen3-0.6b-mdlm]]", "[[sdar]]", "[[models-comparison]]"]
---

# Dream 7B (Dream-v0-Instruct-7B)

> Borrador escrito por un agente a partir de fuentes primarias (paper v1, código remoto de HF, config, issues de GitHub). Nada de esto fue medido por nosotros. Ninguna persona lo revisó todavía; no debe alimentar decisiones ni el paper antes de esa revisión.

## Resumen

Dream 7B es un masked diffusion LM de 7B inicializado desde los pesos de Qwen2.5-7B (AR) y entrenado con una pérdida de difusión enmascarada reponderada por token (CART). Es de difusión completa: toda la ventana de respuesta empieza en `<|mask|>`, sin bloques ni KV cache. Para nosotros es el segundo dLLM de la Etapa 1 (junto con LLaDA), con atención bidireccional, predicción desplazada (shifted) y tokenizer Qwen2.5. Su planner por defecto (`alg="origin"`) no usa confianza; los tres `alg` con confianza existen pero tienen trampas numéricas (ver "Trampas de implementación"). Se carga con `trust_remote_code`, así que hay que fijar `revision=` también para el código.

## Identidad y versiones

| Campo | Valor | Fuente |
|-------|-------|--------|
| Instruct | `Dream-org/Dream-v0-Instruct-7B`, sha `05334cb9faaf763692dcf9d8737c642be2b2a6ae` (lastModified 2025-07-15) | `[fuente: HF API /api/models]` |
| Base | `Dream-org/Dream-v0-Base-7B`, sha `6572adb5535263e4d1a337b56942ba48b6dee2a9` | `[fuente: HF API]` |
| Código GitHub | `HKUNLP/Dream`, main `31f94a60d187e3fd481fee3bbc2c732eb94a879c` (las URLs de issues redirigen a `DreamLM/Dream`) | `[fuente: gh api]` |
| Licencia | Apache-2.0 (HF y GitHub) | `[fuente: tags HF, LICENSE]` |
| Parámetros | 7.615.616.512 (7,62B): `total_size` 15.231.233.024 B en bf16 dividido por 2, y recalculado desde config.json (coinciden) | `[fuente: model.safetensors.index.json]` + cálculo propio |
| Variantes | Base (pretrain) e Instruct (SFT). Código y tokenizer idénticos entre ambos (md5 de `modeling_dream.py`, `generation_utils.py`, `configuration_dream.py`, `tokenization_dream.py`, `tokenizer_config.json`); `config.json` difiere solo en `_name_or_path` | cotejo md5 propio de archivos HF |

- El modelo y su `diffusion_generate` viven solo en el repo de HF (código remoto). `src/diffllm/gen_utils.py` del repo de GitHub contiene `q_sample` (ruido de entrenamiento) y helpers de sampling, no el loop de generación `[fuente: GitHub src/diffllm/gen_utils.py]`.
- Un reporte de que Base e Instruct tenían pesos idénticos (issue #67) se cerró como problema de la máquina del reportante; un autor obtuvo 339 parámetros distintos `[fuente: issue #67]`.
- El mismo equipo publicó Dream-Coder y DreamOn; no se cubren acá `[fuente: README GitHub, News]`.

## Arquitectura

Tabla desde `config.json` de Instruct (el de Base es igual salvo `_name_or_path`):

| Campo | Valor |
|-------|-------|
| `num_hidden_layers` | 28 |
| `hidden_size` | 3584 |
| `intermediate_size` | 18944 |
| `num_attention_heads` / `num_key_value_heads` | 28 / 4 (GQA) |
| head dim | 128 (3584/28, cálculo propio) |
| Atención | bidireccional: `self.is_causal = False` (L262) y `is_causal=False  # hard coded` en SDPA (L430) |
| Clase de atención | siempre `DreamSdpaAttention`, hardcodeada (L452) |
| Norm | RMSNorm, eps 1e-6, cuenta en fp32 (L68-74) |
| Activación | silu (SwiGLU: gate/up/down sin bias); q/k/v con bias, o sin bias |
| Posiciones | RoPE, `rope_theta` 1.000.000, `rope_scaling` null |
| `max_position_embeddings` | 131072 (config); el README dice que el contexto actual es 2048 |
| `tie_word_embeddings` | false (embeddings y `lm_head` separados) |
| `vocab_size` (filas de embeddings) | 152064 |
| dtype publicado | bfloat16; `transformers_version` 4.46.2 |
| `use_cache` | true en config.json (el default de `DreamConfig` es false) |

`[fuente: config.json, configuration_dream.py, modeling_dream.py]` salvo lo marcado como cálculo propio.

Diferencias con un transformer AR estándar:

- **Atención sin máscara causal.** Sin padding, `_sample` pasa `attention_mask="full"` y SDPA corre sin máscara; con padding construye una máscara 4D booleana `key & query` `[fuente: generation_utils.py:_sample L390-403]`.
- **Predicción desplazada.** El estado oculto de la posición i produce la distribución del token en i+1. `_sample` re-alinea con `logits = cat([logits[:, :1], logits[:, :-1]], dim=1)` (L412), de modo que `logits[:, i]` corresponde a la posición i de `x`. El entrenamiento usa el mismo desplazamiento (`shift_logits` en `fsdp_sft_trainer.py`) `[fuente: paper §4.1; generation_utils.py L412; GitHub src/trainer/fsdp_sft_trainer.py; issue #31]`.
- **Cache sin uso.** Cada forward crea un `DynamicCache` nuevo (porque `use_cache` hereda true de config), que no se reutiliza entre pasos y se descarta al volver `forward` (devuelve `BaseModelOutput` sin cache) `[fuente: modeling_dream.py L650, L667]`. El costo de memoria sería pequeño (L x 28 capas x 4 KV heads x 128 x 2 x 2 B); cálculo propio, sin medir.
- Los logits se calculan para toda la secuencia (`num_logits_to_keep=0` equivale a todas las posiciones) `[fuente: modeling_dream.py L809]`.

## Tokenizer

- **Familia.** Qwen2.5 byte-level BPE, con el regex de pre-tokenización de Qwen (`PRETOKENIZE_REGEX` en `tokenization_dream.py`). La clase es `DreamTokenizer`, una subclase lenta (`PreTrainedTokenizer`); el repo no trae `tokenizer.json` y no se pudo convertir a fast (issue #81). Consecuencia: no hay `offset_mapping` ni `word_ids()` `[fuente: listado de archivos HF; issue #81]`.
- **Vocabulario.** 151.643 tokens base (ids 0-151642) más 24 añadidos (ids 151643-151666) = 151.667 definidos; el modelo tiene 152.064 filas, así que los ids 151667-152063 no tienen string. Con T>0 el modelo puede muestrear uno y `tokenizer.decode` falla con `TypeError` (issue #54, reportado por un usuario; un comentarista sugiere reemplazarlos por EOS) `[fuente: vocab.json + added_tokens.json, config.json, issue #54]`.
- **Especiales.** Mask `<|mask|>` = 151666. `<|endoftext|>` = 151643 es EOS y pad a la vez (`eos_token_id = pad_token_id = 151643`). El `bos_token` del tokenizer es `<|beginoftext|>` = 151665 con `add_bos_token` False, mientras `config.json` pone `bos_token_id = 151643`. Chat con `<|im_start|>`/`<|im_end|>` (151644/151645) y system prompt por defecto "You are a helpful assistant." `[fuente: tokenizer_config.json, special_tokens_map.json, added_tokens.json; demo_completion.py]`. Qué token cierra el turno de respuesta (`<|im_end|>` o `<|endoftext|>`): `[no verificado]`; los demos cortan con `split(tokenizer.eos_token)[0]`.
- **Marcador de inicio de palabra.** Byte-level BPE estilo GPT-2: `Ġ` (U+0120, el espacio en bytes) prefija el token cuando la palabra va precedida de un espacio. Verificado en `vocab.json`: `Ġthe`=279, `Ġel`=655. La regla real sale del regex: `[^\r\n\p{L}\p{N}]?\p{L}+` agrupa un solo carácter no-letra seguido de letras, y ` ?[^\s\p{L}\p{N}]+` agrupa puntuación con su espacio previo. Corrimos el regex con una reimplementación propia del BPE (regex + `merges.txt` + `vocab.json`; no se ejecutó el tokenizer de HF) y se observó:
  - `"¿Qué es la casa?"` da `¿`, `Qué`, `Ġes`, `Ġla`, `Ġcasa`, `?`. `Qué` no lleva `Ġ` (va tras `¿`) ni el primer token.
  - `"Hola (casa)"` da `Hola`, `Ġ(`, `c`, `asa`, `)`: la palabra tras `(` no lleva `Ġ`.
  - Tras `\n` tampoco: `.Ċ`, `L`, `uego`. Los dígitos se parten de a uno (`2`,`0`,`2`,`4`).
  - `" increíblemente"` da `Ġincre`, `Ã­` (bytes de `í`), `ble`, `mente`: 4 piezas. Ilustrativo, n=1.

  `[hipótesis]`: detectar inicio de palabra solo por `Ġ` falla tras puntuación, comillas y saltos de línea, así que hay que fijar una regla de segmentación de palabras antes de implementar `one-per-word` o `word-serial`. Los ejemplos no son una medición de fertility (ver [[fertility]]). `[no verificado]` que el tokenizer de HF dé exactamente lo mismo que nuestra reimplementación.
- **Compartido con Fast-dLLM v2.** `vocab.json` (151.643 entradas, mismo mapa token→id) y `merges.txt` de `Efficient-Large-Model/Fast_dLLM_v2_1.5B` (sha `25093b6f63300adfd57f72145083c8a528fe4f16`) son idénticos a los de Dream (cotejo propio de archivos HF; el md5 de `vocab.json` difiere solo por la serialización del JSON). Los ids especiales difieren: el id 151665 es la máscara `|<MASK>|` en [[fast-dllm-v2]] pero `<|beginoftext|>` en Dream; la máscara de Dream es 151666. Las filas de embedding coinciden con el 7B de Fast-dLLM v2 (152064) y difieren del 1.5B (151936). Fast-dLLM v2 sí trae `tokenizer.json`. Lo mismo vale para [[qwen3-0.6b-mdlm]] y [[sdar]] (vocab, merges y regex iguales; cotejo de integración 2026-10-17). El tokenizer de LLaDA-8B es otro (126349 ids, ver [[llada-8b]] y [[fast-dllm-v2]]).

## Entrenamiento

- **Inicialización AR.** Dream 7B adopta "la misma configuración que Qwen2.5-7B" (§4.3 "Model Architecture") y el blog dice que "is finally initialized with weights from Qwen2.5 7B". Si fue la variante base o la instruct de Qwen2.5: `[no verificado]`. Se adopta el "Shift Operation" de DiffuLLaMA (Gong et al., 2025): h_i predice la posición i+1 (§4.1). Un experimento a escala 1B (Dream-1B desde LLaMA3.2-1B, 200B tokens) muestra menor loss que desde cero (§5.4, Fig. 4) `[reportado por los autores]`.
- **Pretraining.** 580B tokens de Dolma v1.7 (texto general), OpenCoder (código) y DCLM-Baseline (texto curado y matemática) (§4.3 "Pretraining"). Idiomas, proporción de español y longitud de secuencia: `[no reportado]`. Que Dolma y DCLM sean mayormente inglés es una expectativa nuestra `[hipótesis]`, no leída en las fuentes. Cuánto español de Qwen2.5 sobrevive: `[no verificado]`.
- **SFT.** 1,8M pares instrucción-respuesta de Tulu 3 y SmolLM 2, 3 épocas; el ruido se aplica solo a la respuesta (§4.3 "Supervised Fine-Tuning", §5.3). Idiomas del SFT: `[no reportado]`. Sin RL.
- **Compute.** El paper no lo informa en el texto que leímos. El issue #6 remite a la sección "Training" del blog, pero el texto extraído de esa página no trae GPUs ni tiempos: `[no verificado]`.
- **Objetivo.** Masked diffusion con ruido absorbente, tiempo continuo t ~ U(0,1) y alpha_t = 1 - t (§3.2, Ec. 3):

$$L(\theta) = -\mathbb{E}_{x_0, t, x_t}\; w(t) \sum_{n=1}^{N} \mathbf{1}[x_t^n = \texttt{MASK}] \log p_\theta(x_0^n \mid x_t)$$

  El paper dice a la vez `w(t) in (0,1]` y `w(t) = 1/t` para alpha_t = 1 - t, que es >= 1: inconsistencia del texto, transcripta tal cual y sin resolver.
- **CART (Context-Adaptive token-level noise Rescheduling).** Reemplaza `w(t)` por un peso por token que depende del contexto limpio (§4.2, Ec. 4 y 5):

$$L(\theta) = -\mathbb{E}\sum_{n=1}^{N} \mathbf{1}[x_t^n = \texttt{MASK}]\; w(t, x_t, n)\, \log p_\theta(x_0^n \mid x_t), \qquad w(t,x_t,n) = \tfrac{1}{2}\sum_{i=1}^{N} \mathbf{1}[x_t^i \neq \texttt{MASK}]\; \mathrm{Geo}(p, |n-i|-1)$$

  Es decir, cada token enmascarado pesa más cuanto más cerca tiene tokens limpios (mezcla de geométricas). El paper no informa `p`. En el trainer de SFT liberado (`fsdp_sft_trainer.py:context_adaptive_reweight`) el peso es `0.5 * p * (1-p)^(|n-i|-1)` con distancia 0 en cero; el yaml de ejemplo trae `cart_p: 0.1` y el default de la función es 0.8; `run_sft_tulu3.sh` activa `time_reweighting=cart` (lr 2e-6, `max_length` 2048, 3 épocas) `[fuente: GitHub src/trainer, examples]`. Es un trainer de SFT; el código de pretraining no está liberado (issue #70), así que cómo se aplicó CART en pretraining queda `[no verificado]`. Según un autor, CART solo cambia la pérdida y no se usa en inferencia (issues #4, #66).
- **Ruido en el trainer liberado** (`q_sample`): un `t` por secuencia y cada token enmascarado con probabilidad t, solo sobre posiciones con `loss_mask` `[fuente: GitHub src/diffllm/gen_utils.py]`.

## Inferencia y decodificación

**Función oficial.** `DreamGenerationMixin.diffusion_generate(self, inputs=None, generation_config=None, **kwargs)` en `generation_utils.py` (L297-362), que delega en `_sample` (L364-463). Defaults de `DreamGenerationConfig` (L99+): `steps=512`, `temperature=0.0`, `top_p=None`, `top_k=None`, `alg="origin"`, `alg_temp=None`, `eps=1e-3`, `max_length=20`, `max_new_tokens=None`. No hay `block_length`, `threshold` ni `remasking`. `generation_config.json` de Instruct repite `alg: origin`, `steps: 512`, `temperature: 0.0` `[fuente: generation_utils.py, generation_config.json]`. Una sola ventana: `x = F.pad(input_ids, ..., value=mask_token_id)` hasta `max_length = len(prompt) + max_new_tokens` (L388). No hay parada temprana por EOS ni bloques; el commit es irreversible (las posiciones ya reveladas salen de `mask_index`). Hooks: `generation_tokens_hook_func(step, x, logits)` y `generation_logits_hook_func(step, x, logits)`.

**Variantes de `alg`** (L421-450):

| `alg` | Criterio | Basado en confianza | Cuántas por paso |
|-------|----------|---------------------|------------------|
| `origin` (default) | cada posición enmascarada se revela con prob. `1 - s/t` (Bernoulli independiente); no mira logits para elegir | no, aleatorio | binomial, esperanza `n_mask * (1 - s/t)`; en el último paso `p=1` |
| `maskgit_plus` | prob. del token elegido (top-1 si T=0) | sí | `int(n_mask * (1 - s/t))` |
| `topk_margin` | `top1 - top2` de las probabilidades | sí | ídem |
| `entropy` | entropía negativa de la distribución | sí | ídem |

El README los clasifica igual ("one random strategy and three confidence-based strategies") y dice que `origin` es el default y que "may degrade performance in some tasks" `[fuente: README GitHub]`. Con `alg_temp` None o 0 se usa `torch.topk(full_confidence, k)`; con `alg_temp > 0` se muestrea sin reemplazo con `torch.multinomial(softmax(confidence/alg_temp), k)` (L441-446).

**Dónde se eligen las posiciones.** `generation_utils.py:_sample`. Para `origin`, L421-426 (`transfer_index_t_s = torch.rand(...) < p_transfer`). Para los demás: `number_transfer_tokens` (L436-437), `full_confidence` (L438-439), `torch.topk`/`multinomial` (L440-446) y el commit `x[row_indices, transfer_index] = x_[row_indices, transfer_index]` (L449-450). Los hooks no permiten elegir posiciones: el de tokens corre después del commit (L453) y el de logits solo puede reformar logits (L415). Un planner propio cuyo conjunto sea un subconjunto del que revela el built-in podría implementarse reponiendo máscara desde el hook de tokens, pero es un truco; lo razonable es copiar `_sample` a nuestro harness `[hipótesis]`.

**Mapeo a nuestro vocabulario (`[hipótesis]`, sin cotejar con [[ref-extension-fastdllm]]).** Los `alg` con confianza: count rule `top-k` con k aproximadamente constante y grouping `co-reveal` (sin conocimiento de palabras). `origin`: count aleatorio y grouping aleatorio.

**Tokens por paso.** Simulación propia del código (numpy float32 sobre `linspace(1, eps, steps+1)`, no ejecutada con torch, así que el redondeo puede diferir; no es `[medido]`):

| L (gen_length) | steps | k por paso | pasos con k=0 | último paso |
|----------------|-------|-----------|---------------|-------------|
| 128 / 256 / 512 | = L | `0` en el paso 0, luego `1` | 1 | revela 2 |
| 256 | 128 | `1` en el paso 0, luego `2` | 0 | revela 3 |
| 256 | 64 | `3` en el paso 0, luego `4` | 0 | revela 5 |
| 128 | 256 | casi siempre `0` | 129 | revela 2 |
| 256 | 512 | casi siempre `0` | 257 | revela 2 |

Lectura: k no es exactamente L/steps; hay un piso por truncamiento (`int`) y el último paso revela lo que quede. Con `steps > L` la mayoría de los forwards no revela nada. El README dice "`max_new_tokens`/`steps` tokens will be generated at each step" `[fuente: README GitHub]`, que es una aproximación.

**KV cache.** No soportado: cada paso es un forward completo sobre prompt + ventana (el issue #23 pregunta por cache y no tiene respuesta; el README no lo menciona). Fast-dLLM v1 ([[fast-dllm-v1]]) sí se aplica a Dream (el repo NVlabs/Fast-dLLM tiene `v1/dream`; su README da un ejemplo con `alg=confidence_threshold,threshold=0.9,use_cache=true`); no se documenta en profundidad `[fuente: árbol y README de NVlabs/Fast-dLLM, no leído en detalle]`.

**Conteo de NFE.** Hay un `self(x, attention_mask, tok_idx)` por iteración (L411) y el loop corre exactamente `steps` veces (L409), también con k=0. NFE nominal = `steps`; NFE efectivo = iteraciones con al menos un reveal, que se cuenta con un contador propio dentro del loop (ver [[nfe]]). Esto sale de leer el código, sin ejecutarlo.

## Claims del paper

Todo "reportado por los autores" (arXiv v1, 21 ago 2025; el PDF imprime "April 2, 2025"). Dream, LLaDA, Qwen2.5 y LLaMA3 evaluados bajo el mismo protocolo según el pie de la Tabla 1.

| Claim | Dato | Ubicación |
|-------|------|-----------|
| Base vs LLaDA 8B (0,6T vs 2,3T tokens) | MMLU 69,5 vs 65,9; GSM8K 77,2 vs 70,9; HumanEval 57,9 vs 32,9; Sudoku 81,0 vs 46,0 | Tabla 1, §5.2 |
| Base vs Qwen2.5 7B | MMLU 69,5 vs 71,9; GSM8K 77,2 vs 78,9; Countdown 16,0 vs 6,2; Sudoku 81,0 vs 21,0; Trip planning 17,8 vs 3,6 | Tabla 1, §5.2 |
| Instruct (SFT) | MMLU 67,0; GSM8K 81,0; MATH 39,2; HumanEval 55,5; MBPP 58,8; IFEval 62,5 | Tabla 2, §5.3 |
| Calidad vs velocidad | con 5-20 pasos de difusión supera a Qwen2.5 7B en velocidad y calidad en Countdown | §5.5.2, Fig. 7 |
| Orden arbitrario | infilling, completion y orden configurable por hiperparámetros de decoding | §5.5.3 |

- Idioma de los benchmarks: el paper no lo declara. Los nombres (MMLU, GSM8K, HumanEval...) sugieren inglés `[hipótesis]`; el paper no incluye evaluación en español ni multilingüe.
- Ningún resultado usa nuestro régimen (planners por palabra en español); el paper no reporta NFE reales ni compara planners.
- Los hiperparámetros del repo para evaluar el Instruct: `eval_instruct/eval.sh` usa `temperature=0.1, top_p=0.9, alg="entropy"` y `diffusion_steps = max_new_tokens` (128/256/512 según tarea) `[fuente: eval_instruct/eval.sh]`.

## Requisitos y VRAM

- **Entorno de los autores.** `transformers==4.46.2` y `torch==2.5.1` ("other versions ... not been fully tested"); atención SDPA de torch; README: "requires a GPU with at least 20GB memory"; `trust_remote_code=True`; cargar con `AutoModel` (los autores indican `AutoModel`, issue #39). No requiere flash-attn: la clase de atención está fija en SDPA (issue #78, donde un autor dice que SDPA usa flash cuando el entorno lo soporta) `[fuente: README, modeling_dream.py L452, issues]`. Un usuario resolvió respuestas vacías pasando a `transformers 4.53.3` (issue #61); otros reportan errores de carga en otros entornos (#26, #83; versión exacta no verificada).
- **Windows.** El código leído no tiene dependencias nativas más allá de torch; no probado `[no verificado]`.
- **bf16 vs fp16.** Los pesos son bf16 y el README solo usa bf16 en CUDA (`demo_completion.py` elige fp16 en MPS y fp32 en CPU). Que fp16 en Turing (RTX 2060) sea estable con estos pesos, o que SDPA corra bien en Turing con máscara booleana: `[no verificado]`.
- **VRAM `[hipótesis]`** (pesos = 15,23 GB según el índice; logits = L x 152064 x bytes del dtype; nada medido):

| Tarjeta | Pesos bf16/fp16 | Veredicto |
|---------|-----------------|-----------|
| 6 GB (RTX 2060) | 15,2 GB | no entra sin cuantizar; cuantizar invalida comparar planners; offload a CPU entraría con velocidad probablemente impráctica |
| 12 GB | 15,2 GB | no entra sin cuantizar |
| 24 GB (4090) | 15,2 GB + logits + temporales | entra: logits para L=1024 son ~0,31 GB en bf16 (~0,62 GB en fp32), más copias en `sample_tokens` (`logits[mask_index]`, el `cat` del shift, el sort de `top_p` y de margen); pico del orden de 1-3 GB, a confirmar |

  Para desarrollar en tarjetas chicas habría que usar otro modelo (por ejemplo Fast-dLLM v2 1.5B) o una config reducida del mismo código para probar solo el plumbing `[hipótesis]`.
- Velocidad reportada por un autor en issues: ~16 s con `max_new_tokens=512, steps=512` en una H800, y 4 s con 128 pasos (issues #3 y #42). Sin medir por nosotros.

## Trampas de implementación

- **El `alg` por defecto no usa confianza.** Si no se pasa `alg`, es `origin` (aleatorio), tanto en `generation_config.json` como en el dataclass. Los scripts oficiales usan `entropy`.
- **La confianza depende de temperatura y top-p.** `sample_tokens` divide los logits por T, aplica top-p y top-k y recién ahí hace softmax; la confianza de `maskgit_plus` es la prob. del token muestreado bajo esa distribución ya afilada, y `entropy` y `topk_margin` también se calculan sobre la distribución filtrada (L58-90). Con T=0 se saltea la división.
- **Empates con `top_k=1` (y con `top_p` muy chico).** Derivado de leer el código: `top_k_logits` con `top_k=1` deja un único token con prob. 1, así que la confianza de `maskgit_plus` es 1,0 en todas las posiciones, el margen es 1,0 y la entropía negativa vale ~0; todas empatan. El desempate de `torch.topk` ante empates no está verificado, y con `alg_temp > 0` el muestreo sería uniforme sobre las posiciones enmascaradas. `top_p` muy chico produce lo mismo porque `top_p_logits` conserva siempre el primer token. En los issues no hay un reporte específico de `top_k=1`: la búsqueda de GitHub con `repo:` devolvió 422, así que se hizo grep sobre el volcado completo de issues y comentarios (89 issues). Hay un caso cercano: un usuario imprimió las confianzas con T=0,1 y las encontró iguales entre posiciones, con lo que `topk` elige siempre la izquierda y decodifica como AR (issue #72); un autor responde que a T=0,1 la confianza es alta en GSM8K y el comportamiento es "AR-like" pero con saltos. Cuánto pesa el redondeo de bf16 (probs cerca de 1,0) en esos empates: `[hipótesis]`.
- **T=0 degrada al Instruct.** GSM8K cae de 81,8 a 34,95 (issue #56) y de ~79 a ~40 (#84); según un autor, con T=0 el modelo genera primero los EOS/pad del final y a veces cae en una secuencia entera de EOS. Respuestas vacías también en #5. Los autores evalúan con T=0,1 `[fuente: issues #5, #56, #84; eval.sh]`.
- **EOS dominante.** Con confianza alta el EOS puede dominar; un autor sugiere semi-AR o penalizar EOS/PAD (issue #51). El código oficial no tiene modo por bloques.
- **Batch y padding.** `demo_batch_completion.py` usa `padding_side='left'` y `attention_mask`; aun así un usuario obtuvo `!!!!` (token 0) con pads al inicio (issue #55) y otro cuestiona el padding side en los demos (#69). Para comparar planners conviene batch 1 sin padding (usa `attention_mask="full"`) `[hipótesis]`.
- **`steps` vs `max_new_tokens`.** Ver la tabla de k: con `steps > L` hay forwards vacíos, y con `steps = L` el paso 0 revela 0.
- **Contexto.** README: contexto total 2048; config.json: 131072; el paper no informa la longitud de entrenamiento. No pasarse de 2048 sin verificar.
- **`alg_temp > 0`.** Un autor corrigió un problema relacionado con `alg_temp` tras el issue #24 (título: memoria). Con T>0 y `alg_temp > 0` el loop consume RNG (`dists.Categorical`, `torch.multinomial`): fijar la semilla de torch y registrarla.
- **Config propia.** Si se arma un `DreamGenerationConfig` sin `mask_token_id`, el fallback es `self.generation_config.mask_token_id` (L245-246), que es `null` en `generation_config.json`; sin pasar config, el id sale de `config.json` (151666) `[hipótesis]`: no lo ejecutamos.
- **Ids sin token.** Ver "Tokenizer" (issue #54).
- **Versiones.** Con otra versión de transformers hay reportes de fallas de carga y de respuestas vacías (#26, #61, #83).
- **Dos repos con el mismo código.** Base e Instruct tienen archivos de código idénticos hoy, pero cada repo se versiona aparte: fijar `revision` de cada uno.

## Estado en el harness (2026-10-25)

- Clave `dream-7b-instruct`, adapter `models/dream.py`, regla de cantidad `top-k-schedule-dream` (el calendario oficial, con pasos que no revelan nada). `run.py` exige `--planner topk --steps N`; por defecto usa la receta de evaluación de los autores (`alg=entropy`, T 0,1, top-p 0,9) y `top_k=50`.
- `top_k=50`: llamado como en el README, `diffusion_generate` hereda ese valor de la config del modelo con transformers 4.57.6 y trunca a 50 tokens incluso con temperatura 0 [medido: código remoto real con una config diminuta, [[2026-10-24-large-model-adapters]]]. `load_dream` verifica que siga siendo 50.
- Tokenizer lento, sin `offset_mapping` [medido: tokenizer real].
- Paridad con el `diffusion_generate` oficial: 14 de 14 en bf16 en una NVIDIA L4, con muestreo y dos semillas [medido: 2026-10-25, [[2026-10-25-ciro-gcp-l4-large-model-adapters]]].
- Las respuestas terminan en `<|endoftext|>` [medido: n = 2]. En español (n = 2, casi un token por paso): fluido, con mezcla de idiomas ("carbono dioxide") y palabras inventadas ("refiriado").

## Relevancia para nuestro proyecto

- **Rol.** Segundo dLLM de la Etapa 1 y candidato de Etapa 2: ventana completa sin bloques, atención bidireccional, planner built-in por confianza o aleatorio. Fast-dLLM v1 ([[fast-dllm-v1]]) también se le aplica.
- **Proxy.** Comparte vocabulario, merges y regex con [[fast-dllm-v2]], [[qwen3-0.6b-mdlm]] y [[sdar]] (no los ids de máscara), así que una segmentación en palabras podría reutilizarse; [[qwen3-0.6b-mdlm]] es el candidato a proxy de mecánica full-diffusion ([[ADR-0008-model-set]], propuesto). No encontramos versión chica oficial: las issues #59 y #85 preguntan por Dream-1B y no leímos una respuesta `[no verificado]`.
- **Qué podríamos observar.** Orden de revelado con `alg` por confianza vs `origin`; si piezas de una misma palabra se revelan en el mismo paso, con el historial por paso (`output_history`) o con un trace propio dentro de `_sample`; efecto de T, top-p y `alg_temp` sobre el orden (ver trampas).
- **Limitaciones.** Habilidad en español desconocida; fertility sobre español sin medir (solo ejemplos ilustrativos); sin cache oficial, así que el costo real por paso es un forward completo; VRAM: solo la 4090 sirve sin cuantizar; sin comparaciones válidas cuantizado.
- **Confusores.** La temperatura cambia el orden de revelado además de la calidad (issues #56, #72): fijar y registrar T, top_p, `alg`, `alg_temp`, semilla y sha del código remoto en el manifest de cada corrida.

## No verificado / preguntas abiertas

- Qué devuelve exactamente `AutoTokenizer` de HF para español (nuestra reimplementación del BPE no se contrastó).
- Si fp16 en una RTX 2060 produce overflow o NaN con estos pesos; si SDPA en Turing funciona con la máscara booleana 4D.
- Proporción de español (o de cualquier idioma) en pretraining y SFT; qué capacidad en español hereda de Qwen2.5; si el Qwen2.5-7B inicial es base o instruct.
- Longitud de secuencia de pretraining, `p` de CART en pretraining, compute y hardware (el texto extraído del blog no los muestra).
- Qué token cierra el turno del Instruct y cómo cortar bien la respuesta.
- Desempate de `torch.topk` ante empates exactos en nuestra versión de torch; si la saturación de confianza del issue #72 ocurre también en fp16.
- Valores reales de k por paso al ejecutar con `torch.linspace` (la tabla es de numpy).
- Mapeo de `origin` y de los `alg` por confianza a las familias de grouping/count de [[ref-extension-fastdllm]]. Lo que importa para decisiones está consolidado en [[open-questions]] y [[models-comparison]].

## Fuentes

- Paper: https://arxiv.org/abs/2508.15487 (HTML v1: https://arxiv.org/html/2508.15487): §3.2, §4.1-4.3, §5.2-5.5, Tablas 1-2, Ec. 3-5, Fig. 4 y 7.
- Blog: https://hkunlp.github.io/blog/2025/dream/
- HF Instruct: https://huggingface.co/Dream-org/Dream-v0-Instruct-7B (revisión arriba; `config.json`, `generation_config.json`, `tokenizer_config.json`, `special_tokens_map.json`, `added_tokens.json`, `vocab.json`, `merges.txt`, `modeling_dream.py`, `generation_utils.py`, `configuration_dream.py`, `tokenization_dream.py`, `model.safetensors.index.json`)
- HF Base: https://huggingface.co/Dream-org/Dream-v0-Base-7B
- Código: https://github.com/HKUNLP/Dream (README, `src/diffllm/gen_utils.py`, `src/trainer/fsdp_sft_trainer.py`, `examples/run_sft_tulu3.sh`, `eval_instruct/eval.sh`, `demo_completion.py`, `demo_batch_completion.py`)
- Issues de HKUNLP/Dream (89 volcados con `gh api`): #3, #4, #5, #6, #23, #24, #26, #31, #42, #51, #54, #55, #56, #59, #61, #66, #67, #69, #70, #72, #78, #81, #83, #84, #85
- Fast-dLLM: https://github.com/NVlabs/Fast-dLLM (carpeta `v1/dream`) y https://huggingface.co/Efficient-Large-Model/Fast_dLLM_v2_1.5B (cotejo de tokenizer)
