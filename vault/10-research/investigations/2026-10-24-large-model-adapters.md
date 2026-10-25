---
type: research
status: draft
created: 2026-10-24
updated: 2026-10-24
author: ciro
written_by: claude-code
tags: [research, harness, adapter, dream, llada, fast-dllm-v2]
stage: both
related: ["[[2026-10-19-harness-design]]", "[[2026-10-20-qwen3-mdlm-adapter]]", "[[dream-7b]]", "[[llada-8b]]", "[[fast-dllm-v2]]", "[[models-comparison]]", "[[ADR-0008-model-set]]", "[[ADR-0011-load-pinned-remote-code]]", "[[runbook-gcp-l4]]", "[[open-questions]]"]
---

# Adapters del harness para Fast-dLLM v2 7B, LLaDA-8B-Instruct y Dream-7B-Instruct

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]). Sin revisión humana: no debe alimentar decisiones ni el paper antes de esa revisión ([[ADR-0007-claims-and-evidence]]). La investigación la hicieron tres subagentes de solo lectura el 2026-10-24; este agente verificó la coherencia entre sus reportes pero **no** releyó cada línea citada. Los `[medido aquí]` son pruebas en CPU con **modelos diminutos de pesos aleatorios** construidos con el código remoto real, corridas durante la investigación (scripts en el scratchpad de la sesión, no en el repo): no son experimentos del proyecto ni usan pesos reales.

## Pregunta

Qué hace falta para correr los tres modelos grandes del set ([[ADR-0008-model-set]]) con nuestro harness, igual que los dos adapters existentes (entrada en `configs/models.yaml`, adapter, perfil en `scripts/run.py`, oráculo en CPU con stub y test de paridad en GPU contra el sampler oficial: tokens y NFE). Hardware objetivo: L4 de 22,0 GiB en GCP ([[runbook-gcp-l4]]) y la 4090, en bf16.

## Notas del vault y código existente consultados

- Notas: [[2026-10-19-harness-design]], [[2026-10-20-qwen3-mdlm-adapter]], [[dream-7b]], [[llada-8b]], [[fast-dllm-v2]], [[models-comparison]], [[open-questions]], [[ADR-0008-model-set]], [[ADR-0011-load-pinned-remote-code]], logs de paridad [[2026-10-20-ciro-harness-gpu-parity]] y [[2026-10-20-ciro-qwen3-mdlm-blocks]].
- Código: `decoding/{protocols,types,loop,windows,stop}.py`, `decoding/planners/{count,schedules}.py`, `models/{fast_dllm_v2,qwen3_mdlm,registry}.py`, `scripts/{run,check_env,download_models}.py`, `tests/support/{official_mdlm,official_v2,stub_*}.py`, `tests/oracle/*`, `tests/gpu/*`.

## Fuentes externas

| Fuente | URL / revisión | Qué aporta |
|---|---|---|
| Fast-dLLM v2 7B (HF) | `Efficient-Large-Model/Fast_dLLM_v2_7B` @ `0661abf5f9f0ee338970d091052a26c8efa51974` | `modeling.py`, tokenizer y chat template byte-idénticos al 1.5B; `config.json` y pesos |
| Fast-dLLM v2 1.5B (HF) | @ `25093b6f63300adfd57f72145083c8a528fe4f16` | contra qué se comparó |
| NVlabs/Fast-dLLM | `a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b` (`v2/eval.py`, `eval_script.sh`, `app.py`; `v1/llada/generate.py`; `v1/dream/model/`) | settings recomendados; regla de umbral y `factor` de v1 |
| LLaDA-8B-Instruct (HF) | `GSAI-ML/LLaDA-8B-Instruct` @ `08b83a6feb34df1a6011b80c3c00c7563e963b07` | `modeling_llada.py`, tokenizer, `config.json` |
| ML-GSAI/LLaDA | `9182493720ed723ef8031210d85959364e51cbe0` (`generate.py`, `chat.py`, `EVAL.md`) | sampler oficial; **sin LICENSE** (no se copia) |
| LLaDA paper | arXiv 2502.09992v3 (§2.2, App. B.1, B.4, Tabla 11) | EOS de Instruct, memoria, idiomas de entrenamiento |
| dLLM | `ZHZisZZ/dllm` @ `ca176752fbceec49c6b4777a2c18ae88e4eb10ed` (`core/samplers/mdlm.py`, `utils.py`) | `MDLMSampler`, ya copiado en `tests/support/official_mdlm.py` (con `LICENSE-dLLM`) |
| Dream-v0-Instruct-7B (HF) | `Dream-org/Dream-v0-Instruct-7B` @ `05334cb9faaf763692dcf9d8737c642be2b2a6ae` (`generation_utils.py`, `modeling_dream.py`, tokenizer) | sampler oficial (`diffusion_generate`), Apache-2.0 |
| HKUNLP/Dream | `31f94a60d187e3fd481fee3bbc2c732eb94a879c` (README, `eval_instruct/eval.sh`), issues #56, #72, #84 | receta recomendada; degradación con temperatura 0 |
| Dream paper | arXiv 2508.15487 (HTML) | datos de preentrenamiento |

## Qué existe y qué falta, por modelo

### 1. Fast-dLLM v2 7B: casi gratis

- `modeling.py`, `configuration.py`, tokenizer, `added_tokens.json` y `chat_template.jinja` del 7B son **byte-idénticos** a los del 1.5B `[fuente: API de HF y archivos raw en ambas revisiones, comparados con cmp/sha256 por el subagente]`. Mismo `bd_size` 32, mask 151665, stop `<|im_end|>` 151645. Cambian dimensiones (`hidden_size` 3584, 28 heads, 4 KV heads), `vocab_size` 152064, `tie_word_embeddings: false` y un campo extra `conplemenrary_mask` en `config.json` (sin efecto si el código no lo lee, y el código es idéntico).
- Pesos bf16: `total_size` 15 231 233 024 B ≈ 14,19 GiB `[fuente: model.safetensors.index.json @0661abf5]`. En la L4 quedarían ~7,8 GiB; KV de prefijo ~57 KB/token `[hipótesis: aritmética]`.
- Settings oficiales: igual que el 1.5B (threshold 0.9, bloque 32, sub-bloque 8, bf16; `threshold=1` para GSM8K/MATH/IFEval en `eval_script.sh`) `[fuente: v2/eval.py, eval_script.sh @a9b81e4]`.
- Cambios en el repo: entrada `fast-dllm-v2-7b` en el registro; perfil en `run.py` (hoy `PROFILES` está indexado por clave y el 7B fallaría en tiempo de ejecución sin perfil); parametrizar `tests/gpu/test_parity_gpu.py` (solo `ENTRY = get_entry("fast-dllm-v2-1.5b")` es específico); test de registro. `check_env.py` y `download_models.py` toman las claves del registro solos.
- Riesgo: la paridad existente es **solo fp16 en Turing**; nunca se probó bf16.

### 2. LLaDA-8B-Instruct: parametrizar el adapter MDLM existente

- El `generate()` oficial (batch 1, T = 0) es el mismo algoritmo que ya reproduce `qwen3_mdlm.py` + `GenerationBlocks` + `top-k-schedule`: canvas completo con máscaras 126336, forward sin `attention_mask` (bidireccional, sin shift de logits), argmax, confianza = softmax del argmax en el dtype del modelo, `torch.topk` restringido al bloque actual `[fuente: generate.py L100-L198 @9182493]`.
- `[medido aquí]` Con un LLaDA diminuto (2 capas, código remoto real, transformers 4.57.6): el adapter de Qwen3 con `mask_id = 126336` dio canvas y NFE idénticos a `generate.py` de LLaDA y a la copia de dLLM en 8 de 9 casos (fp32 y bf16). La falla es `steps` que no divide el bloque.
- **Calendario:** LLaDA usa `base + resto` por bloque (`get_num_transfer_tokens`) con asserts de divisibilidad y **mantiene pasos con k = 0** (forward sin reveal); dLLM (nuestro `linear_transfer_schedule`) usa `round(restantes/(pasos-j))` y descarta los pasos vacíos `[fuente: generate.py L22-L39, L128-L131; dllm utils.py L36-L59]`. `[medido aquí]` difieren en 57 de 140 pares (n, steps) y son idénticos cuando `steps` divide n.
- **EOS de Instruct:** `logits_eos_inf` (EOS 126081 a -inf antes del argmax) y `confidence_eos_eot_inf` (EOS y EOT 126348 con confianza 0, es decir, se eligen al final; coincide con App. B.4 del paper) `[fuente: generate.py L171-L178]`. `[medido aquí]` equivalen a `suppress_tokens` y `begin_suppress_tokens` de dLLM, que la copia `official_mdlm.py` ya tiene.
- **Diferencias a parametrizar en el adapter:** (a) `mask_id` desde `config` (en este tokenizer `tokenizer.mask_token_id` es `None`; verificar con `convert_tokens_to_ids("<|mdm_mask|>")`); (b) varios stop ids (`<|eot_id|>` 126348 y `<|endoftext|>` 126081; cuál cierra primero en la práctica, `[no verificado]`); (c) generalizar `exclude_mask_logit` a ids suprimidos antes y después del argmax; (d) plantilla de chat estilo Llama-3 con `add_special_tokens=False`; (e) loader `AutoModel`/`AutoModelForCausalLM` (no `AutoModelForMaskedLM`); (f) stub con ids de LLaDA para el oráculo de CPU.
- **Oráculo:** la copia de dLLM (`tests/support/official_mdlm.py`, licencia en `LICENSE-dLLM`) sirve como oráculo de LLaDA en el dominio divisible, sin copiar código de ML-GSAI/LLaDA (sin licencia). Comparar contra `generate.py` directamente solo sería un test manual que lo descargue en tiempo de test.
- **Carga y memoria:** el código remoto pasa `check_imports` con 4.57.6 sin bypass `[medido aquí, modelo diminuto]`. Pesos 16,03 GB ≈ 14,9 GiB bf16 (de [[llada-8b]]); el paper reporta 17,03-19,02 GB en A100 para el Base `[fuente: Tabla 11, p. 27]`. Debería entrar en 22 GiB `[hipótesis]`. El modelo HF no tiene KV cache (`assert`, "The kvcache is not suppotred for MDM") `[fuente: modeling_llada.py L1218 @08b83a6]`.
- **Tokenizer:** rápido (con `offset_mapping`), BPE a nivel byte con prefijo `Ġ`; ej. `increíblemente` → `Ġincre|í|ble|mente` `[medido aquí, tokenizer real]`.
- **Fuera de alcance de este adapter:** el régimen de Fast-dLLM v1 sobre LLaDA (PrefixCache/DualCache) usa un `modeling_llada.py` parcheado del repo de NVlabs, no el de HF; es otra decisión ([[ADR-0011-load-pinned-remote-code]]). Su umbral usa `>=` y softmax en float64, distinto de nuestro `threshold` (`>` y dtype del modelo) `[fuente: v1/llada/generate.py L320, L334-L349]`.

### 3. Dream-7B-Instruct: adapter nuevo y tres huecos del harness

- Sampler oficial `diffusion_generate` / `_sample` `[fuente: generation_utils.py @05334cb9]`: un solo canvas (prompt + máscaras 151666), **exactamente `steps` forwards** sin parada en EOS (L405-L463); **shift de logits** dentro del sampler: `cat([logits[:, :1], logits[:, :-1]])` (L412); `attention_mask = "full"` (string) que pasa a SDPA con `attn_mask=None` (L401-L403; `modeling_dream.py` L424-L431). Cantidad por paso `k = int(n_mask · (1 - s/t))` sobre `linspace(1, eps, steps+1)` en float32, el último paso revela todo (L405, L436-L437). Selección con `torch.topk` en el dtype del modelo.
- Confianza según `alg`: `maskgit_plus` = probabilidad del token, `topk_margin` = top1 - top2, `entropy` = -entropía; `origin` revela cada máscara con probabilidad `1 - s/t` (aleatorio) (L58-L90, L421-L433).
- **Receta oficial:** `alg="entropy"`, `temperature=0.1`, `top_p=0.9`, `steps = max_new_tokens` (eval) o `temperature 0.2`, `top_p 0.95`, `steps 512` (README) `[fuente: eval_instruct/eval.sh, README @31f94a6]`. Con temperatura 0 el Instruct se degrada (GSM8K 81,8 → 34,95 según #56; ~79 → ~40 según #84) `[fuente: issues, reportado por usuarios y autores, no medido]`. Con T = 0.1 las confianzas se saturan y top-k se vuelve casi AR (#72).
- Carga: `AutoModel` con `trust_remote_code`; con 4.57.6 cargó y `diffusion_generate` corrió con los cuatro `alg` `[medido aquí, modelo diminuto]`. Solo SDPA; `flash_attn` es opcional. Pesos ~14,2 GiB bf16; pico estimado 16-17 GiB `[hipótesis]`. Contexto total recomendado 2048 (README) aunque `config.json` diga 131072.
- Tokenizer **lento** (`DreamTokenizer`): `return_offsets_mapping` lanza `NotImplementedError` `[medido aquí]`. Esto confirma la pregunta abierta de [[open-questions]] (frontera de palabra). Ids: mask 151666, `<|endoftext|>` 151643 (eos y pad), `<|im_end|>` 151645. Todos los scripts oficiales cortan la salida en `<|endoftext|>` (`.split(tokenizer.eos_token)[0]`: `demo_completion.py:60`, `eval/eval.py:285`, `eval_instruct/lm_eval/models/diffllm.py:291`) `[fuente: HKUNLP/Dream @31f94a6, reporte del subagente]`; cuál emite el modelo primero al terminar, `[no verificado]` (propuesta: ambos como stop ids, confirmar en GPU).
- Oráculo: `generation_utils.py` es Apache-2.0 (encabezado y README de HF): se puede copiar textual a `tests/support/official_dream.py` con su licencia al lado, como `LICENSE-dLLM`.
- **Huecos del harness:**
  1. **Pasos sin reveal.** El calendario de Dream tiene pasos con k = 0 (con L = 256 y steps = 256: `[0, 1, 1, …, 1, 2]`; con steps = 512, 257 pasos vacíos) `[medido aquí]`. Nuestro loop rechaza una selección vacía. Con T = 0 esos forwards son redundantes (misma entrada, mismos logits): saltarlos da los mismos tokens pero **NFE harness = NFE oficial − pasos vacíos**. Con T > 0 consumen RNG, así que saltarlos cambia los tokens. Lo mismo pasa con LLaDA cuando `steps > largo del bloque`.
  2. **Confianza distinta de la probabilidad.** `StepView.conf` es la probabilidad del argmax; `entropy` y `topk_margin` necesitan otro puntaje, calculado con la fórmula oficial en el dtype del modelo para empatar igual (`StepView.entropy` hoy es float32 con otro epsilon).
  3. **Muestreo.** La receta oficial usa temperatura y `top_p`, y el RNG en `DecodeState` está planeado, no implementado. Sin eso solo se puede T = 0 con Dream, que es la configuración que los autores reportan como degradada.
- Además hace falta una regla de cantidad nueva (calendario de Dream, `int(n·(1-s/t))`), porque `top-k-schedule` usa el de dLLM.

## Enfoque propuesto (pendiente de decisión de Ciro)

Orden por costo y riesgo, una rama por modelo, cada uno con oráculo de CPU y test de paridad en GPU (human-run):

1. **Fast-dLLM v2 7B**: registro, perfil, parametrización de la paridad. Primer uso real de la L4: paridad bf16 (que nunca se probó) y pico de memoria.
2. **LLaDA-8B-Instruct**: generalizar el adapter MDLM (no un archivo nuevo): `mask_id` de config, varios stop ids, ids suprimidos antes/después del argmax, plantilla y loader por perfil. Dominio inicial: `steps` divisible por bloques (como exige el `generate()` oficial), con los flags de EOS de Instruct. Oráculo: la copia de dLLM.
3. **Dream-7B-Instruct**: adapter nuevo con shift de logits y `"full"`; copia Apache del sampler como oráculo; regla de cantidad con el calendario de Dream; soporte de pasos sin reveal en el loop; confianza por `alg`. Primera versión con T = 0 (determinística, comparable con los demás); muestreo con RNG en una segunda etapa.

Alternativas descartadas: usar el `generate()` de cada modelo sin harness (no cuenta NFE ni deja traza, AGENTS.md); copiar `generate.py` de LLaDA (sin licencia); vendorear el `modeling_llada.py` parcheado de Fast-dLLM v1 ahora (otra decisión, régimen con cache).

## Decisiones de Ciro (2026-10-24)

1. **Orden:** Fast-dLLM v2 7B → LLaDA-8B-Instruct → Dream-7B-Instruct.
2. **Pasos sin reveal:** el loop los soporta (forward contado sin reveal); el NFE queda igual al oficial y la paridad es exacta. Toca el loop, que es un contrato compartido: va por PR con revisión humana (AGENTS.md).
3. **Dream:** implementar el RNG del harness ya, para correr la receta oficial (T 0.1, top_p 0.9, `entropy`) con paridad por semilla. También es un cambio de contrato (`DecodeState`): PR.
4. **LLaDA:** supresión de EOS de Instruct (`confidence_eos_eot_inf`, y `logits_eos_inf` según la tarea) activada por defecto, desactivable.

## Hallazgo al implementar Dream (2026-10-24)

- Llamado como en el README (argumentos sueltos, sin `generation_config`), `diffusion_generate` arma la configuración con `DreamGenerationConfig.from_model_config(config)` [fuente: generation_utils.py L218-L236 @05334cb9], que con transformers 4.57.6 hereda de `PretrainedConfig` los defaults viejos `top_k=50` y `top_p=1.0`. O sea, **el sampler oficial trunca a los 50 tokens más probables aunque la temperatura sea 0**, salvo que se pase `top_k` [medido: config real de Dream en la revisión fijada, `_prepare_generation_config` imprime `top_k=50, top_p=1.0`; y el test `tests/oracle/test_dream_tiny_real_code.py`, código remoto real con pesos aleatorios en una config diminuta, solo da paridad con `top_k=50`]. Por eso el harness usa `top_k=50` por defecto con Dream (queda en el `regime` del manifest). Que los autores lo hayan querido así, o que dependa de la versión de transformers, es `[hipótesis]`.
- Con el código real de Dream y modelos diminutos, las confianzas quedan casi empatadas (diferencias del orden de 1e-5 a 1e-6 en la entropía negativa, ~-11,919 en el paso 2) [medido: script de depuración de esta sesión, n = 1 corrida, no versionado], así que cualquier diferencia de procesamiento cambia la posición elegida; el test lo detectó en el paso 2. Es un recordatorio de que la paridad depende de reproducir cada operación del sampler oficial.

## Revisión independiente de la rama de Dream (subagente, 2026-10-24; sin revisión humana)

No encontró diferencias de paridad con el `_sample` oficial. Marcó y se corrigió: (1) un generador explícito inválido hacía que el muestreo cayera en silencio al argmax (ahora falla); (2) `threshold` con `StepView.score` comparaba entropía negativa contra tau (ahora se rechaza); (3) la traza no guardaba `score` y `chosen_rank` usaba `conf` (ahora se guarda y el rango sigue al score); (4) el tope de pasos vacíos seguidos era arbitrario (ahora la `Selection` lleva el permiso y el loop rechaza el resto al instante); (5) `top_k=50` era default solo en `run.py` (ahora en el adapter, y `load_dream` verifica el default implícito del oficial). Queda abierto: el viewer ordena y muestra por `conf`, no por `score`, y muestra `top_ids[0]` junto a la probabilidad del token muestreado; con un muestreo distinto del argmax eso confunde. Si el modelo real muestrea alguna vez `<|mask|>` (el oficial lo reescribe, el harness falla), no se sabe.

## Preguntas abiertas (para Ciro / el equipo)

- **Pasos sin reveal:** ¿el loop los soporta (forward sin reveal, NFE nominal igual al oficial) o se saltan con T = 0 y se documenta la diferencia de NFE? Afecta qué significa NFE en los tres modelos full-diffusion; candidata a decisión de equipo.
- **Dream y temperatura:** ¿T = 0 como primera versión (determinística, degradada según los autores) o implementar ya el RNG en `DecodeState` para la receta oficial (T 0.1, top_p 0.9, entropy)?
- **LLaDA y EOS:** ¿flags de EOS de Instruct (`confidence_eos_eot_inf`) activados por defecto?
- **Stop ids reales** de LLaDA y Dream con pesos reales (EOT vs EOS): se mide en GPU. 2026-10-24: en las dos corridas de LLaDA la respuesta termina en `<|eot_id|>` [medido: n = 2, smoke de `run.py`]. 2026-10-25: en las dos corridas de Dream termina en `<|endoftext|>` [medido: n = 2, smoke de `run.py`], como cortan los scripts oficiales.
- ~~**Paridad de Dream en GPU.**~~ 2026-10-25: `tests/gpu/test_parity_dream_gpu.py` pasó entero, 14 de 14 (receta de los autores con dos semillas, más pasos que tokens, y `maskgit_plus` greedy), bf16, NVIDIA L4, 585 s [medido: corrida de Ciro en `dllm-research-l4`, después del merge del PR #10]. Faltan las líneas por caso (empty_steps, score_ties, ends_with) y la memoria pico. Al cargar, transformers avisa `generation flags are not valid and may be ignored: ['temperature']`: viene de la config de generación del modelo, no del harness, que aplica la temperatura en su propio `sample_tokens` `[hipótesis: no se rastreó el origen exacto del aviso]`.
- **Memoria real** de cada modelo en la L4 (pico con prompt + 256-512): se mide en GPU.
- ~~**Paridad bf16** de Fast-dLLM v2: nunca medida.~~ 2026-10-24: el test de paridad del 7B pasó entero en bf16 en la L4 (15 de 15) y el de LLaDA también (14 de 14) [medido: corridas de Ciro, `test_parity_gpu.py` con `DLLM_PARITY_MODEL=fast-dllm-v2-7b` y `test_parity_llada_gpu.py`]. Faltan los números por caso (empates, memoria pico).
- Español: ninguno de los tres reporta datos en español (Fast-dLLM v2 model card: `language: en`; LLaDA App. B.1: ~61 % inglés, 11 % chino, 28 % código; Dream: Dolma, OpenCoder, DCLM) `[fuente: cada card/paper; leído por los subagentes]`. Se observa con generaciones, no es un requisito de los adapters.
- Anexo pendiente (cortado a pedido de Ciro): datos en español para evaluar (MGSM es/en, 250 problemas paralelos, CC BY 4.0 según el repo de Google `[fuente: url-nlp/mgsm/LICENSE, reporte del subagente]`); retomar cuando se diseñe la evaluación.
