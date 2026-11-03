---
type: research
status: draft
created: 2026-11-02
updated: 2026-11-02
author: ciro
written_by: claude-code
tags: [research, flops, arithmetic-intensity, roofline, kv-cache, l4, issue-12, issue-14]
stage: 2
related: ["[[2026-10-31-harness-cost-metrics-audit]]", "[[2026-11-02-comparison-metrics]]", "[[2026-10-17-compute-accounting]]", "[[open-questions]]"]
---

# Costo analítico por forward: FLOPs, bytes e intensidad aritmética desde las trazas

> Nota de "research before doing" (ver [[ADR-0004-research-before-doing]]). Se escribió ANTES del código y se actualizó al final (sección "Resultados"). **Ningún humano la revisó todavía** ([[ADR-0007-claims-and-evidence]]).

## Pregunta

¿Cómo convertir lo que ya registra cada forward en `steps.jsonl` (`q_tokens`, `n_ctx`, `n_logit_pos`, `role`) en FLOPs, bytes movidos e intensidad aritmética (AI) por forward y por muestra, sin tocar el esquema de trazas ni `decode()`, y con qué lecturas y escrituras de KV por familia de modelo?

## Notas del vault y código existente consultados

- [[2026-10-31-harness-cost-metrics-audit]]: propuso `speed/arch.py` + `speed/cost.py` (Etapa A) y una fórmula con un término de RoPE `2·(hd/2)·n`; midió en CPU un acuerdo exacto con `FlopCounterMode` en eager y 0,749 con SDPA a 512 tokens `[fuente: esa nota, medido por un subagente, sin revisión humana]`.
- [[2026-11-02-comparison-metrics]] §3: propone sacar el término de RoPE y da ejemplos de AI (AR decode ~1, Fast-dLLM v2 ~32, LLaDA/Dream ~360-370) `[hipótesis: aritmética de un subagente]`.
- `specs/comparison_experiment/decisions/02-metrics.md` §1.3 (FLOPs por token y por palabra, AI contra el ridge de la L4) y `05-plots-and-tables.md` (F2.6 roofline, T2.2).
- Código: `decoding/types.py:53-57` (`ForwardCost`), `decoding/loop.py:65-76` (fila `cost` por forward), `trace/schema.py:169-196` (`StepRow`), `trace/io.py:75-87`, adaptadores `models/ar.py`, `models/fast_dllm_v2.py`, `models/mdlm.py`, `models/llada.py`, `models/dream.py`, `configs/models.yaml`. No hay código de FLOPs en el repo; `speed/` solo tiene el timing AR (`speed/ar.py`).

## Fuentes externas (leídas en esta sesión)

| Fuente | URL | Qué aporta |
|---|---|---|
| Kaplan et al. 2020, §2.1 y Tabla 1 (pp. 6-7) | https://arxiv.org/abs/2001.08361 | `N ≈ 2·d_model·n_layer·(2·d_attn + d_ff)` (Ec. 2.1) sin embeddings ni biases; `C_forward ≈ 2N + 2·n_layer·n_ctx·d_attn` (Ec. 2.2); Tabla 1: QKV `2·n_layer·d_model·3·d_attn`, "Attention: Mask" `2·n_layer·n_ctx·d_attn`, de-embed `2·d_model·n_vocab` por token `[fuente: PDF, texto extraído con pypdf]` |
| Kim et al. 2025, §2 (p. 3), Tabla 1 (§3.2, p. 3), App. A (p. 10) | https://arxiv.org/abs/2510.04146 | `AI = #FLOPs / #Bytes moved ≈ #FLOPs / #MOPs`; ridge = pico de cómputo / pico de ancho de banda; Tabla 1 solo en O(·): primer término lineal/atención en FLOPs, pesos/activaciones en MOPs. App. A: A6000 154,8 TFLOP/s FP16 denso, 768 GB/s, ridge 201,6 FLOP/B `[fuente: PDF, pypdf]` |
| Peng et al. 2025, §4.2.4 Ec. 1-2 (p. 6), §5.2.1 Ec. 3 (p. 9) y Ec. 4 (p. 10), App. A Ec. 11-13 (p. 18) | https://arxiv.org/abs/2510.18480 | AI = FLOPs / MOPs, "memory activity is quantified in bytes of read and write operations (MOPs)"; ridge; Throughput = FLOPs/s / FLOPs por token; `FLOPs/token = Total FLOPs for decoding / Generated Tokens`. App. A usa N (parámetros totales), `n_h·n_d` sin cabezas KV separadas (sin GQA) y no dice si cuenta elementos o bytes `[fuente: PDF, pypdf]` |
| NVIDIA L4, especificaciones | https://www.nvidia.com/en-us/data-center/l4/ | BF16 Tensor Core "242 teraFLOPS*", "* Shown with sparsity. Specifications are one-half lower without sparsity." → 121 denso; 300 GB/s; 24 GB; 72 W `[fuente: página de NVIDIA, leída 2026-11-02]` |
| `config.json` y `model.safetensors.index.json` en las revisiones fijadas | Hub de HF (`hf_hub_download`, revisión de `configs/models.yaml`) | dimensiones y `total_size`; cabeceras safetensors (`get_safetensors_metadata`) para los modelos sin índice |
| Código remoto en las revisiones fijadas | `modeling_llada.py`/`configuration_llada.py` (LLaDA 08b83a6), `modeling.py` (Fast-dLLM v2 7B 0661abf), `modeling_dream.py` (Dream 05334cb), `modeling_qwen3.py` (Qwen3 MDLM c8d24a3) | mapeo de claves de LLaDA; qué escribe cada forward en la caché |
| transformers 4.57.6, `cache_utils.py:119-120` | instalado en `.venv` | `DynamicLayer.update` hace `torch.cat` (copia toda la caché en cada escritura) |
| torch 2.9.1, `torch.utils.flop_counter.FlopCounterMode` | instalado en `.venv` | cuenta solo ops de matmul (`mm`, `addmm`, `bmm`, SDPA); `addmm` como matmul puro (sin el bias) |

## Derivación de los FLOPs

Notación por forward: B batch, q tokens de consulta, n = `n_ctx` (claves atendidas, caché + q), ℓ logits computados (`n_logit_pos`), L capas, d hidden, h cabezas de query, h_kv cabezas KV, d_h head dim, d_q = h·d_h, d_kv = h_kv·d_h, d_ff, V ancho del LM head.

1. Proyecciones por capa y token: Q `2·d·d_q`, K y V `2·2·d·d_kv`, O `2·d_q·d`; MLP gated (gate, up, down) `2·3·d·d_ff` (no gated: `2·2·d·d_ff`). Total `2·P_l` con `P_l = 2·d·d_q + 2·d·d_kv + 3·d·d_ff` (pesos de matmul de una capa). Coincide con la nota del 02/11 y con Kaplan (QKV + project + FFN) cuando `d_q = d` y sin GQA.
2. Atención: `QKᵀ` cuesta `2·q·n·d_h` por cabeza y `AV` lo mismo, así que `4·q·n·d_q` por capa. GQA no lo reduce (cada cabeza de query hace su producto). Es cómputo denso: la máscara causal o de bloque no ahorra FLOPs en eager ni en SDPA matemático `[hipótesis para flash/mem-efficient en GPU: no se midió]`. Kaplan cuenta `2·n_ctx·d_attn` ("Mask") por token; nuestro 4 incluye los dos productos sin promediar sobre la máscara causal.
3. LM head: `2·ℓ·d·V`.
4. Término de RoPE: en las familias HF (Qwen2, Qwen3, Llama), el `rotary_emb` calcula `inv_freq @ position_ids` una vez por forward: `2·(d_h/2)·q = d_h·q` FLOPs, sin factor B (los `position_ids` por defecto tienen batch 1) `[medido: probe en CPU, abajo, y tests/unit/test_speed_flops_counter.py a batch 2]`. Escala con q, no con n (la auditoría del 31/10 lo escribió con n). Es real pero despreciable: en Qwen2.5-7B, 9,0e-9 del total en un decode con n_ctx 328 y 9,7e-9 en un prefill de 200 tokens `[hipótesis: aritmética con speed/cost.py, no medido en el 7B]`. LLaDA no tiene este término: su tabla rotaria se calcula una vez y queda en caché (`modeling_llada.py:376-400`) `[medido: ver Resultados]`.
5. Biases, normas, activaciones y softmax no son matmul: `FlopCounterMode` no los cuenta y los dejamos fuera de los FLOPs (Kaplan también los omite como "sub-leading"). Los biases sí entran en el conteo de parámetros.

`FLOPs = B·[2·q·L·P_l + 4·q·n·d_q·L + 2·ℓ·d·V] + d_h·q` (el último término es 0 en LLaDA).

**Probe previo** `[medido: scratch en CPU, fp32, eager, tiny Qwen2/Qwen3/Llama de `tests/support/tiny_ar.py`, d=32, h=4, h_kv=2, d_ff=64, L=2, V=96]`: prefill q=n=16 da 753.792 FLOPs en los tres; `mm`+`addmm` = 688.128 = lineales + LM head exactos; `bmm` = 65.664 = 65.536 de atención + 128 de RoPE. Decode q=1, n=17: 47.368, `bmm` 4.360 = 4.352 + 8. El término de RoPE es `d_h·q`.

Decisión: el RoPE se modela como componente separado (`rope`) para que el test eager sea exacto (ratio 1,0), y se informa aparte; para LLaDA vale 0 (`NO_ROPE_MATMUL_FAMILIES` en `speed/cost.py`).

## Modelo de bytes por forward

Componentes separados, en bytes (bf16: 2 bytes por elemento; configurable):

- **weights**: parámetros no-embedding (capas + norma final) + matriz del LM head (V·d) + las q·B filas de embedding que se leen (gather, no la tabla entera). Se leen una vez por forward. Con embeddings atados, la matriz del LM head es la de embedding (se lee una vez). Peng App. A usa N total; usar N sobrestimaría ~7% en los 7B/8B (la tabla de embedding no atada no se lee entera) `[hipótesis: aritmética]`.
- **kv_read**: K/V **de forwards anteriores** que lee la atención: `2·L·d_kv·B·kv_read_tokens`. Las K/V calculadas en este forward son activaciones.
- **kv_write**: K/V que quedan en la caché persistente: `2·L·d_kv·B·kv_write_tokens`.
- **kv_copy**: la copia física de `torch.cat` (DynamicCache `cache_utils.py:119-120` y el `torch.cat` de Fast-dLLM v2 `modeling.py:229-231`): lee y reescribe las `c` posiciones ya cacheadas, `2·(2·L·d_kv·B·c)`. Es un artefacto de implementación; se informa aparte.
- **activations** `[hipótesis: modelo simple]`: cada op no fusionada lee sus entradas y escribe su salida una vez en HBM, sin reutilización en L2; atención fusionada (SDPA, sin materializar la matriz de scores); por capa y token: normas `2·2d`, lecturas de entrada de Q/K/V `3d`, salidas `d_q + 2·d_kv`, RoPE `2·(d_q + d_kv)`, atención lee q y escribe o `2·d_q`, más las K/V propias de las q posiciones leídas por la atención (`2·d_kv`), O lee `d_q` escribe `d`, residuales `2·3d`, gate y up leen `2d` y escriben `2·d_ff`, act·mul `3·d_ff`, down lee `d_ff` escribe `d`; más la escritura de los logits `ℓ·V`. Para los modelos sin caché, la atención además lee las K/V de las `n − q` posiciones restantes: 0 porque q = n.

AI se informa con y sin activaciones (y sin kv_copy), porque el modelo de activaciones es el más especulativo.

## KV por familia y rol (lo que hace cada adaptador)

`c = n_ctx − q_tokens` (posiciones ya cacheadas antes del forward).

| Familia | Rol | kv_read | kv_write | kv_copy (c) | Cita |
|---|---|---|---|---|---|
| AR (`DynamicCache`) | prefill | 0 | q (el prompt) | 0 | `models/ar.py:160,164` |
| AR | decode | c = n_ctx − 1 | 1 | c | `models/ar.py:178,190`; `cache_utils.py:119-120` |
| Fast-dLLM v2 | prefill | 0 | q (= `usable`, múltiplo de 32) | 0 | `models/fast_dllm_v2.py:128-139` (`update_past_key_values=True`) |
| Fast-dLLM v2 | decode (sub-bloque) | c | 0 | c (`torch.cat` temporal) | `models/fast_dllm_v2.py:146-152,172` (`update_past_key_values=False`); `modeling.py:229-231` |
| Fast-dLLM v2 | commit | c | q (= 32) | c | `models/fast_dllm_v2.py:181-194` (`update_past_key_values=True`); `modeling.py:226-228` |
| LLaDA | decode (canvas) | 0 | 0 | 0 | `models/mdlm.py:97-99,120`; `modeling_llada.py:1218` (assert sin caché) |
| Qwen3 MDLM | decode (canvas) | 0 | 0 | 0 | `models/mdlm.py:97-99,120`; `modeling_qwen3.py:43-44` (`use_cache` queda en None) |
| Dream | decode (canvas) | 0 | **n (todo el canvas)** | 0 | `models/dream.py:204,226`; `modeling_dream.py:650,667-668,401-403` |

Hallazgo sobre Dream (lectura de código, confirmada después en CPU, ver "Resultados"): el adaptador llama `self.model(canvas, "full", None)` sin `use_cache`; `DreamBaseModel.forward` toma `use_cache = self.config.use_cache` (`true` en el config) y crea un `DynamicCache` nuevo, así que **cada forward escribe las K/V de todo el canvas en una caché que se tira**. Es tráfico real (y memoria) aunque inútil. Por eso la política de KV se elige por familia, no por `paradigm` (LLaDA y Dream comparten `full-diffusion`).

Nota sobre el primer bloque de Fast-dLLM v2 con prompt ≤ 32: no hay prefill (`fast_dllm_v2.py:126-127`); el decode crea una caché vacía y no lee nada (c = 0); el commit la escribe.

## Qué existe y qué se construye

- No hay librería que mapee las trazas del harness a FLOPs; `FlopCounterMode` necesita correr el modelo (pesos) y en CPU no cuenta el kernel SDPA por defecto (`_for_cpu`), aunque sí el backend MATH (`sdpa_kernel(SDPBackend.MATH)`). Se construye: `speed/arch.py` (dims desde `config.json`), `speed/cost.py` (funciones puras), `speed/hardware.py` (L4 + roofline). Sin dependencias nuevas.
- `FlopCounterMode` queda como control en los tests (CPU, eager o SDPA MATH, modelos chicos aleatorios).

## Enfoque elegido

1. `ArchDims` (dataclass frozen) por parser de familia (`qwen2`/`Fast_dLLM_Qwen`/`Dream`, `qwen3`/`a2d-qwen3`, `llama`, `llada`), elegido por `model_type`; agregar Nemotron = una función más.
2. `forward_cost(dims, q, n_ctx, n_logit_pos, *, batch, kv_read_tokens, kv_write_tokens, kv_copy_tokens, bytes_per_param)` → FLOPs por componente y bytes por componente; AI con y sin activaciones.
3. `kv_traffic(policy, role, q_tokens=, n_ctx=)` con la tabla de arriba; la política sale de `kv_policy_for(<clave del registro>)`.
4. `sample_cost(steps, result, dims, policy, stop_ids, n_words=None)`: totales por muestra, FLOPs por token de contenido (antes del primer stop, la misma definición que `n_kept` de `analysis/aggregate.py`), por token generado (`output_ids` de `result.json`, que ya viene cortado después del primer stop: es contenido + 1 también en LLaDA/Dream) y por posición revelada en las trazas (para canvas completo incluye lo que hay después del stop), y por palabra si se pasa `n_words`. El "content" y "raw" del spec (`02-metrics.md` §1.3, como la TPF) son `flops_per_content_token` y `flops_per_revealed_token`.
5. Constantes de la L4 como datos con su fuente.

## Resultados (al cerrar la sesión, 2026-11-02)

Código: `src/dllm_planners/speed/arch.py`, `speed/cost.py`, `speed/hardware.py`; tests en `tests/unit/test_speed_*.py`; fixtures `tests/unit/data/model_configs/*.json` (copias de los `config.json` de las revisiones fijadas) y `tests/unit/data/safetensors_params.json`.

- **FLOPs contra `FlopCounterMode`** `[medido: tests/unit/test_speed_flops_counter.py, CPU, fp32, eager, torch 2.9.1, transformers 4.57.6]`: ratio 1,0 exacto en los 25 casos (Qwen2, Qwen3, Llama con GQA; Qwen3 con d_h = 16 ≠ d/h; Llama MHA; prefill con `logits_to_keep=1` a batch 1 y 2; decode de 1 token con caché de 16; bloque de 8 sobre caché de 16 con logits de los 8; canvas de 20 sin caché con todos los logits). Corrección encontrada: el término de RoPE no escala con B (los `position_ids` por defecto tienen batch 1) y escala con q, no con n.
- **Parámetros** `[medido: tests/unit/test_speed_arch.py contra las cabeceras safetensors leídas con `get_safetensors_metadata` y, para Llama, `total_size/2` del índice]`: coincidencia exacta (ratio 1,000000) en Fast-dLLM v2 1.5B y 7B, Qwen2.5-1.5B y 7B, Dream, LLaDA y Llama-3-8B. Qwen3-0.6B (AR y MDLM): el checkpoint guarda `lm_head.weight` aunque los embeddings están atados; los parámetros únicos (596.049.920) más V·d dan exactamente la cabecera (751.632.384, ratio 1,261).
- **Dream escribe todo el canvas en una caché descartable en cada forward** `[medido: tests/integration/test_speed_cost_canvas.py, código remoto real en 05334cb9 (`code_revision` fijado) con config chico aleatorio en CPU: las 2 capas llaman `DynamicCache.update` con las 16 posiciones]`.
- **Canvas completo, código real** `[medido: tests/integration/test_speed_cost_canvas.py; un forward por el adaptador del repo, config chico aleatorio, CPU, fp32, SDPA forzado a MATH]`: Qwen3 MDLM y Dream coinciden exacto con `FlopCounterMode`; LLaDA daba exactamente `d_h·q` de más con el término de RoPE estilo HF (su rotaria no es un matmul por forward), y coincide exacto con `rope = 0`. Ninguno de los dos sin caché (LLaDA, Qwen3 MDLM) escribe en un `DynamicCache`.
- **Ejemplos** `[hipótesis: estimación analítica, bf16, batch 1, prompt 200, salida 256; no medido en GPU]`:

| Forward | GFLOP | Pesos (GB) | AI core | AI con activaciones | vs ridge 403 |
|---|---|---|---|---|---|
| AR Qwen2.5-7B decode, n_ctx 328 | 14,3 | 14,1 | 1,0 | 1,0 | memoria |
| AR Qwen2.5-7B prefill, 200 tokens (1 logit) | 2627 | 14,1 | 186 | 160 | memoria |
| Fast-dLLM v2 7B, forward de bloque (q 32, n_ctx 224) | 455 | 14,1 | 32,2 | 31,3 | memoria |
| LLaDA-8B, canvas 456 (sin caché) | 6947 | 15,0 | 463 | 335 | borde: compute en core, memoria con activaciones |
| Dream-7B, canvas 456 (escribe 456 de KV) | 6532 | 14,1 | 461 | 337 | ídem |

  Por token generado del forward de bloque de Fast-dLLM v2: 455 GFLOP con 1 token por forward, 182 con 2,5, 57 con 8 (la TPF real sale de las trazas) `[hipótesis]`. Contra la nota del 02/11: AR decode ~1 y v2 ~32 coinciden; para LLaDA/Dream la nota daba ~360-370 y acá da 461-463 sin activaciones y 335-337 con ellas, así que si quedan por encima o por debajo del ridge depende del modelo de activaciones, que no está medido.
- **Por muestra, trazas sintéticas** `[hipótesis: estimación analítica; prompt 200, 256 tokens generados, batch 1; la TPF y k son supuestos, no medidos]`: AR Qwen2.5-7B 256 forwards, 6,27 TFLOP, 24,5 GFLOP por token (el prefill pesa: el decode solo es 14,3), AI core 1,7. Fast-dLLM v2 7B (prefill 192 + 9 bloques de 32, un commit por bloque; el último bloque pasa de 456 a 480): TPF 1 → 527 GFLOP/token; TPF 2,5 → 230; TPF 8 → 89; AI ~33-36. LLaDA (canvas 456, 256/k forwards): k = 1 → 6947, k = 2 → 3473, k = 4 → 1737 GFLOP por posición del canvas; por token de contenido es más, porque el canvas también llena las posiciones después del stop.
- Fast-dLLM v2 calcula los logits de las 192 filas del prefill (`n_logit_pos = usable`, `fast_dllm_v2.py:139`): ~209 GFLOP de LM head que no se usan salvo la última fila `[hipótesis: aritmética]`.
- **Fast-dLLM v2, código real** `[medido: tests/integration/test_speed_cost_trace.py, config chico aleatorio del 1.5B en 25093b6f, CPU]`: la caché la escriben el prefill y cada commit (32 posiciones por capa), nunca un decode; el largo de caché que encuentra la atención antes de las posiciones propias es `n_ctx − q` en cada decode y commit (espía sobre `DynamicCache.update` y `cache[capa]`); con SDPA forzado a MATH (el código fija SDPA en `modeling.py:237`) `FlopCounterMode` coincide exacto con el total analítico, atención incluida, así que los `n_ctx` de las filas son correctos. AR con el adaptador real y el loop (eager): FLOPs totales de la muestra exactos, escrituras de caché P y luego 1 por decode, y lecturas `n_ctx − 1` por decode. La copia de `torch.cat` (`kv_copy`) se toma igual a las lecturas; no se midió aparte.
- Las activaciones del modelo simple son grandes en los forwards largos (2,2 GB en el prefill AR de 200 tokens, 5,7 GB en el canvas de LLaDA) y suponen cero reutilización en L2; son una cota pesimista `[hipótesis]`.

## Campos que convendría agregar a la traza (PR aparte, contrato compartido)

- Por forward en `cost`: `kv_read_tokens`, `kv_write_tokens` (y opcionalmente `kv_copy_tokens`), escritos por el adaptador, para no depender de la tabla por familia de `speed/cost.py`.
- Por forward: `batch` (hoy siempre 1).
- En el manifest: dimensiones de arquitectura (`ArchDims`) y la política de KV, para que el costo de una corrida no dependa de releer el config.
- Opcional en `totals`: `flops_est`, `bytes_est`, `ai_est` (ya propuestos por la auditoría del 31/10).

## Preguntas abiertas

- ¿Cuenta `FlopCounterMode` bien la atención en GPU con flash/mem-efficient SDPA? Sin probar (requiere GPU).
- La escritura descartable de Dream también está en el sampler oficial: `self(x, attention_mask, tok_idx)` sin `use_cache` (`tests/support/official_dream.py:426`, copia verbatim de `generation_utils.py`) `[fuente: copia verbatim en el repo]`. ¿Pasar `use_cache=False` en el adaptador? Cambiaría el costo, no los tokens `[hipótesis]`; es decisión del equipo (paridad de costo con el oficial vs costo mínimo).
- El modelo de activaciones es una cota simple, no medida; validarlo con `torch.profiler` (bytes DRAM con Nsight) en la L4.
- Nemotron-Labs-Diffusion-8B: tipos de capa y claves del config sin verificar; no está en el registro.
