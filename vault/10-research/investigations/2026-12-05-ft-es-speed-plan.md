---
type: research
status: draft
created: 2026-12-05
updated: 2026-12-05
author: ciro
written_by: claude-code
tags: [research, ft-es, lora, peft, speed, timing, nemotron, stage-2, plan]
stage: 2
related: ["[[2026-12-05-ft-es-lora-forward-cost]]", "[[2026-12-05-ft-es-eval]]", "[[2026-12-04-ft-es-training]]", "[[2026-12-01-nemotron-spanish-finetune-design]]", "[[runbook-gcp-l4]]", "[[open-questions]]", "[[2026-12-05-ciro-ft-es-speed-options]]"]
---

# ft-es: qué opciones valen la pena para que el modelo con adapter sea más rápido, y cómo medirlas

> **Sin revisión humana.** Análisis y plan de Claude Code del 2026-12-05. Ninguna opción se probó en GPU. Lo `[medido]` sale de las trazas y tablas que ya existían del checkpoint 1 y de un cálculo en CPU; las proyecciones son `[hipótesis]`. Falta la crítica de Codex (sección al final) y la aprobación de Ciro.

## Pregunta

¿Qué cambios hacen que M2 (Nemotron-Labs-Diffusion-3B + LoRA r 32) sea más rápido en reloj sin reentrenar, cuánto se espera de cada uno, y cuál es la medición mínima en la L4 que decide entre ellos?

## Respuesta corta

1. **Pesos fusionados para las pasadas bidireccionales** (W + s·BA en bf16, una segunda copia que el forward elige cuando el adapter está prendido): el costo extra del adapter baja a ~0. Proyección a B = 32: M2 pasaría de 1,23× a ~0,91× el tiempo de M0 `[hipótesis]`. El riesgo numérico que temíamos no aparece en CPU: el error de salida es el mismo que el del camino actual `[medido, CPU, entrada sintética]`.
2. **LoRA fusionado en el lugar** (bf16, `addmm_` sobre la salida del base, `s` dentro de B): ~0,96× sin memoria extra `[hipótesis]`.
3. **Adapter en bf16 con PEFT** (`autocast_adapter_dtype=False`): una línea, ~1,04× `[hipótesis]`. Sirve además para probar el modelo de tráfico de memoria.
4. **Medir a B = 1 y B = 8**: no es una optimización, es el régimen donde el ahorro de forwards de M2 llegaría al reloj. Proyección con el adapter actual: M2 entre 0,85× y 1,0× M0 a B = 1 `[hipótesis]`.
5. **`finished_rows: drop`** (ya implementado): ~−35 % del tiempo de decode para M0 y M2 por igual `[hipótesis]`. No cambia la relación M2/M0 y cambia el protocolo: lectura aparte.
6. Quedan afuera del plan mínimo: `torch.compile`, LoRA en menos módulos (reentrenar), bloques asíncronos por fila y un kernel de atención para batches con padding.

Plan mínimo en la L4: ~2,1 L4-h (~2,7 con margen), **~1,6-2,3 USD** `[hipótesis: precio 0,74-0,85 USD/h]`. Detalle abajo.

## Notas del vault y código existente consultados

- Notas: [[2026-12-05-ft-es-lora-forward-cost]] (diagnóstico y seis opciones), [[2026-12-05-ft-es-eval]], `results/ft-es/checkpoint-1/RESULT.md` (Timing, D2), reporte del checkpoint 1 (sección 7 y `data/lora_cost*.csv`, `data/time_decomposition.csv`, `data/timing_batches.csv`).
- Código: `src/dllm_planners/models/nemotron_lora.py` (`apply_adapter_mode` prende el adapter solo en forwards bidireccionales), `models/nemotron.py` (`diffusion_mode`), `models/nemotron_batch.py` (loop por batch: prefill causal, forwards de decode bidireccionales B × 32 contra la caché, commit causal por bloque; `finished_rows: keep|drop`), `models/nemotron_attention.py` (SDPA con máscara de padding explícita), `scripts/ft_diagnostics.py timing` (`record_steps=False`, un pase por batch).
- Hallazgo: la corrida del bench del checkpoint 1 guardó `t_forward_ms` por forward con sincronización de CUDA alrededor de `model(...)` (`record_steps=True`). Con eso se separa el tiempo del modelo por rol (prefill, decode, commit) sin GPU. El análisis está en `reports/experiment_3_ft_es/speed_options/` (`analyze_traces.py`, `merge_precision.py`, tablas en `data/`).

## Lo que dicen los datos existentes

Todo lo de esta sección es del checkpoint 1, MGSM-es, PARD τ 0,9, en la L4, 7 batches congelados (6 × 32 + 1 × 8), una medición por batch.

### 1. Dónde va el tiempo

`[medido: reports/experiment_3_ft_es/speed_options/data/time_split.csv]`: el tiempo del job de timing (`record_steps=False`) partido con el tiempo de modelo de las trazas del bench (otra corrida, mismos batches).

| | M0 | M1 | M2 |
|---|---|---|---|
| total del timing (s) | 443,9 | 533,7 | 546,9 |
| forwards de decode, modelo (s) | 393,6 | 487,5 | 501,1 |
| commit (s) | 19,6 | 20,3 | 20,5 |
| prefill (s) | 4,0 | 4,0 | 4,0 |
| resto: arnés, planner, `block_view` (s) | 26,7 (6,0 %) | 21,9 (4,1 %) | 21,2 (3,9 %) |

- El decode bidireccional es el 89-92 % del tiempo. El arnés en Python pesa poco: ~12 ms por forward del batch.
- El "resto" sale de restar dos corridas distintas (timing contra bench), así que es aproximado `[hipótesis: las dos corridas tienen el mismo tiempo de GPU por forward]`.

### 2. El costo extra del adapter es proporcional a los tokens, no fijo

`[medido: data/forward_times.csv, data/decode_by_ctx.csv]`

| forward | M0 (ms) | M2 (ms) | M2 − M0 |
|---|---|---|---|
| decode, B = 32 (1.024 tokens de consulta), media | 214,3 | 301,6 | +87,3 (+41 %) |
| decode, B = 8 (256 tokens), media | 63,0 | 84,2 | +21,2 (+34 %) |
| commit, B = 32 (adapter apagado) | 221,6 | 224,4 | +2,9 (+1 %) |

- Con 4× tokens, 4,1× costo extra. Un ajuste lineal de los dos puntos da ~0 ms de costo fijo por forward (M2: 11,7 ms de ordenada contra 12,5 ms de M0) `[medido: dos puntos; la extrapolación es hipótesis]`. Lo que cuesta escala con los tokens: tráfico de memoria de tensores intermedios. Los lanzamientos de kernels de las 182 capas LoRA no son lo que pesa a B = 32 `[hipótesis apoyada en esto]`.
- El costo extra no depende del largo de la caché: +89 ms con contexto 0-127 y +85 ms con 640-767 (por bin de 128) `[medido]`. La atención no tiene LoRA, así que es lo esperable.
- El adapter apagado (commit) cuesta ~1 %: el encendido por forward y la rama `disable_adapters` de PEFT no son el problema `[medido]`.
- M1 y M2 cuestan lo mismo por forward (300,9 contra 301,6 ms): mismo adapter, mismo r `[medido]`.
- Para M0 el forward tampoco está cerca del techo: el decode a B = 32 pasa de 168 ms (contexto < 128) a 274 ms (contexto ≥ 640) `[medido]`. La atención con máscara explícita parece cara `[hipótesis: SDPA con máscara no usa el kernel flash]`. Afecta a todos los modelos por igual.

Cuenta de tráfico `[hipótesis: conteo operación por operación del forward de PEFT 0.22.0, tuners/lora/layer.py L1177-1218, con d_in = 27.648 y d_out = 30.720 sumados sobre las 7 proyecciones]`, en bytes por token y por capa:

| camino | bytes/token/capa | extra por forward de decode a B = 32 |
|---|---|---|
| PEFT fp32 (hoy) | 10·d_in + 24·d_out ≈ 1,01 MB | 87,3 ms `[medido]` |
| PEFT bf16 | 2·d_in + 12·d_out ≈ 0,42 MB | ~36 ms |
| fusionado en el lugar, bf16 | 2·d_in + 4·d_out ≈ 0,18 MB | ~15 ms |
| pesos fusionados | 0 | ~0 ms |

1,01 MB × 26 capas × 1.024 tokens ≈ 27 GB por forward; a ~300 GB/s son ~90 ms, cerca de los 87 ms medidos.

### 3. Dos tercios de cada forward del batch se gastan en filas que no avanzan

`[medido: data/row_slots.csv]`, sobre los lugares fila × forward de decode:

| | M0 | M1 | M2 |
|---|---|---|---|
| activas (la fila tiene máscaras en su bloque) | 34,6 % | 32,0 % | 28,9 % |
| ociosas en el bloque (su bloque terminó, el de otra fila no) | 23,4 % | 25,9 % | 29,2 % |
| terminadas, que siguen en el batch (`keep`) | 42,0 % | 42,1 % | 41,8 % |

- M2 termina sus bloques en menos forwards y espera más a la fila más lenta: por eso −22 % de forwards por fila se vuelven −9 % por batch.
- Sacar las filas terminadas (`finished_rows: drop`, ya implementado en `nemotron_batch.py`) bajaría el tiempo de decode ~35 % para los dos (M0 393,6 → 254,6 s; M2 501,1 → 324,4 s) `[hipótesis: ajuste lineal del tiempo por forward en filas, de B = 8 y B = 32, sin efecto del contexto; data/projections.csv]`. La relación M2/M0 no cambia.
- Las ociosas en el bloque solo se recuperan con bloques asíncronos por fila (cada fila en su propio bloque): ingeniería grande, fuera de este plan.

### 4. Fusionar el delta en bf16 no pierde más que el camino actual

`[medido, CPU: data/merge_precision.csv; capas 0, 13 y 25, las 7 proyecciones, 21 matrices; pesos base leídos por rango del safetensors de la revisión fijada, adapter M2 ckpt-p100]`

- El delta de M2 es grande frente a la grilla de bf16: mediana de |ΔW| / |W| entre 0,64 % y 2,5 % (mediana 1,4 %); una unidad de bf16 es 0,4-0,8 % del valor.
- Al guardar W + ΔW en bf16, el delta efectivo conserva la dirección: coseno 0,976-0,998 con el delta exacto, error relativo 7-22 %, y se pierde entero en 8-29 % de las entradas.
- Pero a la salida, con x ~ N(0, 1) redondeada a bf16, el error contra el resultado exacto en fp64 es el mismo en los tres caminos: ||err|| / ||y|| = 2,26-2,37 × 10⁻³ para PEFT fp32 (hoy), PEFT bf16 y fusionado. Medido contra la contribución del LoRA, ||err|| / ||ΔW x|| = 0,09-0,35 en los tres, también iguales.
- Por qué `[hipótesis]`: el camino actual ya redondea a bf16 dos veces la salida (la del base y la suma). Ese ruido es del mismo tamaño que el de redondear los pesos fusionados.
- Límites: activaciones sintéticas, sin outliers; capa por capa, no el modelo entero. El error de redondeo de los pesos es fijo (el mismo para toda entrada) y el de la salida no. Hay que confirmarlo de punta a punta (logits y salidas), que es parte del plan.
- Contexto: un paper de 2026 reporta que fusionar en bf16 pierde ~2/3 de la norma de un delta muy chico (mediana ~1,5 % de una unidad de bf16, en un modelo de ~120B) `[reportado por un subagente (arXiv 2611.32064, sección 2); no lo leí yo]`. Nuestro delta está en el orden de 1-4 unidades de bf16 (1,4 % sobre 0,4-0,8 %), más de 100 veces ese caso, así que no se aplica.

## Fuentes externas

| Fuente | URL | Qué aporta |
|---|---|---|
| PEFT 0.22.0, `tuners/lora/layer.py` L1177-1218 | https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/layer.py | Forward sin fusionar: `x` se castea al dtype del adapter; `result + lora_B(lora_A(x)) * scaling`; `.to(torch_result_dtype)`. Releído en `.venv` `[fuente, leído]`. |
| PEFT 0.22.0, `tuners_utils.py` L2326-2341 y L2849-2870 | https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/tuners_utils.py | `_cast_input_dtype` no castea si los dtypes coinciden; `cast_adapter_dtype` no hace nada con `autocast_adapter_dtype=False`, así que el adapter queda en bf16 `[fuente, leído]`. |
| PEFT 0.22.0, `layer.py` L1054-1170 (merge, unmerge) | mismo archivo | `merge` suma el delta al peso bf16 en el lugar; `unmerge` resta en bf16 y no es exacto: cambiar entre fusionado y no fusionado por forward acumula error. Hay que guardar dos copias `[fuente: subagente; mecanismo coherente con el código leído]`. |
| PEFT, guía de `torch.compile` | https://huggingface.co/docs/peft/main/en/developer_guides/torch_compile | La inferencia con LoRA y `disable_adapter()` funcionan compiladas, pero los graph breaks pueden hacerlo más lento que lo esperado; no da números de velocidad `[fuente: subagente]`. |
| PyTorch 2.9, recompilación | https://docs.pytorch.org/docs/2.9/_sources/compile/programming_model.recompilation.md.txt | Guardas sobre valores de Python; límite de 8 recompilaciones por código; formas dinámicas automáticas tras la primera recompilación `[fuente: subagente]`. |
| Unsloth, `kernels/utils.py` `matmul_lora` | https://github.com/unslothai/unsloth/blob/main/unsloth/kernels/utils.py | Implementa la opción 2: `addmm_` de `XA` y `B` con `alpha = s` sobre la salida del base, en el dtype de la activación `[fuente: subagente, cita textual del código; no lo abrí yo]`. |
| EpiLoRA, Punica | https://arxiv.org/pdf/2611.03899, https://arxiv.org/pdf/2310.18547 | Sobrecosto del LoRA sin fusionar en decode o B = 1 (+42-55 % por capa en vLLM); nada a ~1.000 tokens por forward. No se aplica directo a nuestro caso `[reportado por un subagente; no leídos por mí]`. |

## Opciones, en orden

Proyecciones a B = 32 con `keep` (el protocolo de los checkpoints), suponiendo que los tokens no cambian: `data/projections.csv` `[hipótesis]`.

| # | Opción | Reentrenar | M2 / M0 esperado (hoy 1,23) | Riesgo | Código |
|---|---|---|---|---|---|
| 1 | **Pesos fusionados para las pasadas bidireccionales.** En la carga se calcula W' = bf16(W + s·BA) en fp32 por capa y se guarda al lado de W. El forward de cada capa LoRA usa W' si el adapter está prendido y W si no; lo sigue decidiendo `apply_adapter_mode`. | no | ~0,91 | Numérico: en CPU, igual que hoy (§4). Memoria: +6,05 GB `[hipótesis: cuenta, data/lora_cost_summary.csv del reporte del checkpoint 1]`; pico ~16 GiB de 22 (10,15 GiB medidos en el gate + la copia) `[hipótesis]`. No entraría con el 8B en 24 GB `[hipótesis: ~16 GB de pesos más una copia de las proyecciones de tamaño parecido]`. | ~40 líneas + tests en CPU |
| 2 | **LoRA fusionado en el lugar, bf16.** `out = base(x)`; `out.view(-1, d_out).addmm_(x @ Aᵀ, (s·B)ᵀ)`; sin cast de `x`. | no | ~0,96 | Numérico: adapter en bf16, igual que hoy en CPU (§4). Sin memoria extra; sirve para el 8B. | ~40 líneas + tests |
| 3 | **Adapter en bf16 con PEFT** (`autocast_adapter_dtype=False` o castear después de cargar). | no | ~1,04 | El mismo numérico que la 2. Mide el punto medio del modelo de tráfico: si no da ~36 ms extra, el modelo está mal y hay que revisar el orden. | 1 línea |
| 4 | **Medir a B = 1 y B = 8** (régimen, no optimización). | no | B = 1: 0,85-1,0 con el adapter de hoy; ~0,78 con la 1 | A B = 1 el forward está limitado por leer los pesos (~25 ms) y pueden pesar los lanzamientos de kernels de LoRA; la extrapolación lineal no vale ahí. | parámetro del timing |
| 5 | **`finished_rows: drop`.** | no | no cambia (~−35 % para los dos) | Cambia el protocolo de la comparación: lectura aparte. Las filas dan los mismos tokens por diseño; en bf16 pueden cambiar en empates `[hipótesis; `batch_agreement.py --keep-vs-drop` lo mide]`. | ya existe |
| 6 | `torch.compile` del forward bidireccional. | no | incierto; acelera también a M0 | Código remoto, `DynamicCache` que crece, 182 banderas que alternan: recompilaciones y graph breaks probables; PEFT no publica números. | alto |
| 7 | LoRA solo en atención, o r menor. | sí | ~−2/3 del costo extra sin fusionar | Prohibido sin Ciro (adapters fijos). Con la 1 o la 2 deja de hacer falta. | — |
| 8 | Bloques asíncronos por fila; kernel de atención para batches con padding. | no | ataca el 29 % ocioso y la atención, para todos | Ingeniería grande; no es del adapter. | grande |

Por qué la 1 primero aunque gaste memoria: es la única que lleva el costo extra a cero sin depender del tamaño de los intermedios, y el riesgo que la frenaba (perder el delta en bf16) no apareció en CPU. La 2 es el plan B si la memoria molesta o si se quiere algo que sirva para el 8B. La 3 se mide porque es gratis y valida el modelo de tráfico.

## Plan de medición

### Fase 0: código, sin GPU

1. `lora_impl` en `models/nemotron_lora.py`: `peft-fp32` (hoy, por defecto), `peft-bf16`, `fused-bf16` y `merged-bf16`. Las variantes respetan `_disable_adapters`, `adapter_forced_off` y la huella del adapter; con el adapter apagado el forward es el del base bit a bit, así que X1 y X2 siguen valiendo.
2. Tests en CPU con el modelo chico de código real (`tests/oracle/`): con el adapter prendido, cada variante coincide con `peft-fp32` dentro de una tolerancia de bf16; con el adapter apagado, igualdad exacta con el base; una prueba de que `merged-bf16` nunca usa W' en un forward causal.
3. `ft_diagnostics.py timing`: `--lora-impl`, `--batch-size` (B distinto al de la spec, con los mismos ítems), `--finished-rows`, `--repeats`, y que guarde por ítem los ids de salida y los contadores (NFE, tokens) para puntuar sin otra corrida.
4. `ft_diagnostics.py fwd-bench` (nuevo): estados reales de PARD fijos, forwards de decode repetidos con eventos de CUDA (mediana y rango intercuartil), y fidelidad contra `peft-fp32` (máxima diferencia de logits; acuerdo del argmax en las posiciones con máscara). Opcional: `--profile` con `torch.profiler`.

### Fase 1: microbenchmark en la L4 (~25 min)

- Variantes: M0 (adapter forzado apagado), `peft-fp32`, `peft-bf16`, `fused-bf16`, `merged-bf16`.
- B ∈ {1, 8, 32} × 2 largos de caché (~150 y ~450) × 10 forwards de calentamiento + 50 medidos.
- Piso de ruido numérico: la misma fila calculada sola (B = 1) y dentro de B = 32, con `peft-fp32`. Una variante pasa si su acuerdo de argmax con `peft-fp32` no es peor que ese piso.
- Profiler de un forward a B = 32 para M0 y `peft-fp32`: confirma si el costo extra son los kernels elementales.
- Decide qué variante va a la fase 2: la más rápida que pase el piso. Si ninguna pasa, se para y se le pregunta a Ciro.

### Fase 2: de punta a punta en la L4 (~1,5 h)

Los 200 ítems de MGSM-es, PARD τ 0,9, los mismos batches congelados, salidas guardadas.

| corrida | modelos | pases | min aprox. `[hipótesis: tiempos del checkpoint 1]` |
|---|---|---|---|
| B = 32, `keep` (comparable con el checkpoint 1) | M0, M2 `peft-fp32`, M2 mejor variante | 2, en orden A-B-C-C-B-A | ~47 |
| B = 1 | M0, M2 `peft-fp32`, M2 mejor variante | 1 | ~30 |
| B = 32, `drop` (opcional) | M0, M2 mejor variante | 1 | ~10 |

### Fase 3: lectura, sin GPU

- Tiempo: segundos por muestra y relación con M0 a cada B, uno al lado del otro, con los dos pases.
- Fidelidad de la variante contra M2 `peft-fp32` de la misma sesión: salidas idénticas, tokens por forward, NFE y aciertos, con IC pareado. Piso: M2 `peft-fp32` a B = 1 contra B = 32, que solo cambia la numérica.
- Criterio para adoptar una variante: más rápida que `peft-fp32` en los dos pases y con divergencia no mayor al piso. Con n = 200 los aciertos solo detectan cambios grandes, así que el criterio principal es la fidelidad.

### Costo

| | L4-h |
|---|---|
| arranque, `git pull`, cargas y calentamientos (~10 cargas) | ~0,3 |
| fase 1 | ~0,4 |
| fase 2 | ~1,5 |
| total | ~2,1 (~2,7 con 30 % de margen) |

A 0,74-0,85 USD/h: **~1,6-2,3 USD** `[hipótesis: precio, como en [[2026-12-05-ft-es-eval]]]`. Quedan ~12 USD de crédito. Versión más barata (~1 L4-h, ~0,8 USD): fase 1 completa más una sola pasada a B = 32 y B = 1 de M2 con la mejor variante; pierde la repetición y la comparación en la misma sesión.

### Lo que no cambia

- La comparación preregistrada sigue con `peft-fp32`, `keep` y B = 32. Esto es un diagnóstico aparte.
- Usar una variante en el checkpoint 3 cambiaría el protocolo y dejaría sus tiempos sin comparar con los checkpoints 1 y 2: lo decide Ciro.
- Kernel 1017 y driver 580.178.04, como en el resto de las corridas en la L4.

## Crítica de Codex y cómo se resolvió

Pendiente.

## Preguntas abiertas

- ¿El error de §4 se mantiene con activaciones reales (outliers) y de punta a punta? Lo responde la fase 1.
- ¿A B = 1 qué pesa más: leer los pesos, los lanzamientos de kernels de LoRA o el arnés? Lo dice el profiler a B = 1, si se agrega.
- ¿Por qué el decode de M0 crece de 168 a 274 ms con el contexto? `[hipótesis: SDPA con máscara explícita]`. No es del adapter; afecta todas las mediciones de velocidad del proyecto.
- ¿Conviene, para el paper, reportar la velocidad a B = 1 además de B = 32? Decide Ciro después de la fase 2.
