---
type: research
status: draft
created: 2026-12-05
updated: 2026-12-12
author: ciro
written_by: claude-code
tags: [research, ft-es, lora, peft, speed, timing, nemotron, stage-2, plan]
stage: 2
related: ["[[2026-12-05-ft-es-lora-forward-cost]]", "[[2026-12-05-ft-es-eval]]", "[[2026-12-04-ft-es-training]]", "[[2026-12-01-nemotron-spanish-finetune-design]]", "[[runbook-gcp-l4]]", "[[open-questions]]", "[[2026-12-05-ciro-ft-es-speed-options]]"]
---

# ft-es: qué opciones valen la pena para que el modelo con adapter sea más rápido, y cómo medirlas

> **Sin revisión humana de los números.** Análisis y plan de Claude Code del 2026-12-05, criticado por Codex (GPT-6.2-Astra, high). Ninguna opción se probó en GPU. Lo `[medido]` sale de las trazas y tablas que ya existían del checkpoint 1 y de un cálculo en CPU; las proyecciones son `[hipótesis]`.
>
> **Decisiones de Ciro (2026-12-05):** aprobó el plan después de la explicación de cada prueba; los límites de aceptación se eligen después de ver los datos; la rama no se mergea todavía; la fase 0 (código, sin GPU) arranca en esta rama. Cada sesión de GPU sigue necesitando su OK.

## Pregunta

¿Qué cambios hacen que M2 (Nemotron-Labs-Diffusion-3B + LoRA r 32) sea más rápido en reloj sin reentrenar, cuánto se espera de cada uno, y cuál es la medición mínima en la L4 que decide entre ellos?

## Respuesta corta

Hay dos palancas distintas y conviene ordenarlas por separado (crítica 2 de Codex):

- **Segundos absolutos de M2.** Lo que más pesa no es el adapter sino el batch: dos tercios de cada forward de decode se gastan en filas que no avanzan. **Correr cada forward de decode solo con las filas activas** (compactación; idea de Codex) bajaría M2 de 547 s a ~207 s con el adapter de hoy, y ~173 s con LoRA fusionado `[hipótesis: proyección de las trazas]`. Es un cambio del motor, no del adapter, y le sirve también a M0 (444 → ~203 s). Es la proyección más débil: con compactación el 64 % de los forwards de M2 tendrían menos de 8 filas, donde el ajuste no tiene datos.
- **Relación M2/M0 a igual protocolo** (lo que cuesta el adapter). **LoRA fusionado en el lugar en bf16** saca ~84 % del costo extra: 1,23 → ~0,96 con `keep` y ~0,85 con compactación `[hipótesis]`. Su salida queda cerca de la actual (difiere en ~2,7 % de los elementos por capa `[medido, CPU]`). **Pesos fusionados** sacan el 100 % (~0,90 y ~0,82), pero su salida se aleja de la actual tanto como un ruido independiente (49 % de los elementos) y usan +6 GB. Con pocas filas por forward el costo del adapter es chico y pueden pesar más los lanzamientos de kernels, así que este orden se decide con tiempos a B chico.

Orden propuesto para implementar y medir:

1. Compactación de filas activas en los forwards de decode (motor; todos los modelos).
2. LoRA fusionado en el lugar, bf16 (adapter).
3. Pesos fusionados para las pasadas bidireccionales (adapter; se mide en el microbenchmark y se adopta solo si la ganancia sobre la 2 lo justifica).
4. Adapter en bf16 con PEFT (una línea; valida el modelo de tráfico).
5. `finished_rows: drop` con el adapter de hoy (ya existe; medirlo es gratis).
6. B = 1 como lectura aparte.

Quedan afuera: `torch.compile`, LoRA en menos módulos (reentrenar), bloques asíncronos por fila y un kernel de atención para batches con padding.

Plan en la L4: ~3,4 L4-h en dos sesiones (~4,4 con margen), **~2,5-3,7 USD** `[hipótesis: precio 0,74-0,85 USD/h]`. Versión mínima: ~1,8 L4-h, ~1,3-1,5 USD.

**Fase 1 hecha (L4, 2026-12-06; resultados en la sección "Fase 1: resultados").**
- Los pesos fusionados cuestan lo mismo que M0 en todos los B `[medido]`.
- El LoRA fusionado en el lugar cuesta +3-4 % a B = 32, pero +15-17 ms fijos a B ≤ 4 `[medido]`. A B chico pesa un costo fijo del adapter que el ajuste lineal no veía.
- Las tres variantes cambian las decisiones de PARD tan seguido como cambiar la composición del batch (~2 %) `[medido]`.
- Proyección con esos tiempos `[hipótesis]`:
  - con `keep`, M2/M0: 1,21 hoy, 0,93 fusionado en el lugar, 0,90 pesos fusionados;
  - con compactación: 1,16 hoy, 0,94 y 0,84;
  - el total de M2 bajaría de ~549 s a ~192 s con pesos fusionados y compactación.

**Fase 2 hecha (L4, 2026-12-06; ver "Fase 2: resultados").** Medido de punta a punta, dos pasadas idénticas.
- M2/M0 a B = 32 con `keep`: 1,24 hoy, 0,96 en el lugar, **0,86 con pesos fusionados**.
- Con compactación: 1,11, 0,95 y **0,85**; M2 con pesos fusionados y compactación tarda 0,42 de M0 de hoy.
- A B = 1: 1,48, 1,04 y **0,79**.
- Aciertos, tokens por forward y NFE no se movieron más allá del ruido de n = 200; las salidas cambian en el 25-38 % de los ítems.

## Notas del vault y código existente consultados

- Notas: [[2026-12-05-ft-es-lora-forward-cost]] (diagnóstico y seis opciones), [[2026-12-05-ft-es-eval]], `results/ft-es/checkpoint-1/RESULT.md` (Timing, D2), reporte del checkpoint 1 (sección 7 y `data/lora_cost*.csv`, `data/time_decomposition.csv`, `data/timing_batches.csv`), `results/nemotron/smoke/report.md` §4.
- Código: `src/dllm_planners/models/nemotron_lora.py` (`apply_adapter_mode` prende el adapter solo en forwards bidireccionales), `models/nemotron.py` (`diffusion_mode`), `models/nemotron_batch.py` (loop por batch: prefill causal; forwards de decode bidireccionales B × 32 contra la caché con `use_cache=False`; commit causal por bloque; `finished_rows: keep|drop`, que ya saca filas de la caché con `batch_select_indices` y actualiza la máscara de padding), `models/nemotron_attention.py` (SDPA con máscara de padding explícita), `scripts/ft_diagnostics.py timing` (`record_steps=False`, un pase por batch).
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

`[medido: data/forward_times.csv, data/decode_by_ctx.csv, data/decode_fit.csv]`

| forward | M0 (ms) | M2 (ms) | M2 − M0 |
|---|---|---|---|
| decode, B = 32 (1.024 tokens de consulta), media | 214,3 | 301,6 | +87,3 (+41 %) |
| decode, B = 8 (256 tokens), media | 63,0 | 84,2 | +21,2 (+34 %) |
| commit, B = 32 (adapter apagado) | 221,6 | 224,4 | +2,9 (+1 %) |

- Ajuste por mínimos cuadrados sobre todos los forwards de decode, t = a + b·filas + c·filas·caché (caché física: ancho del prompt con padding + 32 por bloque): M0 a 18,1 ms, b 4,31 ms/fila, c 5,69 ms/fila por 1.000 de caché; M2 a 16,8, b 7,19, c 5,41. Desvío del residuo ~4,5 ms `[medido]`. El adapter suma ~2,9 ms por fila (~90 µs por token), nada fijo por forward y nada que dependa de la caché. **Corrección (fase 1):** esto vale entre B = 8 y B = 32; a B ≤ 4 la fase 1 midió un costo casi fijo de +15-42 ms por forward según la variante (ver "Fase 1: resultados").
- Por bins de caché física a B = 32, el costo extra va de +88,7 ms (caché < 128) a +85,5 ms (≥ 640) `[medido]`. La atención no tiene LoRA; es lo esperable.
- El adapter apagado (commit) cuesta ~1 %: el encendido por forward y la rama `disable_adapters` de PEFT no son el problema `[medido]`.
- M1 y M2 cuestan lo mismo por forward (300,9 contra 301,6 ms): mismo r `[medido]`.
- A B grande lo que cuesta es tráfico de memoria de tensores intermedios `[hipótesis apoyada en el ajuste y en el profiler de la fase 1]`; a B chico, la fase 1 muestra un costo fijo que sí serían los lanzamientos de kernels de las 182 capas LoRA `[hipótesis]`.
- El decode de M0 a B = 32 pasa de 173 ms (caché < 128) a 273 ms (≥ 640) `[medido]`. Dos causas posibles, sin separar `[hipótesis]`: la atención con máscara explícita (SDPA con máscara no usa el kernel flash) y que en cada forward de decode el código remoto copia la caché entera de las filas que recibe, `torch.cat([old_k, key_states])` en cada capa, porque con `use_cache=False` no la actualiza `[fuente: modeling_ministral.py L159-162 de la revisión fijada, leído]`. Afecta a todos los modelos por igual.

Cuenta de tráfico `[hipótesis: conteo operación por operación del forward de PEFT 0.22.0, tuners/lora/layer.py L1177-1218; d_in = 28.672 y d_out = 30.720 sumados sobre las 7 proyecciones]`, en bytes por token y por capa:

| camino | bytes/token/capa | extra por forward de decode a B = 32 |
|---|---|---|
| PEFT fp32 (hoy) | 10·d_in + 28·d_out ≈ 1,15 MB | 87,3 ms `[medido]` |
| PEFT bf16 | 2·d_in + 12·d_out ≈ 0,43 MB | ~32 ms |
| fusionado en el lugar, bf16 | 2·d_in + 4·d_out ≈ 0,18 MB | ~14 ms |
| pesos fusionados | 0 | ~0 ms |

1,15 MB × 26 capas × 1.024 tokens ≈ 31 GB por forward; a ~300 GB/s son ~100 ms, del orden de los 87 ms medidos.

### 3. Dos tercios de cada forward de decode se gastan en filas que no avanzan

`[medido: data/row_slots.csv]`, sobre los lugares fila × forward de decode:

| | M0 | M1 | M2 |
|---|---|---|---|
| activas (la fila tiene máscaras en su bloque) | 34,6 % | 32,0 % | 28,9 % |
| ociosas en el bloque (su bloque terminó, el de otra fila no) | 23,4 % | 25,9 % | 29,2 % |
| terminadas, que siguen en el batch (`keep`) | 42,0 % | 42,1 % | 41,8 % |

- M2 termina sus bloques en menos forwards y espera más a la fila más lenta: por eso −22 % de forwards por fila se vuelven −9 % por batch.
- El forward de decode no escribe la caché (`use_cache=False`), así que se puede correr solo con las filas activas: se copian sus filas de caché, se recorta la máscara de padding y el commit sigue con el batch entero. `drop` ya hace una selección parecida, destructiva (`batch_select_indices`). Esto ataca las ociosas y las terminadas a la vez, sin bloques asíncronos.

Proyecciones con el ajuste de §2 `[hipótesis: data/projections.csv; cada política escala el tiempo de decode medido por la razón entre su predicción y la de `keep`; por debajo de 8 filas el ajuste extrapola; la compactación suma una copia de la caché de las filas activas a ~300 GB/s]`:

| total del timing (s); entre paréntesis, relación con M0 de la misma política | `keep` | `drop` | compactación |
|---|---|---|---|
| M0 | 443,9 (1,00) | 293,8 (1,00) | 202,8 (1,00) |
| M2, PEFT fp32 (hoy) | 546,9 (1,23) | 360,9 (1,23) | 207,4 (1,02) |
| M2, PEFT bf16 | 455,2 (1,03) | 303,1 (1,03) | 181,7 (0,90) |
| M2, fusionado en el lugar | 424,0 (0,96) | 283,4 (0,96) | 173,0 (0,85) |
| M2, pesos fusionados | 401,1 (0,90) | 269,0 (0,92) | 166,6 (0,82) |

- Con compactación el tiempo sigue a las filas activas, así que el −22 % de forwards por fila de M2 llega al reloj: es la única política que cambia la relación M2/M0 sin tocar el adapter.
- El ajuste mezcla dos tamaños de batch con prompts distintos (el batch de 8 tiene prompts más cortos; crítica 5 de Codex). La medición de punta a punta decide; los números de esta tabla solo ordenan.
- La columna de compactación es la más extrapolada `[medido: conteo de filas activas por forward de decode en las trazas]`: el 57 % de los forwards de M0 y el 64 % de los de M2 tendrían menos de 8 filas activas, y el 21 % y el 26 % una sola (media 10,3 y 8,7). El ajuste no tiene datos por debajo de B = 8. Ahí el forward está más limitado por leer los pesos y por lanzar kernels, así que el costo del adapter por fila pesa menos y el orden entre variantes puede cambiar (segunda ronda de Codex, crítica 3).

### 4. Fusionar el delta en bf16: tan exacto como hoy, pero lejos de la salida actual

`[medido, CPU: data/merge_precision.csv; capas 0, 13 y 25, las 7 proyecciones, 21 matrices; pesos base leídos por rango del safetensors de la revisión fijada, adapter M2 ckpt-p100; x ~ N(0, 1) redondeada a bf16, 64 tokens]`

- Tamaño del delta, elemento por elemento, en unidades de la grilla de bf16 de su propio peso: mediana 1,2-4,4 unidades (mediana de las 21: 2,5); percentil 10: 0,15-0,61; percentil 90: 9-33.
- Al guardar W + ΔW en bf16, el delta efectivo conserva la dirección: coseno 0,976-0,998, error relativo 7-22 %, y se pierde entero en 8-29 % de las entradas.
- Contra el resultado exacto en fp64, los cuatro caminos tienen el mismo error: ||err|| / ||y|| = 2,27-2,36 × 10⁻³.
- Contra la salida del camino actual (PEFT fp32), que es lo que importa para comparar con los checkpoints 1 y 2 (crítica 6 de Codex):

| camino | elementos de salida que difieren de PEFT fp32 | ||y − y_fp32|| / error propio de PEFT fp32 |
|---|---|---|
| PEFT bf16 | 2,1-5,8 % (mediana 3,4 %) | 0,13-0,24 |
| fusionado en el lugar (`addmm_`, una sola redondeada) | 1,7-4,6 % (mediana 2,7 %) | 0,11-0,19 |
| pesos fusionados | 48-49 % | 1,39-1,42 |

- Lectura `[hipótesis]`: los pesos fusionados son otra realización igual de exacta del mismo modelo; su error y el del camino actual son casi independientes (1,41 ≈ √2). Por eso sus salidas de punta a punta pueden diferir mucho de las guardadas. El fusionado en el lugar queda cerca: hace las mismas cuentas con una redondeada menos.
- Límites: activaciones sintéticas, sin outliers; capa por capa, no el modelo entero; las diferencias de último bit pueden crecer a lo largo de 26 capas y mover decisiones de PARD cerca de τ. Lo mide la fase 1.
- Contexto: un paper de 2026 reporta que fusionar en bf16 pierde ~2/3 de la norma de un delta muy chico (mediana ~1,5 % de una unidad de bf16, en un modelo de ~120B) `[reportado por un subagente (arXiv 2611.32064, sección 2); no lo leí yo]`. Nuestro delta tiene una mediana de 2,5 unidades, más de 100 veces ese caso, así que no se aplica.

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

| # | Opción | Palanca | Esperable `[hipótesis: data/projections.csv]` | Riesgo | Código |
|---|---|---|---|---|---|
| 1 | **Compactación de filas activas** en los forwards de decode (`decode_rows: all\|active`): se copian las filas de caché de las activas, se recorta la máscara, se corre el forward y se devuelven los logits a sus filas. Commits sin cambio. | motor, todos los modelos | M2 hoy: 547 → ~207 s; M0: 444 → ~203 s; M2/M0 1,23 → 1,02 | Las filas son independientes por diseño, pero en bf16 cambiar la composición del batch puede mover tokens en empates (como el padding: 45/100 idénticas en el smoke de Nemotron, `results/nemotron/smoke/report.md` §4). Cambia el protocolo de tiempo: lectura aparte. El costo de copiar la caché es una estimación. | ~60 líneas + tests en CPU |
| 2 | **LoRA fusionado en el lugar, bf16**: `out = base(x)`; con `x2 = x.reshape(-1, d_in)` (x es [B, 32, d_in]), `out.view(-1, d_out).addmm_(x2 @ Aᵀ, (s·B)ᵀ)`; sin cast de `x`. Respeta `_disable_adapters`. | adapter | `keep`: M2/M0 ~0,96; con la 1: ~0,85 | Numérico: cerca de la salida actual en CPU (§4). Sin memoria extra; sirve para el 8B. | ~40 líneas + tests |
| 3 | **Pesos fusionados para las pasadas bidireccionales**: W' = bf16(W + s·BA) calculado en fp32 al cargar y guardado al lado de W; el forward usa W' con el adapter prendido y W si no. | adapter | `keep`: ~0,90; con la 1: ~0,82 | Salida lejos de la actual (49 % de los elementos por capa, §4): de punta a punta puede cambiar muchas salidas. +6,05 GB `[hipótesis: cuenta, data/lora_cost_summary.csv del checkpoint 1]`, pico ~16 GiB de 22. No entraría con el 8B en 24 GB `[hipótesis]`. | ~40 líneas + tests |
| 4 | **Adapter en bf16 con PEFT** (`autocast_adapter_dtype=False`). | adapter | `keep`: ~1,03 | Valida el modelo de tráfico: si no da ~32 ms extra por forward, el modelo está mal y hay que revisar el orden. | 1 línea |
| 5 | **`finished_rows: drop`** con el adapter de hoy. | motor | M2: 547 → ~361 s; M2/M0 sin cambio | Ya implementado; cambia el protocolo de tiempo. Lo supera la 1 si funciona. | ya existe |
| 6 | **B = 1** (régimen, no optimización). | lectura | por el ajuste, +6 % por forward para M2 a B = 1 (24,1 contra 25,6 ms), con −22 % de forwards | A B = 1 el forward está limitado por leer los pesos y pueden pesar los lanzamientos de kernels; el ajuste no tiene datos por debajo de B = 8. | parámetro del timing |
| 7 | `torch.compile` del forward bidireccional. | motor | incierto | Código remoto, `DynamicCache` que crece, 182 banderas que alternan: recompilaciones y graph breaks probables. | alto |
| 8 | LoRA solo en atención, o r menor. | adapter | — | Reentrenar: prohibido sin Ciro. Con la 2 deja de hacer falta. | — |
| 9 | Bloques asíncronos por fila; kernel de atención para batches con padding. | motor | ataca lo que la 1 no cubre (commits, atención) | Ingeniería grande. | grande |

Por qué este orden:

- La 1 es la ganancia absoluta más grande y la única política que deja llegar al reloj el ahorro de forwards de M2. No toca el adapter.
- Entre las del adapter, la 2 antes que la 3: saca ~84 % del costo extra, queda cerca de las salidas ya reportadas y no gasta memoria. La 3 se mide igual en el microbenchmark, por si la diferencia de velocidad justifica su divergencia.
- La 4 cuesta una línea y prueba el modelo de tráfico, que es la base de las proyecciones de la 2 y la 3.

## Plan de medición

### Fase 0: código, sin GPU (OK de Ciro el 2026-12-05; hecho en la rama `cv/perf-ft-es-speed`, ver el log de la sesión)

1. `lora_impl` en `models/nemotron_lora.py`: `peft-fp32` (hoy, por defecto), `peft-bf16`, `fused-bf16` y `merged-bf16`. Las variantes respetan `_disable_adapters`, `adapter_forced_off` y la huella del adapter; con el adapter apagado el forward es el del base bit a bit, así que X1 y X2 siguen valiendo.
2. `decode_rows: all|active` en `models/nemotron_batch.py` (`all` por defecto): selección no destructiva de las filas activas de la caché y de la máscara de padding para el forward de decode.
3. Tests en CPU con el modelo chico de código real (`tests/oracle/`): con el adapter prendido, cada variante coincide con `peft-fp32` dentro de una tolerancia de bf16, con entradas de 3 dimensiones [B, 32, d] (el `addmm_` aplana `x`); con el adapter apagado, igualdad exacta con el base; `merged-bf16` nunca usa W' en un forward causal; `decode_rows: active` da los mismos tokens que `all` en fp32, incluido un batch donde sobreviven filas no consecutivas con padding izquierdo distinto.
4. `ft_diagnostics.py timing --config KEY[,lora_impl=…][,decode_rows=…][,finished_rows=…] … --passes P [--batch-size N] [--limit N]`: varias configuraciones en un job, pasadas de ida y vuelta, una carga por modelo, y por ítem los ids de salida y los contadores (NFE, tokens) en JSONL para puntuar sin otra corrida. La compactación es `decode_rows=active` con `finished_rows=keep` (las filas terminadas también son inactivas).
5. `scripts/fwd_bench.py` (nuevo; lógica en `analysis/fwd_bench.py`, con un observador `on_denoise` en el decoder por batch):
   - estados reales de PARD fijos, incluidos estados con confianzas cerca de τ;
   - forwards de decode repetidos con eventos de CUDA (mediana y rango intercuartil);
   - fidelidad contra `peft-fp32`: la decisión del planner de producción (`threshold-prefix`, τ 0,9) sobre la salida de cada variante, comparada en posiciones y tokens revelados (crítica 3 de Codex), más la diferencia máxima de logits;
   - para la 1, una prueba pareada `all` contra `active` sobre los mismos estados, con sobrevivientes no consecutivas y padding distinto: decisiones de PARD comparadas por id de fila original, y el tiempo de la selección de caché, el forward y la vuelta de los logits medidos juntos (segunda ronda de Codex, crítica 3);
   - opcional: `--profile` con `torch.profiler`.

### Lecturas de fidelidad y de velocidad (sin límites fijados de antemano)

Decisión de Ciro (2026-12-05): los límites de aceptación se eligen después de ver los datos, no antes. Codex había pedido fijarlos antes (crítica 1 de las dos rondas); queda registrado que se eligieron después. Lo que se reporta, siempre contra M2 `peft-fp32` de la misma sesión y los mismos batches:

- **Repetibilidad:** si las dos pasadas de M2 `peft-fp32` con `keep` y B = 32 dan salidas idénticas. Si no, esa divergencia es el piso de ruido.
- **Decisiones (fase 1):** en qué fracción de los estados fijos la selección de PARD (posiciones y tokens) difiere.
- **Métricas de punta a punta (fase 2), n = 200, pareadas:** tokens por forward, NFE y aciertos con IC 95 %.
- **Divergencia de las salidas:** fracción de salidas idénticas y, en las que difieren, dónde empieza la diferencia. Sirve para distinguir un "reemplazo directo" de algo que solo conserva las métricas agregadas.
- `drop` y la compactación se leen igual, contra `keep` del mismo modelo y variante. La diferencia entre B = 1 y B = 32 se reporta aparte, como deriva por batch.
- **Velocidad:** cada comparación tiene un comparador fijo (una variante contra M2 `peft-fp32` con la misma política; una política contra `keep` del mismo modelo y variante) y se reportan las dos pasadas por separado.

### Fase 1: microbenchmark en la L4 (~35-50 min, `scripts/fwd_bench.py`)

- Variantes: M0 (modelo base cargado aparte), `peft-fp32`, `peft-bf16`, `fused-bf16`, `merged-bf16`.
- B ∈ {1, 2, 4, 8, 16, 32} × 2 largos de caché (~200 y ~450: en el batch 0 el prompt más largo ya tiene 200 tokens) × 10 forwards de calentamiento + 50 medidos. Los B chicos importan porque con compactación la mayoría de los forwards tienen menos de 8 filas.
- Fidelidad de decisiones; prueba pareada de la compactación; profiler de un forward a B = 32 para M0 y `peft-fp32`.
- Dos rankings de las variantes: a B = 32 (para `keep`) y con los tiempos por B pesados por la distribución de filas activas de las trazas (para la compactación).
- La fase 1 va en una sesión de VM aparte: se apaga la VM, Ciro mira los datos y elige qué variante(s) pasan a la fase 2. Las corridas de `keep`, `drop` y compactación con el adapter de hoy van a la fase 2 pase lo que pase con las variantes (segunda ronda de Codex, crítica 2).

### Fase 2: de punta a punta en la L4

Los ítems de MGSM-es, PARD τ 0,9, los mismos batches congelados, salidas guardadas. Cada configuración dos veces, en orden de ida y vuelta (A-B-…-…-B-A), para ver deriva.

| configuración | B | ítems | min por pasada `[hipótesis: data/projections.csv y el checkpoint 1]` |
|---|---|---|---|
| M0, `keep` | 32 | 200 | ~7,4 |
| M2 `peft-fp32`, `keep` | 32 | 200 | ~9,1 |
| M2 mejor variante, `keep` | 32 | 200 | ~7,1 |
| M0, `drop` | 32 | 200 | ~4,9 |
| M2 `peft-fp32`, `drop` | 32 | 200 | ~6,0 |
| M0, compactación | 32 | 200 | ~3,4 |
| M2 `peft-fp32`, compactación | 32 | 200 | ~3,5 |
| M2 mejor variante para compactación | 32 | 200 | ~2,9 |
| M0, M2 `peft-fp32`, M2 mejor variante | 1 | 100 | ~5 cada uno `[hipótesis: ~100 forwards × ~25-30 ms]` |

- B = 32: ~44 min por pasada, ~88 min las dos. B = 1: ~15 min por pasada, ~30 min las dos.
- Las decisiones de adopción se leen a B = 32, con las dos pasadas por separado; B = 1 también tiene dos pasadas, así que su lectura de tiempo vale, pero no se usa para la fidelidad.

### Fase 3: lectura, sin GPU

- Tiempo: segundos por muestra y relación con M0 por política y por B, uno al lado del otro, con las dos pasadas.
- Fidelidad según los límites de arriba.
- Se actualiza esta nota con lo medido y se le presenta a Ciro qué adoptar.

### Costo

| | L4-h |
|---|---|
| arranque, `git pull`, cargas y calentamientos (dos sesiones de VM) | ~0,6 |
| fase 1 (dos rondas en orden inverso, 4 políticas por B) | ~0,8 |
| fase 2, B = 32 | ~1,5 |
| fase 2, B = 1 | ~0,5 |
| total | ~3,4 (~4,4 con 30 % de margen) |

A 0,74-0,85 USD/h: **~2,5-3,7 USD** `[hipótesis: precio, como en [[2026-12-05-ft-es-eval]]]`. Quedan ~12 USD de crédito. Versión mínima (~1,8 L4-h, ~1,3-1,5 USD): fase 1 completa más una sola pasada a B = 32 de M0 y M2 `peft-fp32` con `keep` y con compactación, y de M2 con la mejor variante y `keep`; sin `drop`, sin B = 1 y sin repetición, así que no separa una diferencia de la deriva entre pasadas: solo ordena.

### Lo que no cambia

- La comparación preregistrada sigue con `peft-fp32`, `keep` y B = 32. Esto es un diagnóstico aparte.
- Usar una variante o la compactación en el checkpoint 3 cambiaría el protocolo y dejaría sus tiempos sin comparar con los checkpoints 1 y 2: lo decide Ciro.
- Kernel 1017 y driver 580.178.04, como en el resto de las corridas en la L4.

## Fase 1: resultados (L4, 2026-12-06)

> **Sin revisión humana.** Lo corrió Claude Code por SSH en `fs-l4` con el OK de Ciro (2026-12-06).

**Condiciones** `[medido: results/ft-es/speed/fwd-bench/manifest.json; uname y nvidia-smi al preparar]`:
- Máquina: L4, driver 580.178.04, kernel 7.0.0-1017-gcp; código en `cv/perf-ft-es-speed` @ `8e3bd29`, sin cambios locales.
- Datos: batch 0 de los batches congelados de MGSM-es (32 prompts de 127-200 tokens); M2 ckpt-p100; PARD τ 0,9; bf16.
- Snapshots de tiempo:
  - caché de 200, bloque 0, las 32 filas activas;
  - caché de 456, 25 filas activas.
- Medición: 10 forwards de calentamiento y 50 medidos por celda; dos rondas en orden inverso; mediana de cada ronda y promedio de las dos.
- Una sola corrida, un solo batch: los ms son de esta L4 y de estos estados.
- La GPU llega a su tope de potencia (72 W, `throttle` 0x4) a B ≥ 16: ~1.000 MHz contra ~1.600-1.850 MHz a B chico, igual en todas las variantes.
- Duración: 29 min la corrida completa, 4 min el smoke; ~1,0 h de VM en total.

**Validación** `[medido]`:
- La decodificación de referencia (con el observador) reprodujo las 32 salidas guardadas de M2 del checkpoint 1: prompt y salida idénticos, 32 de 32, comparados por sha256.
- El campo `reference_run` del manifiesto dice 0 de 32 por un error de formato (comparaba la salida sin el prompt). Se corrigió en el código después de la corrida.

### Tiempo de un forward de decode

`[medido: timing.csv]` ms por forward; `slice` = las primeras B filas, sin copia; B = 32 = forward completo.

| B | M0 | PEFT fp32 | PEFT bf16 | fusionado en el lugar | pesos fusionados | extra sobre M0 (fp32 / bf16 / en el lugar / fusionados) |
|---|---|---|---|---|---|---|
| caché 456: 1 | 44,9 | 86,9 | 67,0 | 60,5 | 45,4 | +42,0 / +22,0 / +15,6 / +0,4 |
| 2 | 52,2 | 93,3 | 76,6 | 69,9 | 53,1 | +41,1 / +24,4 / +17,7 / +0,9 |
| 4 | 53,2 | 93,7 | 76,7 | 70,2 | 53,2 | +40,5 / +23,5 / +17,0 / +0,0 |
| 8 | 72,9 | 96,5 | 79,8 | 77,0 | 72,7 | +23,6 / +6,9 / +4,1 / −0,2 |
| 16 | 133,7 | 170,9 | 140,1 | 139,3 | 131,8 | +37,2 / +6,3 / +5,6 / −2,0 |
| 32 | 240,8 | 324,9 | 261,7 | 249,4 | 239,8 | +84,1 / +20,9 / +8,6 / −1,0 |
| caché 200: 1 | 44,8 | 79,8 | 66,9 | 60,4 | 45,2 | +35,0 / +22,0 / +15,5 / +0,4 |
| 32 | 199,8 | 283,1 | 220,0 | 206,5 | 197,8 | +83,3 / +20,2 / +6,7 / −2,0 |

Lecturas:
- **Pesos fusionados = M0** en todos los B y cachés (dentro de ±2 ms) `[medido]`.
- **A B ≤ 4 el adapter suma un costo casi fijo por forward** `[medido]`: +33-42 ms (fp32), +22-24 (bf16), +15-18 (en el lugar). Corrige §2: el ajuste con B = 8 y B = 32 decía que no había parte fija.
  - `[hipótesis]` A B chico el forward está limitado por lanzar kernels (182 capas con varios kernels extra cada una), no por mover memoria.
- **A B = 32** el costo extra baja como predijo la cuenta de tráfico: fp32 +84 ms (+35 %), bf16 +21 (+9 %), en el lugar +7-9 (+3-4 %) `[medido]`; la cuenta decía ~87, ~32 y ~14 ms.
- **Repetibilidad:** las dos rondas difieren en menos de ±1,5 ms, salvo PEFT fp32 a B chico con caché 200 (ronda 1: 73-81 ms; ronda 2: 87-98 ms) `[medido]`.
- **Memoria pico:** M0 8,9 GiB, PEFT fp32 9,1, PEFT bf16 y en el lugar 9,2, pesos fusionados 14,7 GiB `[medido: max_memory_allocated]`.
- **Profiler** (un forward a B = 32, caché 200, tiempo CUDA propio) `[medido: profile_*.txt]`:
  - M0: 116 ms de GEMM y ~20 ms de copias;
  - PEFT fp32: 161 ms de GEMM (+45: las GEMM del LoRA en fp32), 37 ms de `add`, 34 de `mul` y 43 de copias o casts;
  - en el lugar: 124 ms de GEMM (+8) y el resto como M0;
  - pesos fusionados: como M0.
  - Las ~20 ms de copias de M0 serían la concatenación de la caché del código remoto `[hipótesis]`.

### Compactación

`[medido: timing.csv, compaction_summary.csv]`
- Costo propio de la compactación (copia de filas no contiguas y máscara) contra `slice` con el mismo B:
  - +0,5-3 ms a B = 2-16, salvo +3-8 ms a B = 16 con caché 456;
  - +8-9 ms a B = 1, porque la fila sola pasa por el camino con máscara.
- A B = 25 de 32 activas (caché 456): M0 219,7 contra 240,8 ms (−9 %), PEFT fp32 279,8 contra 324,9 (−14 %).
- Decisiones de PARD compactado contra completo: 98,7 % iguales (35 estados, 617 filas).

### Fidelidad de las decisiones de PARD

`[medido: decisions_summary.csv]` 40 estados repartidos en la decodificación, 777 decisiones de filas activas; referencia: PEFT fp32 en el mismo batch.

| comparación | decisiones iguales | filas con confianza cerca de τ (iguales) | tokens cambiados (todos con margen chico) |
|---|---|---|---|
| PEFT bf16 | 97,8 % | 106 (86,8 %) | 3 |
| fusionado en el lugar | 97,8 % | 97 (86,6 %) | 4 |
| pesos fusionados | 98,1 % | 101 (91,1 %) | 6 |
| PEFT fp32, la fila sola con la misma caché (otra forma de batch) | 97,9 % | 105 (88,6 %) | 4 |

- `[hipótesis]` Las tres variantes cambian las decisiones tan seguido como cambiar solo la forma del batch, y las diferencias se concentran cerca de τ y en empates del argmax. La divergencia del 49 % por capa de los pesos fusionados (§4) no se ve más a nivel de decisiones.
- No mide el efecto de punta a punta (salidas, aciertos): eso es la fase 2.

### Proyección de punta a punta con los tiempos medidos

`[hipótesis: data/phase1_projection.csv de reports/experiment_3_ft_es/speed_options/phase1_projection.py]`
- Método: cada forward de decode de las trazas del checkpoint 1 toma el tiempo medido para sus filas y su caché, interpolado.
- Control: con `keep` reproduce el decode medido del bench (M0 402 contra 394 s; M2 hoy 503 contra 501 s).
- Supone que los tokens no cambian.

Total del timing (s); entre paréntesis, relación con M0 de la misma política:

| | `keep` | `drop` | compactación |
|---|---|---|---|
| M0 | 452,7 (1,00) | 309,4 (1,00) | 228,3 (1,00) |
| M2, PEFT fp32 (hoy) | 548,6 (1,21) | 381,4 (1,23) | 265,8 (1,16) |
| M2, PEFT bf16 | 444,6 (0,98) | 311,8 (1,01) | 225,9 (0,99) |
| M2, fusionado en el lugar | 422,7 (0,93) | 296,9 (0,96) | 214,1 (0,94) |
| M2, pesos fusionados | 406,6 (0,90) | 280,2 (0,91) | 191,6 (0,84) |

- La compactación es la que más ahorra en absoluto, para M0 y para M2. Con compactación la mayoría de los forwards tienen pocas filas, donde pesa el costo fijo del adapter. Por eso ahí los pesos fusionados le sacan más ventaja al fusionado en el lugar: 0,84 contra 0,94.
- Para la fase 2 (decide Ciro), una matriz posible:
  - B = 32: M0, M2 hoy y M2 con pesos fusionados, con `keep` y con compactación; más `drop` de M0 y M2 hoy;
  - el fusionado en el lugar, si interesa una variante sin memoria extra (por ejemplo, pensando en el 8B);
  - B = 1: M0, M2 hoy y M2 con pesos fusionados.

## Fase 2: resultados (L4, 2026-12-06)

> **Sin revisión humana.** Lo corrió Claude Code por SSH en `fs-l4` con el OK de Ciro (2026-12-06). Leído con `scripts/speed_report.py`.

**Condiciones** `[medido: runs/speed/ft-es-phase2/*-manifest.json (gitignored) y results/ft-es/speed/phase2-b32/, phase2-b1/]`:
- Máquina: L4, driver 580.178.04, kernel 7.0.0-1017-gcp; código en `cv/perf-ft-es-speed` @ `3c021f7`, sin cambios locales.
- Datos: MGSM-es, PARD τ 0,9, M2 ckpt-p100, bf16.
- B = 32: los 200 ítems en los 7 batches congelados del checkpoint 1, 10 configuraciones, dos pasadas de ida y vuelta.
- B = 1: los primeros 50 ítems, 4 configuraciones, dos pasadas.
- Lo que no mide la fase 2:
  - tokens por forward es la métrica "todos los ítems" del checkpoint 1 (tokens de contenido / NFE total), porque el timing no guarda trazas por paso;
  - los aciertos salen del extractor `final_answer`, no validado.
- VM prendida 16:01-18:56Z (~2,9 h); B = 32 tardó 2 h 17 min y B = 1, 33 min.

**Validación** `[medido]`:
- Cada configuración dio exactamente las mismas salidas en las dos pasadas (200 de 200 a B = 32, 50 de 50 a B = 1), con tiempos dentro de ±1 %.
- M2 de hoy con `keep` a B = 32 reprodujo las 200 salidas guardadas del checkpoint 1.
- M0 con `keep` tardó 448,1 s y M2 de hoy 556,4 s (checkpoint 1: 443,9 y 546,9 s).

### B = 32 (200 ítems)

Segundos por muestra, media de las dos pasadas; entre paréntesis, relación con M0 de la misma política `[medido: phase2-b32/speed.csv]`:

| | `keep` | `drop` | compactación |
|---|---|---|---|
| M0 | 2,240 (1,00) | 1,494 (1,00) | 1,091 (1,00) |
| M2, PEFT fp32 (hoy) | 2,782 (1,24) | 1,933 (1,29) | 1,206 (1,11) |
| M2, pesos fusionados | 1,930 (**0,86**) | — | 0,933 (**0,85**) |
| M2, fusionado en el lugar | 2,151 (0,96) | — | 1,033 (0,95) |

- Contra M0 de hoy (`keep`): M0 con compactación 0,49; M2 con pesos fusionados y compactación **0,42**.
- La proyección de la fase 1 había dado 0,90 para pesos fusionados con `keep`; lo medido es 0,86, y no se explica por el NFE (−0,45 [−2,67, +1,64]) `[hipótesis: menos costo de Python por forward que la proyección no cuenta; sin verificar]`.

Calidad y forwards, pareados contra M2 de hoy con la misma política (o contra `keep` del mismo modelo y variante), n = 200 `[medido: phase2-b32/differences.csv, pairs.csv]`:

| comparación | aciertos a−b | tokens por forward a−b | NFE a−b | salidas idénticas |
|---|---|---|---|---|
| pesos fusionados vs hoy, `keep` | +0,015 [−0,010, +0,040] | −0,005 [−0,039, +0,028] | −0,45 [−2,67, +1,64] | 123/200 |
| pesos fusionados vs hoy, compactación | −0,005 [−0,035, +0,025] | −0,009 [−0,040, +0,021] | +1,60 [−0,47, +3,94] | 123/200 |
| en el lugar vs hoy, `keep` | −0,015 [−0,040, +0,010] | −0,009 [−0,034, +0,014] | +0,80 [−1,41, +3,02] | 125/200 |
| en el lugar vs hoy, compactación | −0,005 [−0,035, +0,025] | −0,005 [−0,032, +0,023] | +1,93 [−0,64, +4,88] | 125/200 |
| M0 compactación vs `keep` | +0,005 [−0,015, +0,025] | +0,009 [−0,004, +0,025] | −0,01 [−1,22, +1,31] | 152/200 |
| M2 hoy, compactación vs `keep` | 0,000 [−0,020, +0,020] | −0,000 [−0,018, +0,019] | −0,54 [−2,05, +0,69] | 146/200 |
| M0 `drop` vs `keep` | 0,000 [−0,020, +0,020] | +0,002 [−0,002, +0,007] | −0,11 [−0,73, +0,48] | 175/200 |
| M2 hoy, `drop` vs `keep` | 0,000 [−0,015, +0,015] | −0,013 [−0,022, −0,004] | +1,35 [+0,19, +2,79] | 167/200 |

- Aciertos: M2 de hoy 0,840; con pesos fusionados 0,855 (`keep`) y 0,835 (compactación); en el lugar 0,825 y 0,835 `[medido]`.
- Tokens por forward: entre 3,058 y 3,071 en todas las configuraciones de M2 `[medido]`.
- Lectura `[hipótesis]`:
  - ningún cambio de velocidad movió aciertos, tokens por forward ni NFE más allá del ruido de n = 200;
  - la única diferencia con IC que excluye el 0 es chica: M2 con `drop` hace +1,35 NFE por respuesta.
  - Las salidas cambian en el ~38 % de los ítems con las variantes del adapter y en el ~25 % con la compactación, porque una decisión distinta temprano arrastra el resto de la respuesta. La mediana del primer token distinto está entre 55 y 66 tokens con las variantes y en ~120 con la compactación.
  - Son "las mismas métricas agregadas", no "las mismas salidas".

### B = 1 (50 ítems, latencia de una pregunta)

`[medido: phase2-b1/speed.csv, differences.csv]`

| | s por muestra | relación con M0 | aciertos | tokens por forward | NFE |
|---|---|---|---|---|---|
| M0 | 4,41 | 1,00 | 0,78 | 2,19 | 110,3 |
| M2, PEFT fp32 (hoy) | 6,52 | 1,48 | 0,84 | 2,96 | 90,6 |
| M2, pesos fusionados | 3,48 | **0,79** | 0,82 | 2,98 | 85,2 |
| M2, fusionado en el lugar | 4,60 | 1,04 | 0,80 | 2,95 | 87,8 |

- A B = 1 el costo fijo del adapter domina. M2 de hoy es 48 % más lento que M0; con pesos fusionados es 21 % más rápido, y en el lugar queda a la par (+4 %).
- Pesos fusionados contra hoy: NFE −5,4 [−11,8, −0,4], aciertos −0,02 [−0,06, 0,00], 25 de 50 salidas idénticas. En el lugar contra hoy: aciertos −0,04 [−0,10, 0,00], 35 de 50 idénticas. Con n = 50 los IC son anchos.
- Deriva por batch: M2 de hoy a B = 1 contra sus salidas a B = 32 del checkpoint 1, 26 de 50 idénticas.

### Qué cambia para el proyecto `[hipótesis; sin revisión humana]`

1. Con pesos fusionados, M2 es más rápido que M0 en todos los regímenes medidos: −14 % a B = 32 con el protocolo de hoy, −15 % con compactación y −21 % a B = 1. Con el adapter de PEFT era +24 %, +11 % y +48 %. El fine-tuning alineado con PARD sí da velocidad en reloj; lo que la tapaba era la implementación.
2. La compactación de filas activas baja el tiempo de M0 a la mitad (0,49) sin cambiar aciertos, tokens por forward ni NFE más allá del ruido. Vale para cualquier corrida de Nemotron en batch.
3. Lo que falta decidir (Ciro):
   - si los tiempos que se reporten del método usan pesos fusionados y compactación, o el protocolo preregistrado;
   - si se adoptan para el checkpoint 3;
   - si el PDF del reporte va ahora.

### Nota de la revisión de Codex del código (2026-12-07)

- **Lo que se midió como `peft-bf16` en la fase 1 no es PEFT con el adapter en bf16.** Es una emulación: nuestro propio forward con el mismo orden de operaciones que PEFT, que además saca el despacho de Python de PEFT. Su costo extra (+20-21 ms a B = 32, +22 ms a B = 1) mezcla las dos cosas `[medido; atribución: hipótesis]`.
- En el código la emulación quedó con el nombre `peft-bf16-emulated`, y `peft-bf16` pasó a ser el forward original de PEFT con el adapter en bf16. Este último no se midió todavía.
- Ninguna otra cifra de la fase 1 ni de la fase 2 cambia: `peft-bf16` solo aparece en la fase 1 y en proyecciones.

## Réplica a B = 1 con M1 (L4 `cv-l4`, 2026-12-12)

Corrida para la demo de la AI Fest, con el mismo protocolo que `phase2-b1`: los mismos 50 ítems de MGSM-es, B = 1, 2 pasadas, código `73dbe2d` `[medido: results/ft-es/speed/demo-b1/summary.md]`. Sin revisión humana.

| config | s/muestra (media de 2 pasadas) | relación con M0 | tokens por forward | NFE por respuesta |
|---|---|---|---|---|
| M0 (base, sin adapter) | 4,414 | 1,000 | 2,191 | 110,3 |
| M1 peft-fp32 | 6,492 | 1,471 | 2,668 | 88,0 |
| M1 merged-bf16 | 3,709 | 0,840 | 2,659 | 89,9 |
| M2 peft-fp32 | 6,669 | 1,511 | 2,955 | 90,6 |
| M2 merged-bf16 | 3,516 | 0,797 | 2,977 | 85,2 |

- M0 en `cv-l4` tarda lo mismo que en `fs-l4` (4,414 contra 4,411 s). Los tokens por forward y el NFE de M0, M2 peft-fp32 y M2 merged-bf16 dan los mismos valores que en `phase2-b1`. Leo eso como réplica entre VMs de la parte no temporal `[hipótesis: no comparé salidas token a token entre las dos corridas]`.
- Primera medición de M1 con pesos mergeados: 0,84 de M0. Sin mergear, M1 queda 1,47.
- Las dos pasadas dan las mismas salidas en las 5 configs (50/50) `[medido: repeatability]`.

## Crítica de Codex y cómo se resolvió

Codex (GPT-6.2-Astra, esfuerzo high, del archivo personal `~/.claude/codex-review.json`) revisó la rama `cv/docs-ft-es-speed-plan` en `e6af4ce`: `VERDICT: needs-attention`, 10 hallazgos. Verifiqué cada uno contra el código y los datos; los 10 eran reales.

| # | Hallazgo de Codex | Cómo se resolvió |
|---|---|---|
| 1 | El piso B = 1 contra B = 32 es demasiado laxo: en el smoke de Nemotron solo 45 de 100 salidas PARD-es coincidían (`results/nemotron/smoke/report.md` §4). | Confirmado en el reporte. La fidelidad se lee a igual batch; la deriva por batch se reporta aparte. Los límites los elige Ciro después de ver los datos (decisión del 2026-12-05). |
| 2 | `drop` con el adapter de hoy (~361 s proyectados) le gana a pesos fusionados con `keep` (~401 s) y el plan no lo medía. | Agregado a la fase 2. Las opciones se ordenan por segundos absolutos y por la relación M2/M0 por separado. |
| 3 | El acuerdo del argmax no ve la decisión de PARD: una confianza que baja de 0,91 a 0,89 cambia el prefijo aceptado con el mismo argmax. | La fidelidad de la fase 1 corre el planner de producción y compara posiciones y tokens, con estados cerca de τ y una variante de reserva. |
| 4 | Dos errores de aritmética: d_in suma 28.672 (`o_proj` entra con 4.096) y el camino fp32 suma 28·d_out, no 24. | Corregidos (el segundo también lo había visto yo). bf16 pasa de ~36 a ~32 ms y el fusionado de ~15 a ~14 ms; el orden no cambia. |
| 5 | La proyección de `drop` confunde tamaño de batch con largo de caché (el batch de 8 tiene prompts más cortos). | Ajuste nuevo con filas y filas × caché física; la confusión sigue en parte y está escrita en §3. Decide la medición de punta a punta. |
| 6 | El cálculo en CPU no medía la distancia a la salida actual ni el camino `addmm_` propuesto. | Agregados los dos. Cambió el orden: los pesos fusionados quedan lejos de la salida actual (49 % de elementos), el fusionado en el lugar cerca (2,7 %). La 2 pasa delante de la 3. |
| 7 | El forward de decode usa `use_cache=False`: se pueden correr solo las filas activas sin bloques asíncronos. | Confirmado en `nemotron_batch.py`. Es la nueva opción 1. |
| 8 | Los bins de caché usaban el `n_ctx` local de la fila (sin padding, con las 32 posiciones), no la caché física. | Corregido: caché física = `n_ctx` − 32 + padding de la fila. El costo extra sigue sin depender de la caché (+88,7 a +85,5 ms). |
| 9 | B = 1 tenía una sola pasada y B = 8 solo estados fijos, así que no podían cumplir el criterio de velocidad. | B = 1 con dos pasadas sobre 100 ítems; B = 8 queda exploratorio. |
| 10 | La "mediana de \|ΔW\|/\|W\|" era una razón de medianas. | Ahora se mide elemento por elemento, en unidades de la grilla de bf16 de cada peso (mediana 2,5). |

Segunda ronda (la única recheck que permite la skill), sobre `c3bdf21`: Codex reprodujo las seis tablas de `analyze_traces.py` desde las trazas y dio por resueltos los 10 hallazgos; `VERDICT: needs-attention` por 7 nuevos. Los confirmé y los resolví sin otra vuelta de Codex: estos cambios no los revisó.

| # | Hallazgo de Codex | Cómo se resolvió |
|---|---|---|
| 1 | Los límites de punta a punta dejan pasar una variante que cambie el texto de los 200 ítems con las mismas métricas. | Se reporta la divergencia de las salidas a igual batch, para distinguir un reemplazo directo de algo que solo conserva las métricas. Sin umbral: Ciro elige después de ver los datos. |
| 2 | Si ninguna variante del adapter pasa la fase 1, el plan se paraba antes de medir la compactación y `drop`, que usan el adapter de hoy. | Solo se cancelan las corridas de la variante; `keep`, `drop` y compactación con el adapter de hoy se hacen siempre. |
| 3 | Con compactación, 1.119 de 1.762 forwards de decode de M2 tienen menos de 8 filas activas (460 con una); faltaba una prueba pareada de la compactación y la variante elegida a B = 32 puede perder ahí. | Confirmado (M0: 57 % con menos de 8, 21 % con una). Prueba pareada `all` contra `active` por id de fila original; B ∈ {1, 2, 4, 8, 16, 32} en la fase 1 y un segundo ranking pesado por las filas activas. |
| 4 | Faltaba M0 con `drop`, así que la relación M2/M0 con `drop` no se podía medir. | Agregado a la fase 2 (~4,9 min por pasada). |
| 5 | Con dos pasadas no había regla de velocidad: un resultado partido no tenía salida. | Comparador fijo por comparación y las dos pasadas reportadas por separado; qué cuenta como ganancia se decide después. |
| 6 | El `addmm_` propuesto falla con `x` de 3 dimensiones. | Fórmula corregida (`x.reshape(-1, d_in)`) y test en CPU con entradas [B, 32, d]. |
| 7 | Redondeo: la misma relación salía 0,904 y 0,903. | Las relaciones salen de los totales sin redondear. |

## Preguntas abiertas

- ¿El error de §4 se mantiene con activaciones reales (outliers) y de punta a punta? Lo responde la fase 1.
- ¿Cuánto cuesta en la L4 copiar las filas activas de la caché por forward? La proyección de la compactación lo estima a ~300 GB/s; lo mide la fase 1.
- ¿A B = 1 qué pesa más: leer los pesos, los lanzamientos de kernels de LoRA o el arnés? Lo diría el profiler a B = 1, si se agrega.
- ¿Por qué el decode de M0 crece de 173 a 273 ms con la caché? `[hipótesis: SDPA con máscara explícita]`. No es del adapter; afecta todas las mediciones de velocidad del proyecto.
- ¿Conviene, para el paper, reportar la velocidad con compactación o a B = 1 además de la del protocolo? Decide Ciro después de la fase 2.
- Límites de aceptación de fidelidad y de velocidad: los elige Ciro después de la fase 1 y la fase 2.
