---
type: research
status: draft
created: 2026-12-05
updated: 2026-12-05
author: ciro
written_by: claude-code
tags: [research, ft-es, lora, peft, speed, timing, nemotron, stage-2]
stage: 2
related: ["[[2026-12-04-ft-es-training]]", "[[2026-12-01-nemotron-spanish-finetune-design]]", "[[open-questions]]"]
---

# Por qué cada forward cuesta más con el adapter LoRA (ft-es, checkpoint 1)

> **Sin revisión humana.** Análisis de Claude Code del 2026-12-05, a partir del código de PEFT, del archivo del adapter y de las tablas del checkpoint 1 del worker (`results/ft-es/checkpoint-1/`). Nada de esto se perfiló todavía: la explicación es una hipótesis apoyada en aritmética.

## Qué se midió

Timing del checkpoint 1, MGSM-es, PARD τ 0,9, B = 32, los mismos 7 batches por modelo, una medición por batch, sin repeticiones `[medido: results/ft-es/checkpoint-1/tables/timing/timing.csv]`:

| | M0 | M1 | M2 |
|---|---|---|---|
| segundos por muestra | 2,22 | 2,67 | 2,73 |
| relación con M0 | 1,00 | 1,20 | 1,23 |
| NFE por respuesta (por fila) | 109,3 | 90,8 | 84,9 |
| forwards del batch (por fila, con padding) | 307,6 | 273,8 | 280,8 |
| segundos por forward del batch | ~0,214 | ~0,289 | ~0,293 |

Los segundos por forward combinan el tiempo del job de timing con los forwards de la corrida del bench (reporte del checkpoint 1, figura de tiempo); suponen que el timing repitió esos forwards.

## Dos efectos

### 1. Cada forward bidireccional con el adapter cuesta ~35 % más

- **El adapter está en fp32** `[medido: encabezado de artifacts/ft-es/m2/ckpt-p100/adapter_model.safetensors]`: 364 tensores F32, 49,4 M de parámetros, LoRA r = 32 (alpha 64, dropout 0) en `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` y `down_proj` de las 26 capas (182 capas LoRA).
- **PEFT lo deja en fp32 al cargarlo:** `PeftModel.from_pretrained(..., autocast_adapter_dtype=True)` por defecto `[fuente: peft 0.22.0, peft_model.py L489 (valor por defecto) y L520-524 (documentación); corregido por el subagente del reporte]`. `attach_adapter` (`src/dllm_planners/models/nemotron_lora.py`) usa ese valor por defecto.
- **El `forward` de una capa LoRA sin fusionar** `[fuente: peft 0.22.0, tuners/lora/layer.py L1177-1218]`: `result = base_layer(x)` en bf16; `x` se castea al dtype del adapter (fp32); `result = result + lora_B(lora_A(x)) * scaling`; `result` vuelve a bf16. Cada paso lee y escribe un tensor de tamaño completo (tokens × ancho de salida), varios en fp32.
- **Lo que cuesta es mover memoria, no las multiplicaciones** `[hipótesis: aritmética]`:
  - Los productos de LoRA son ~1,6 % de las FLOPs de las 7 proyecciones con r = 32 (menos aún del forward entero, que también tiene atención y la capa de salida).
  - Con B = 32 filas × 32 posiciones del bloque = 1.024 tokens por forward bidireccional, los tensores intermedios suman ~1,2 GB de tráfico extra por capa. `gate` y `up` (9.216 de ancho) son los más grandes; las tres proyecciones del MLP se llevan ~2/3.
  - Son ~31 GB por forward; a los ~300 GB/s de la L4, ~103 ms (cuenta del reporte del checkpoint 1, `reports/experiment_3_ft_es/checkpoint_1/data/lora_cost_summary.csv`). Es del mismo orden que los +75 ms medidos por forward del batch (0,214 → 0,289 s), que además mezcla pasadas causales (sin adapter) y bidireccionales.
- **No es el encendido del adapter por forward:** `apply_adapter_mode` cambia un atributo en 182 capas antes y después de cada forward, microsegundos contra ~0,2 s `[hipótesis: orden de magnitud]`.

### 2. El padding del batch diluye el ahorro de forwards

- Por fila, M2 hace 22 % menos forwards que M0 (109,3 → 84,9), pero un batch de 32 termina cuando termina su fila más larga: los forwards del batch bajan solo ~9 % (307,6 → 280,8) `[medido]`.
- Juntos: con las sumas de los 7 batches del timing, 1,366 × 0,902 = 1,232 da el tiempo medido **por construcción** (los segundos por forward salen de dividir por esos mismos forwards), así que no es una verificación independiente. Con la media por fila de los forwards del batch da 1,366 × 0,913 ≈ 1,247, contra 1,232 medido `[hipótesis: descomposición aproximada; corregida por el subagente del reporte]`.
- Si los forwards del batch bajaran como el NFE por fila (sin el efecto del padding), M2 quedaría igual ~6 % más lento que M0 (1,061) y M1 ~12 % (1,120) `[hipótesis: cuenta, reporte del checkpoint 1, figura de costo por forward]`: hay que atacar los dos efectos.

## A batch 1

No se midió: el timing corrió solo a B = 32. Lo esperable `[hipótesis]`:
- el tráfico extra escala con los tokens por forward (32 en vez de 1.024), así que en ms por forward es mucho menor;
- pesan relativamente más los costos fijos por capa (lanzamientos de kernels extra y el Python de PEFT en 182 capas);
- sin padding, la reducción de forwards por fila (−22 %) llegaría entera al reloj.

M2 podría ser más rápido que M0 a B = 1 o B chico. Medirlo es barato con el mismo job de timing a otro batch.

## Opciones para bajar el costo (ninguna medida)

| # | Opción | Reentrenar | Esperable `[hipótesis]` | Riesgo |
|---|---|---|---|---|
| 1 | Adapter en bf16 (`autocast_adapter_dtype=False` o castear después de cargar) y sin cast de la entrada | no | ~mitad del costo extra | cambia un poco los números: verificar calidad y X-tests |
| 2 | LoRA fusionado propio: `scaling` dentro de B, suma en el lugar (`addmm_`) | no | se van la mayoría de los tensores intermedios | código propio en lugar del `forward` de PEFT |
| 3 | Pesos fusionados (W + s·BA) solo para las pasadas bidireccionales: segunda copia en bf16 (~+6 GB, entra en 24 GB), cambiando punteros por forward | no | costo extra ≈ 0 | el redondeo a bf16 de W + ΔW puede perder parte del delta |
| 4 | `torch.compile` o CUDA graphs del forward bidireccional | no | fusiona las operaciones elemento a elemento; acelera también a M0 | ingeniería: la caché cambia de largo en cada bloque |
| 5 | LoRA solo en atención (NVIDIA publicó uno r 128 solo en `o_proj`, según [[2026-12-01-nemotron-spanish-finetune-design]]) | sí | ~−2/3 del costo aun sin fusionar | puede bajar la ganancia en tokens por forward |
| 6 | Batches agrupados por largo o sacar las filas terminadas | no | más del −22 % de forwards llega al reloj, para todos los modelos | cambia el protocolo de la comparación |

Techo: aunque el costo extra baje a cero, con el batching actual M2 quedaría ~9 % más rápido que M0 `[hipótesis]`; para más hay que combinar con la 6 o medir a B chico.

## Cómo confirmarlo

Un microbenchmark en la L4 (~30 min, ~0,4 USD), sin reentrenar: un batch fijo de MGSM-es, tiempo por forward bidireccional (eventos CUDA y `torch.profiler`) y acuerdo token a token con la versión actual, para M0, M2 actual, M2 en bf16, M2 fusionado y M2 con pesos fusionados; y la misma medición a B = 1. Sigue en el prompt [[2026-12-05-ciro-ft-es-speed-options]].

## Preguntas abiertas

- ¿Cuánto del delta de LoRA se pierde al fusionar en bf16, y cambia eso la aceptación de PARD?
- ¿El adapter en bf16 da las mismas salidas que en fp32, o cambia tokens por forward y aciertos?
- ¿Qué parte del +35 % es tráfico de memoria y qué parte es costo fijo por capa? Lo dice el profiler.
