---
type: research
status: draft
created: 2026-10-31
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [research, harness, wall-clock, flops, arithmetic-intensity, batching, issue-12]
stage: 2
related: ["[[2026-10-27-ar-baselines-harness]]", "[[2026-10-17-compute-accounting]]", "[[runbook-ar-baselines]]", "[[open-questions]]", "[[2026-10-31-dllm-candidates-for-harness]]", "[[2026-10-31-bilingual-benchmarks]]"]
---

# Auditoría: ¿el harness mide el costo como piden los papers y el issue #12?

> La hizo un subagente de solo lectura el 2026-10-31 (no se tocó código, no se cargaron pesos ni se usó GPU). **Sin revisión humana** ([[ADR-0007-claims-and-evidence]]). Es un punto de partida para la próxima sesión: antes de implementar, re-verificar contra los papers (ver el prompt de relevo) y escribir la nota de research del cambio.

## Fuentes leídas

- Resúmenes en `literature/paper-summaries/`: Kim et al. 2510.04146 (roofline, intensidad aritmética, batch, prefill vs decode), Peng et al. 2510.18480 (cómo reportar eficiencia de dLLMs), Fayyaz et al. 2610.25835, Fast-dLLM 2505.22618, DUS 2506.19037, Sakurai et al. 2610.31576 (overhead del planner, break-even).
- Issue #12 (`gh issue view 12 --comments`).
- Código: `src/dllm_planners/` (loop, records, trace, manifest, speed), `scripts/run.py`, `scripts/bench.py`, `scripts/speed_ar.py`, tests.

## Resultado en una línea

El NFE se cuenta bien dentro del loop, pero **no hay ninguna medición válida de tiempo real para los dLLMs**, no hay decodificado por batch para dLLMs, y no hay FLOPs ni intensidad aritmética. El AR sí tiene protocolo de velocidad completo (`speed/ar.py`, `scripts/speed_ar.py`). `[fuente: lectura del código por el subagente; sin verificar por una persona]`

## Qué ya está

- NFE por muestra y por rol, contado en el loop: `src/dllm_planners/decoding/loop.py:125,145,216`; `decoding/types.py:60-77`; `trace/sample.py:113-116`.
- Por forward se guardan `q_tokens`, `n_ctx`, `n_logit_pos`, `t_forward_ms`, `t_select_ms` en `steps.jsonl`: alcanza para calcular FLOPs y overhead del planner a posteriori.
- Tokens por forward (derivado): `trace/sample.py:116-117`; `analysis/aggregate.py:125`.
- AR: warmup, repeticiones, sync en los bordes, escalera de batch hasta OOM, p50/p90, VRAM pico (`speed/ar.py:314-359`; `scripts/speed_ar.py:138-167`).
- dtype, implementación de atención, hardware, versiones, seed en el manifest (`trace/schema.py:55-60`; `trace/manifest.py:70-88`). `gpu_exclusive` queda siempre en `None`.

## Qué falta, por importancia para el issue #12

1. **Modo de medición de tiempo para dLLMs.** El único tiempo (`wall_s`) sale del loop con trace, que sincroniza la GPU en cada forward (`loop.py:34-47`) y arma los registros dentro del tiempo medido (`loop.py:159-198`). Ya figuraba en [[open-questions]] (línea ~111) y en `ARCHITECTURE.md:49`. Bloqueante.
2. **Decodificado por batch para dLLMs.** El loop es batch 1 por construcción (`types.py:3`; `loop.py:259-260`). Sin esto no se mide la mitad "max batch" del #12. Bloqueante y lo más grande.
3. **Un único protocolo para los dos paradigmas.** AR pasa por HF `generate`; dLLM por nuestro loop. Si no se comparan con el mismo código, la diferencia mezcla paradigma con overhead del loop. Bloqueante.
4. **Regla de conteo de tokens para modelos de canvas completo** (LLaDA, Dream llenan las L posiciones aunque la respuesta sea corta; `loop.py:274-276` usa `early_exit=False`). Decisión pendiente; ver "Decisiones abiertas".
5. Memoria pico y punto de OOM para dLLMs.
6. El tiempo real no se cruza con la calidad en `results/`; el reporte grafica contra NFE (`analysis/report.py:127`).
7. FLOPs analíticos y constantes de arquitectura en el manifest (`trace/manifest.py:132-141` no las guarda).
8. Overhead sin descomponer: prefill, TTFT, tiempo total − forwards − selección.
9. Uso compartido de la GPU no registrado (sin snapshot de `nvidia-smi`).
10. Fuerza del baseline AR: HF `generate` con DynamicCache, sin motor ni decodificado especulativo. Es una decisión, no código.
11. Intensidad aritmética, roofline y tiempo de GPU ocupada: análisis, después de 1-7.

## Chequeo de FLOPs `[medido, por el subagente, en CPU con un Llama chico de pesos aleatorios; sin revisión humana]`

Fórmula analítica: `L·[2q(2d² + 2·d·d_kv) + g·2q·d·d_ff + 4q·n·d] + 2·n_logit·d·V + 2·(hd/2)·n` (g = 3 con MLP gated). Contra `torch.utils.flop_counter.FlopCounterMode`:

| Caso | Medido / analítico |
|---|---|
| eager, 16 y 512 tokens, con y sin GQA | 1.0000 (coincide exacto) |
| SDPA, 16 tokens | 0.990 |
| SDPA, 512 tokens | 0.749 (FlopCounterMode no cuenta la atención con SDPA en este camino de CPU) |

Conclusión: el conteo analítico tiene que ser el principal y `FlopCounterMode` un control cruzado por modelo y por kernel, en GPU. El comportamiento en GPU con flash / mem-efficient SDPA no se verificó. Script: `scratchpad/flop_check2.py` de la sesión (no está en el repo).

## Propuesta de implementación (del subagente; a re-validar)

- **Etapa A, costo analítico (solo CPU):** `speed/cost.py` (funciones puras: `forward_cost(dims, q, n_ctx, n_logit_pos, batch) -> flops, bytes, ai`) y `speed/arch.py` (lee dimensiones del `config.json` en la revisión fijada; sin pesos). Bytes `[hipótesis]`: pesos una vez por forward + KV leído `L·2·n_ctx·d_kv·bytes·B` + KV escrito. Campos aditivos opcionales en `totals` del trace (`flops_est`, `bytes_est`, `ai_est`, `t_prefill_s`, `ttft_s`, `t_select_s`, `t_overhead_s`). Cambiar el trace es contrato compartido: va por PR; regenerar OpenAPI.
- **Etapa B, modo timing en el loop:** `decode(..., timing=True)` sin armar registros y sin los syncs extra; mismos tokens y mismo NFE que el modo trace (test de invariante). La lectura de host por paso es intrínseca a los planners adaptativos y se queda.
- **Etapa C, protocolo común:** generalizar `speed/ar.py::run_speed` a `speed/protocol.py` con un `run_one` inyectable; nuevo `scripts/speed_dllm.py`; el CLI de `speed_ar.py` no cambia. AR medido dos veces (HF `generate` y loop en modo timing).
- **Etapa D, batch:** D1 loop por batch real (`decoding/batch.py`, estado por fila, canvas con padding, paridad con el sampler oficial; tests de GPU los corre un humano). D2, atajo `[hipótesis]`: medir latencia por forward en función de `(q, n_ctx, B)` y combinarla con distribuciones de NFE de batch 1.
- **Etapa E, controles en GPU (los corre un humano, preguntar antes):** `torch.profiler` con `with_flops`, cruce analítico vs `FlopCounterMode`, microbenchmark de GEMM y ancho de banda, snapshots de `nvidia-smi`, corrida final en la L4.
- Sin dependencias nuevas.

## Hipótesis (no medidas)

- El overhead de selección del planner es chico frente al forward (DUS, Table 10, según su resumen: ~0.1-1.5 ms contra ~247 ms). `[hipótesis]`
- A batch 1, el decode AR tiene intensidad aritmética de ~1 FLOP/byte (memory-bound), según la aritmética de Kim §3.2. `[hipótesis]`
- El throughput de los dLLMs se aplana antes que el AR al crecer el batch (patrón de Kim §3.5). `[hipótesis]`

## Correcciones que salieron de la auditoría

- El punto 5 del issue #12 exagera a Peng et al.: en la página 4 los "FLOPs per token" aparecen como ejemplo de métrica que "would be helpful", no como recomendación. `[fuente: Peng et al. 2510.18480, p. 4, leído por el subagente]`
- `ARCHITECTURE.md:3` dice que Fast-dLLM v2 va "sin block cache", pero `models/fast_dllm_v2.py:143-193` usa caché de prefijo con forwards por bloque. Redacción ambigua: corregir.

## Decisiones abiertas (las toma el equipo)

- **Regla de conteo de tokens.** (a) Largo fijo para los dos, como Peng; o (b) hasta el primer stop. Propuesta de esta sesión: eje principal **segundos por respuesta** (no depende de la regla), y tokens/s con (a) como diagnóstico secundario. `[hipótesis: propuesta, no decidida]`
- **Referencia AR.** Propuesta: principal = AR por nuestro loop en modo timing (aísla el paradigma); referencia = HF `generate`; vLLM fuera de alcance con justificación. El modo de auto-especulación de Nemotron sería un baseline AR fuerte con los mismos pesos (ver [[2026-10-31-dllm-candidates-for-harness]]). No decidido.
- ¿ADR para el protocolo de velocidad? El humano dijo "no aún" (2026-10-31).
