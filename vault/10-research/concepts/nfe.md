---
type: concept
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [compute, nfe]
stage: both
related: ["[[planner]]", "[[count-rule]]", "[[open-questions]]", "[[2026-10-17-compute-accounting]]"]
---

# NFE (number of function evaluations)

## Definición

Cantidad de forward passes del modelo necesarios para generar una respuesta. Es la unidad de cómputo que usamos para comparar planners. Un "paso" de denoising puede costar uno o varios forward passes, así que los pasos nominales no sirven como medida de cómputo. `[fuente]` ([[ref-dllm-resumen]], Glosario, p. 12)

## Nominal vs real

- **Nominal:** los pasos configurados (por ejemplo N = 256 en LLaDA). Con `top-k` el número de pasos es fijo y las máscaras se agotan exactamente en el paso N. `[fuente]` ([[ref-dllm-resumen]], §2.4, p. 5-6)
- **Real:** los forward passes efectivamente ejecutados. Shah et al. (2026, CaRE, arXiv:2607.24763 v1) reportan que "256 pasos" nominales dan entre 128 y 513 forward passes reales `[fuente: CaRE, Tabla 3 y §4.1, p.4 (índice de página del PDF); leído en el paper por quien escribió [[2026-10-17-compute-accounting]], sin revisión humana]`. Ese rango sale de estrategias de remask, no de planners que solo hacen commit como los nuestros. Que los rankings se invierten al igualar cómputo sigue siendo de segunda mano (según [[ref-main-idea]], Trabajo relacionado, p. 3) y no lo reprodujimos.
- **Con `top-k`:** el NFE queda fijo por `steps` y largo solo si el planner completa siempre k posiciones por paso; con un grouping que restringe elegibilidad, puede revelar menos de k y el NFE pasaría a depender del planner. `[hipótesis]` (ver [[2026-10-17-compute-accounting]], fila 2, y [[open-questions]]).
- **Con `threshold`:** la cantidad de pasos depende del texto y no se conoce de antemano. Comparar políticas a igual número de pasos no tiene sentido; hay que barrer τ (o k) y comparar calidad contra forward passes reales. `[fuente]` ([[ref-dllm-resumen]], §3.4, p. 9)

## Con KV cache

Con PrefixCache o DualCache, no todos los forward passes cuestan lo mismo: el primer paso de cada bloque es un forward completo sobre toda la secuencia (renovación del cache), y el resto se calcula solo sobre el bloque actual (DualCache) o sobre el bloque y lo que sigue (PrefixCache). `[fuente]` ([[ref-dllm-resumen]], §3.3, p. 7). Por eso un NFE entero deja de ser equivalente entre modos de cache.

Cómo contar el cómputo de forma justa con cache (forwards completos vs parciales; NFE vs FLOPs vs reloj) es una pregunta abierta: ver [[open-questions]]. Intención de diseño: contar NFE real y además un costo ponderado (FLOPs o reloj) cuando hay cache. `[hipótesis]` Opciones comparadas (NFE ponderado por tokens procesados, FLOPs estimados, reloj, tokens por forward) en [[2026-10-17-compute-accounting]].

## Qué no es

NFE no es tiempo de reloj. [[ref-factibilidad]] (superado en marco, no en este punto) señala que varios papers reportan solo tokens/s de reloj en GPUs distintas, y que algunos no reportan NFE. `[fuente]` ([[ref-factibilidad]], §2, p. 2), sin cotejar contra cada paper.
