---
type: concept
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [planner, count-rule]
stage: both
related: ["[[planner]]", "[[grouping-rule]]", "[[nfe]]", "[[ADR-0001-planner-naming]]"]
---

# Count rule

## Definición

Parte del [[planner]] que decide cuántas posiciones se revelan en un paso. Es independiente de la [[grouping-rule]], que decide cómo se tratan las piezas de una misma palabra. Nombres según [[ADR-0001-planner-naming]]: `top-k`, `threshold`, `factor`.

## Detalle

**`top-k` (LLaDA).** El número por paso es fijo: k = L/N, con L el largo de la respuesta y N la cantidad de pasos; el resto se reparte entre los primeros pasos. El planner decide cuáles, nunca cuántas. Con L = 256: N = 256, 128, 64, 32 revelan 1, 2, 4, 8 tokens por forward pass. Los pasos se agotan exactamente en el paso N. `[fuente]` ([[ref-dllm-resumen]], §2.4, p. 5-6)

**`threshold` (Fast-dLLM).** Se revelan todas las posiciones del bloque cuya confianza supera τ (0,9 por defecto); si ninguna lo supera, se revela solo la más confiable, para garantizar que el proceso avance. La cantidad de pasos pasa a depender del texto: un bloque de 32 puede resolverse en 1 paso o en 32. `[fuente]` ([[ref-dllm-resumen]], §3.4, p. 8)

- Garantía: si en un paso hay n posiciones cuyo token más probable tiene probabilidad marginal mayor que 1 - ε (ε = 1 - τ), y (n + 1) ε <= 1, entonces la combinación de argmax es también el argmax de la conjunta: revelar en paralelo da lo mismo que revelar en secuencia con argmax. Con τ = 0,9 cubre hasta 9 posiciones; con τ = 0,7, solo 2. `[fuente]` ([[ref-dllm-resumen]], §3.4, p. 8; [[ref-extension-fastdllm]], §2, p. 1-2). No se cotejó contra el teorema del paper original (Wu et al., 2025a).
- Según la lectura del grupo ([[ref-dllm-resumen]], §3.4, p. 8: "la lectura para nosotros"), el umbral no eliminaría el costo de la correlación sino que lo trasladaría: las piezas de una palabra ambigua no superarían τ y se revelarían de a una en pasos de fallback, y el costo aparecería como forward passes y no como errores. `[hipótesis]` No medido; [[ref-extension-fastdllm]] (§4, p. 3) deja abiertas dos posibilidades, que las piezas extra salgan casi gratis o que sean un cuello de botella.

**`factor`.** Variante de Fast-dLLM que elige cuántas posiciones revelar a partir de la condición del teorema, en lugar de un τ fijo. `[fuente]` ([[ref-dllm-resumen]], §3.4, p. 8). Detalles no incluidos en nuestros documentos: `[hipótesis]` hasta leer Wu et al. (2025a), arXiv:2505.22618.

## Consecuencia para la comparación

Con `top-k` el planner revela k posiciones aunque ninguna sea confiable; con `threshold` solo las que superan τ. Por eso la comparación se hace barriendo k o τ y midiendo calidad contra forward passes reales ([[nfe]]). `[hipótesis]` [[ref-extension-fastdllm]] (§2, p. 1-2) conjetura que el ranking de grouping rules podría cambiar de un régimen al otro; es una conjetura del borrador, no medida.
