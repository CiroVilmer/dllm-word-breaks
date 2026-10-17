---
type: concept
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [planner, core]
stage: both
related: ["[[count-rule]]", "[[grouping-rule]]", "[[nfe]]", "[[ADR-0001-planner-naming]]"]
---

# Planner

## Definición

El planner es la regla que, en cada paso de denoising, decide qué posiciones enmascaradas se fijan (commit) con su predicción. No tiene parámetros, no se entrena y se puede cambiar sin reentrenar el modelo. `[fuente]` ([[ref-dllm-resumen]], §1.2, p. 2; Glosario, p. 13)

## Detalle

- **Lugar en el ciclo.** Un paso de denoising es: forward pass sobre `[prompt ; respuesta parcial]`, una predicción por posición enmascarada (el token más probable, con ruido de Gumbel opcional), selección por el planner, commit. Las posiciones no elegidas vuelven a `[MASK]`. `[fuente]` ([[ref-dllm-resumen]], §2.4, p. 5)
- **Modelo vs planner.** El modelo produce distribuciones y es lo único que se entrena. Según las notas, casi todo lo que distingue a LLaDA de Fast-dLLM vive en el planner. `[fuente]` ([[ref-dllm-resumen]], §1.2, p. 2; sin cotejar con los papers). Ojo: las mismas notas (§3.3, p. 7) describen además un KV cache aproximado en Fast-dLLM, que no es parte del planner.
- **Cualquier política es otra forma de calcular qué revelar.** En el pseudocódigo de las notas, el planner es la línea que calcula la máscara `revelar` a partir de las confianzas. `[fuente]` ([[ref-dllm-resumen]], §4.1, p. 10)
- **Por qué importa.** Según [[ref-dllm-resumen]] (§1.3, p. 3), todo planner administra el error de paralelismo: revelar mucho por paso sería rápido y arriesgaría incoherencias; revelar poco, seguro y lento. `[fuente]` Compromiso planteado por las notas de lectura; no lo medimos.
- **Descomposición en este proyecto.** Un planner se describe como un par: [[count-rule]] (cuántas posiciones por paso) x [[grouping-rule]] (cómo se tratan las piezas de una palabra). `[fuente]` [[ADR-0001-planner-naming]] (provisional).
- **Diseño previsto del código.** El planner será una política pura `select(state) -> positions` que nunca llama al modelo; el loop de generación es dueño del forward pass, del cache y del contador de NFE. `[hipótesis]` Es intención de diseño, no está implementado (ver ARCHITECTURE.md en la raíz del repo).

## Ver también

- [[nfe]]
- [[glossary]]
