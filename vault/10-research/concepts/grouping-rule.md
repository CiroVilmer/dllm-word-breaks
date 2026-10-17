---
type: concept
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [planner, grouping-rule]
stage: both
related: ["[[planner]]", "[[count-rule]]", "[[fertility]]", "[[ADR-0001-planner-naming]]"]
---

# Grouping rule

## Definición

Parte del [[planner]] que decide cómo se tratan las piezas (tokens) de una misma palabra al revelar. Es independiente de la [[count-rule]]. Es el eje donde este proyecto compara y propone. Nombres según [[ADR-0001-planner-naming]] (provisional).

## Por qué importa

Las posiciones reveladas en un mismo paso salen de marginales independientes, no de la conjunta. `[fuente]` ([[ref-dllm-resumen]], §1.3, p. 3; nota de lectura sin cotejar con el paper). Según [[ref-main-idea]] (Resumen e Introducción, p. 1), que cita a Wen et al. (2026) sin que lo hayamos cotejado, el error es exactamente la correlación de lo que se agrupa, y las piezas de una misma palabra son el caso extremo (in|creí|blemente vs in|medi|atamente). `[hipótesis]` Con qué frecuencia ocurre y cuánto cuesta en la práctica no está medido: [[ref-extension-fastdllm]] (§1, p. 1) lo trata como un supuesto a medir como diagnóstico, y la magnitud real es desconocida. `[fuente]` ([[ref-extension-fastdllm]], §1, p. 1)

## Las cinco reglas

Descripción por régimen tomada de [[ref-extension-fastdllm]], §3, p. 2.

| Regla | Top-k (régimen LLaDA) | Threshold (régimen Fast-dLLM) |
|-------|-----------------------|-------------------------------|
| `co-reveal` | las k de mayor confianza, agrupando piezas contiguas | umbral por posición como lo define Fast-dLLM; es el baseline |
| `one-per-word` | a lo sumo una pieza por palabra y por paso, en cualquier orden | de las piezas de una palabra que superan τ, solo la más confiable |
| `word-serial` | piezas de una palabra de a una, de izquierda a derecha | una pieza es elegible solo si la anterior de su palabra ya está revelada |
| `word-gated` (propia) | decide por grupo entre `co-reveal` y serializar | umbral por grupo τ_g: si todas las piezas lo superan, se revelan juntas; si no, se serializan |
| `random-paced` (placebo) | mismo ritmo de tokens por paso que `word-serial`, agrupamiento aleatorio | sin definición cerrada bajo threshold (ver [[open-questions]]) |

`random-paced` está pensado para separar el efecto de "respetar las palabras" del de "ir más despacio" (intención de diseño; `[hipótesis]` hasta correrlo). En los documentos viejos ese rol lo cumplía una política de control rotulada con letra (ver la tabla de traducción en [[ADR-0001-planner-naming]]). `[fuente]` ([[ref-extension-fastdllm]], §3, p. 2; [[ref-main-idea]], §2.3, p. 2) La separación entre `one-per-word` y `random-paced` es decisión de [[ADR-0001-planner-naming]].

## Cómo sabe el planner qué piezas forman un grupo

Propuesta de [[ref-main-idea]] (§2.3, p. 2-3) y [[ref-extension-fastdllm]] (§3, p. 2): los tokenizadores BPE codificarían la frontera en la identidad del token (una pieza que continúa una palabra no lleva el marcador de espacio inicial); se leería el token más probable de cada posición (que ya salió del mismo forward pass) y se agruparían las predicciones que son continuación. Según esos documentos no cuesta cómputo adicional, pero es una predicción: si el token que termina revelándose difiere del más probable, el agrupamiento era incorrecto. `[fuente]` (propuesta de los documentos citados). `[hipótesis]` No verificamos que los tokenizadores de LLaDA y Dream marquen la frontera así, ni el costo nulo, ni la tasa de acierto; a verificar en `tokenization/` y medir (ver [[open-questions]]). Para pares de palabras contiguas, el criterio propuesto es la información mutua precomputada. `[fuente]` mismo documento.

## Planners publicados

El mapeo de PARD, LSP, CLAD, DC-Leap, CoDiLA, DUS, DAWN, DAPD a estas familias es **NO VERIFICADO**: no se afirma ninguno hasta cotejar contra los papers originales (ver [[open-questions]]). `[hipótesis]`
