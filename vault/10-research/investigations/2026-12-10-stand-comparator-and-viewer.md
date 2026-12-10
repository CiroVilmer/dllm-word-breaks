---
type: research
status: draft
created: 2026-12-10
updated: 2026-12-10
author: lorenzo
written_by: claude-code
tags: [research, engineering, web, demo]
stage: engineering
related: ["[[engineering-project]]", "[[2026-10-20-trace-viewer-design]]", "[[2026-12-09-how-it-works-page]]", "[[2026-12-09-benchmarks-overview]]", "[[ADR-0014-e3b-arms-and-pard]]"]
---

# Comparador y visor más claros para el stand

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]). Lorenzo pidió mejorar lo que ya existe, sin pantallas nuevas y con las palabras y el estilo que ya usa la web. **Nada de esta nota tiene revisión humana.**

## Pregunta

Qué cambios chicos hacen que un visitante del AI Fest elija una pregunta, vea a dos planners generarla y entienda por qué se fijó cada token. La teoría y los números están en el póster; la web muestra la generación.

## Notas del vault y código existente consultados

- [[2026-10-20-trace-viewer-design]] ("Dirección visual"), `web/DESIGN.md`, [[ADR-0014-e3b-arms-and-pard]].
- `threshold-prefix` es PARD: `ThresholdPrefix.published_name = "PARD"` (`decoding/planners/count.py`), escrita a partir del texto de arXiv 2607.24306 porque no hay código oficial. Con τ = 1 nunca hay confianza mayor que τ, y el repo la llama L2R (`analysis/nemotron.py`).
- Benchmarks ya escribe "PARD τ = 0,9" y "L2R (PARD τ = 1,0)" (`settingLabel`, `web/src/lib/bench/studies.ts`); el visor, el comparador y Corridas escribían "threshold-prefix τ 0,9".
- Las 304 corridas de s004 usan `threshold-prefix` con `co-reveal`: 213 con τ = 0,9, 90 con τ = 0,7 y 1 con τ = 1 `[medido: manifests de runs/s004/chat/runs]`.

## Fuentes externas

Ninguna nueva: no se agrega dependencia, modelo ni métrica.

## Qué existe y qué falla

- `prompt_preview` mostraba los primeros 80 caracteres del prompt con su plantilla: las 304 filas empezaban igual (`<|im_start|>system You are…`) y no se podía elegir una pregunta.
- De los 25 grupos comparables, 21 tienen dos corridas del mismo planner que solo cambian el tope de tokens (256 y 512, o 128), y 3 tienen un solo planner `[medido: /api/groups]`. Comparar abría canvases repetidos.
- El comparador no decía qué pregunta se estaba respondiendo.
- `forced_leftmost` (3539 de los 12479 motivos en 60 trazas) no tenía etiqueta y se veía el código en inglés `[medido]`.
- El panel de decisión quedaba debajo del canvas, casi entero fuera de la pantalla a 1440 × 900.
- Con 304 corridas, las barras de "NFE por token" de Corridas se salían de su tarjeta.
- El comando documentado para las repeticiones no pasaba `--runs-dir`, así que Corridas y Comparar salían vacías.

## Enfoque elegido

1. **Pregunta legible** (Python, `api/service.py`): el preview de un prompt ChatML es el primer mensaje del usuario, como los títulos del chat (`title_for`), más "· respuesta N" si no es la primera respuesta de la charla. Otro formato de prompt queda como estaba.
2. **Nombres:** `describePlanner` escribe PARD y L2R como Benchmarks. `threshold` es otra regla y no cambia de nombre. Los ids, los manifests y la API siguen con `threshold-prefix`.
3. **Comparar sin repetidos:** la lista abre una corrida por planner con el mismo tope de tokens; los 3 grupos con un solo planner no se ofrecen. El botón Comparar del visor hace lo mismo, salvo que eso deje afuera la corrida que se está viendo. Todas las corridas siguen en Corridas, donde se pueden marcar a mano.
4. **Comparador:** muestra la pregunta y usa letra más grande cuando hay dos corridas.
5. **Visor:** en pantallas anchas el panel de decisión va al costado del canvas (`web/DESIGN.md`: "Numbers and reasons go beside it or below it"). En angostas queda igual. La barra de tiempo se pega al borde inferior, como ya hacía en celulares, para que reproducir quede siempre a mano.

Descartado: una pantalla principal nueva y cambiar el orden del modo stand (Lorenzo); fijar un ejemplo destacado (el visitante elige); renombrar "forward" (es la palabra que ya usa el visor).

## Preguntas abiertas

- No hay ninguna corrida grabada con `one-per-word` ni con Nemotron, así que la web no puede mostrar esos resultados del póster generándose.
- ¿Se pueden grabar ejemplos con otros planners? El servidor del chat ya acepta `topk` con cualquier agrupamiento (`co-reveal`, `one-per-word`, `random-paced`, …) y `threshold` con `co-reveal` para `fast-dllm-v2-7b` `[medido: validate_settings, sin GPU]`. Falta decodificarlos en GPU. Comparar solo ofrece grupos de 2 a 4 corridas: si un prompt pasa de 4, deja de aparecer en la lista.
