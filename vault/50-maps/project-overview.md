---
type: map
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [overview, entry-point]
stage: both
related: ["[[stage-1-investigation]]", "[[stage-2-efficient-planners]]", "[[open-questions]]", "[[ref-extension-fastdllm]]", "[[ADR-0001-planner-naming]]"]
---

# Visión general del proyecto

> Nota de entrada. Si es tu primera vez en el vault o en el repo, empezá acá. Dueño: Ciro.

## El problema

Los masked diffusion language models (dLLMs, como LLaDA y Dream) completan una secuencia revelando varias posiciones por paso de denoising, y de ahí sale su ventaja de velocidad frente a los modelos autoregresivos. Pero el modelo produce una distribución marginal por posición, no una conjunta, así que las posiciones reveladas juntas se eligen de forma independiente. El error es la correlación de lo que se agrupa. `[source]` ([[ref-dllm-resumen]], §1.3, p. 3)

Las piezas de una misma palabra son el caso más correlacionado: in|creí|blemente vs in|medi|atamente. En español, con el tokenizador de LLaDA, el 49,1 % de las palabras se parte en más de una pieza; en inglés, el 5,4 %, que es donde se validaron las políticas publicadas. `[source]` ([[ref-main-idea]], Tabla 1; cifras a re-medir por nosotros, ver [[fertility]])

## El mecanismo

En cada paso un forward pass produce confianzas y predicciones para todas las posiciones enmascaradas, y el [[planner]] elige cuáles fijar. Un planner es un par: [[count-rule]] (cuántas posiciones por paso: `top-k`, `threshold`, `factor`) x [[grouping-rule]] (cómo se tratan las piezas de una palabra: `co-reveal`, `one-per-word`, `word-serial`, `word-gated`, `random-paced`). Nombres según [[ADR-0001-planner-naming]] (provisional). Nunca usar las letras A/B/C/D de los documentos viejos.

## Las dos etapas

1. **Etapa 1, investigación y observación** ([[stage-1-investigation]]). Cómo revelan tokens los dLLMs (LLaDA, Dream, Fast-dLLM) y los planners publicados en español vs inglés. Medir, observar, formular hipótesis sobre cómo sería un buen planner para estos idiomas. Los primeros experimentos probablemente sobre el modelo chico Fast-dLLM v2 1.5B, y luego LLaDA-8B-Instruct y Dream-7B. El "costo de co-revelar" (contrafactual: revelar juntas vs serializar desde el mismo estado) es un diagnóstico, no el objetivo.
2. **Etapa 2, planners eficientes** ([[stage-2-efficient-planners]]). Comparar planners en velocidad, calidad (proficiencia) y robustez a cómputo real igualado (frontera de Pareto calidad vs forward passes reales, barriendo τ / k, modos de cache y tamaño de bloque), probablemente en el régimen de Fast-dLLM (bloques, τ, PrefixCache / DualCache), y diseñar un planner mejor.

## Marco vigente

El marco final es [[ref-extension-fastdllm]]. [[ref-main-idea]] y [[ref-factibilidad]] están superados en marco y nombres. [[ref-dllm-resumen]] es fondo válido. Resumen del marco: la pregunta central es qué planner gana y en qué régimen (k fijo vs umbral), cuán robusto es, y si conviene decidir por grupo. El ranking puede cambiar de un régimen a otro.

## Hardware

Una RTX 4090 de 24 GB. Solo inferencia, sin entrenamiento. El plazo no es un factor que guíe las decisiones. (Nota: [[ref-factibilidad]] asumía una placa distinta; el modelo de costo de ese documento hay que recalcularlo.)

## Equipo

Cuatro estudiantes de la Universidad de San Andrés (UDESA), materia de Procesamiento del Lenguaje Natural: Ciro Vilmer, Baltasar Oostdijk, Lorenzo Door, Franco Sandri. Cada uno trabaja con agentes de código (principalmente Claude Code; también posiblemente Codex, Cursor, Gemini), en paralelo sobre el mismo repo.

## Estado actual

Solo el andamiaje (scaffold) del repo y del vault. **No se corrió nada todavía.** No hay código de harness, ni mediciones propias, ni hipótesis registradas. Todas las cifras de este vault vienen de los documentos de `90-attachments/` y están marcadas `[source]`.

## Próximo paso

Escribir la nota de research del harness en `10-research/investigations/` (con la plantilla `_meta/templates/research.md`, según [[ADR-0004-research-before-doing]]): un wrapper alrededor de los dLLMs con un único loop de generación (bloques, cache, contador de NFE real), planners enchufables, trace por paso y snapshot/restore del estado de decodificación para ramificar contrafactuales. Esa nota debe decidir entre un loop propio y construir sobre ZHZisZZ/dllm (ver [[open-questions]]). Después, recién, se implementa.

## Decisiones

- [[ADR-0001-planner-naming]] (provisional)
- [[ADR-0002-repo-and-environment]]
- [[ADR-0003-language-policy]]
- [[ADR-0004-research-before-doing]]
- [[ADR-0005-agent-instruction-files]]

## Preguntas abiertas

Ver [[open-questions]].

## Documentos de referencia

- [[ref-extension-fastdllm]] (vigente)
- [[ref-dllm-resumen]] (fondo válido)
- [[ref-main-idea]] (superado)
- [[ref-factibilidad]] (superado)

Conceptos: [[planner]], [[count-rule]], [[grouping-rule]], [[fertility]], [[nfe]]. Glosario: [[glossary]].
