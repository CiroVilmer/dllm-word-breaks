---
type: map
status: active
created: 2026-10-17
updated: 2026-10-22
author: ciro
written_by: claude-code
tags: [overview, entry-point]
stage: both
related: ["[[stage-1-investigation]]", "[[stage-2-efficient-planners]]", "[[open-questions]]", "[[ref-extension-fastdllm]]", "[[ADR-0001-planner-naming]]", "[[models-comparison]]", "[[ADR-0008-model-set]]", "[[ADR-0010-model-handling]]", "[[runbook-gpu-4090]]", "[[runbook-trace-viewer]]", "[[runbook-gcp-l4]]"]
---

# Visión general del proyecto

> Nota de entrada. Si es tu primera vez en el vault o en el repo, empezá acá. Dueño: Ciro.

## El problema

Los masked diffusion language models (dLLMs, como LLaDA y Dream) completan una secuencia revelando varias posiciones por paso de denoising, y de ahí sale su ventaja de velocidad frente a los modelos autoregresivos. Pero el modelo produce una distribución marginal por posición, no una conjunta, así que las posiciones reveladas juntas se eligen de forma independiente. `[fuente]` ([[ref-dllm-resumen]], §1.3, p. 3; nota de lectura, sin cotejar con el paper). Según [[ref-main-idea]] (Resumen e Introducción, p. 1), que cita una identidad de Wen et al. (2026) sin que la hayamos cotejado, el error es exactamente la correlación de lo que se agrupa. `[fuente]` ([[ref-main-idea]], p. 1; de segunda mano)

[[ref-main-idea]] (p. 1) plantea que las piezas de una misma palabra son el caso extremo de correlación (in|creí|blemente vs in|medi|atamente). `[hipótesis]` Es una expectativa teórica que no medimos; con qué frecuencia ocurre y cuánto cuesta en la práctica es lo que la Etapa 1 busca medir. Reportado por [[ref-main-idea]] (Tabla 1, p. 2; no re-medido por este repo): con el tokenizador de LLaDA el 49,1 % de las palabras del español se parte en más de una pieza, contra el 5,4 % del inglés, que según ese documento es el régimen donde se validaron las políticas publicadas (afirmación del grupo, no verificada acá). `[fuente]` ([[ref-main-idea]], Tabla 1, p. 2; cifras a re-medir por nosotros, ver [[fertility]])

## El mecanismo

En cada paso un forward pass produce confianzas y predicciones para todas las posiciones enmascaradas, y el [[planner]] elige cuáles fijar. Un planner es un par: [[count-rule]] (cuántas posiciones por paso: `top-k`, `threshold`, `factor`) x [[grouping-rule]] (cómo se tratan las piezas de una palabra: `co-reveal`, `one-per-word`, `word-serial`, `word-gated`, `random-paced`). Nombres según [[ADR-0001-planner-naming]] (provisional). Nunca usar las letras A/B/C/D de los documentos viejos.

## Las dos etapas

1. **Etapa 1, investigación y observación** ([[stage-1-investigation]]). Cómo revelan tokens los dLLMs (LLaDA, Dream, Fast-dLLM) y los planners publicados en español vs inglés. Medir, observar, formular hipótesis sobre cómo sería un buen planner para estos idiomas. Los primeros experimentos probablemente sobre el modelo chico Fast-dLLM v2 1.5B, y luego LLaDA-8B-Instruct y Dream-7B. El "costo de co-revelar" (contrafactual: revelar juntas vs serializar desde el mismo estado) es un diagnóstico, no el objetivo.
2. **Etapa 2, planners eficientes** ([[stage-2-efficient-planners]]). Comparar planners en velocidad, calidad (proficiencia) y robustez a cómputo real igualado (frontera de Pareto calidad vs forward passes reales, barriendo τ / k, modos de cache y tamaño de bloque), probablemente en el régimen de Fast-dLLM (bloques, τ, PrefixCache / DualCache), y diseñar un planner mejor.

## Marco vigente

El marco final es [[ref-extension-fastdllm]]. [[ref-main-idea]] y [[ref-factibilidad]] están superados en marco y nombres. [[ref-dllm-resumen]] es fondo válido. Resumen del marco: la pregunta central es qué planner gana y en qué régimen (k fijo vs umbral), cuán robusto es, y si conviene decidir por grupo. Se conjetura que el ranking puede cambiar de un régimen a otro (`[hipótesis]`, no medido).

## Hardware

Una RTX 4090 de 24 GB. Solo inferencia, sin entrenamiento. El plazo no es un factor que guíe las decisiones. (Nota: [[ref-factibilidad]] asumía una placa distinta; el modelo de costo de ese documento hay que recalcularlo.)

## Equipo

Cuatro estudiantes de la Universidad de San Andrés (UDESA), materia de Procesamiento del Lenguaje Natural: Ciro Vilmer, Baltasar Oostdijk, Lorenzo Door, Franco Sandri. Cada uno trabaja con agentes de código (principalmente Claude Code; también posiblemente Codex, Cursor, Gemini), en paralelo sobre el mismo repo.

## Estado actual

Solo el andamiaje (scaffold) del repo y del vault. **No se corrió nada todavía.** No hay código de harness, ni mediciones propias, ni hipótesis registradas. Las cifras de este vault vienen de los documentos de `90-attachments/` (reportadas por ellos, sin cotejar con los papers originales) y están marcadas `[fuente]`; la excepción es la cifra de Gloaguen et al. de [[ADR-0005-agent-instruction-files]], tomada de una especificación del proyecto que no está en el repo.

Están escritas las notas de los seis modelos del set (`10-research/models/`), la del método Fast-dLLM v1 ([[fast-dllm-v1]]) y la tabla comparativa [[models-comparison]]. Son borradores de un agente a partir de paper, código, config y model card: **ningún humano los revisó** y no tienen ninguna medición propia. Qué modelos usar y bajo qué reglas está propuesto en [[ADR-0008-model-set]] (`proposed`, pendiente de revisión del equipo).

Hay además tres notas de research sin revisión humana: [[2026-10-17-model-handling]] (vendoring, entorno único, torch y GPU remota; pruebas ad hoc en CPU, nada con pesos reales ni CUDA), [[2026-10-17-cloud-gpu-options]] (GPU en la nube cuando la 4090 no está; precios de terceros del 2026-10-17, nada probado) y [[2026-10-17-compute-accounting]] (cómo contar y comparar cómputo entre planners; solo lectura de papers). El equipo decidió el manejo de modelos en [[ADR-0010-model-handling]] (`accepted`: vendorear el código de los modelos, un solo entorno si se puede, la 4090 por SSH) y hay una guía práctica sin probar en [[runbook-gpu-4090]]. Los pins de transformers y torch siguen sin verificar ([[open-questions]]).

## Próximo paso

Siguiente: los tests locales primero en la PC de desarrollo (RTX 2060, `uv run python scripts/check_env.py`, luego con `--forward` por modelo, con `configs/models.yaml` y `scripts/download_models.py` ya escritos) y recién después la 4090 ([[ADR-0010-model-handling]], [[ADR-0011-load-pinned-remote-code]]). Luego, la nota de research del esquema del trace (qué se loguea por forward; ver las propuestas de campos en [[2026-10-17-compute-accounting]]). Pendiente también:

Escribir la nota de research del harness en `10-research/investigations/` (con la plantilla `_meta/templates/research.md`, según [[ADR-0004-research-before-doing]]): un wrapper alrededor de los dLLMs con un único loop de generación (bloques, cache, contador de NFE real), planners enchufables, trace por paso y snapshot/restore del estado de decodificación para ramificar contrafactuales. Esa nota debe decidir entre un loop propio y construir sobre ZHZisZZ/dllm (ver [[open-questions]]). Después, recién, se implementa.

## Decisiones

- [[ADR-0001-planner-naming]] (provisional)
- [[ADR-0002-repo-and-environment]]
- [[ADR-0003-language-policy]]
- [[ADR-0004-research-before-doing]]
- [[ADR-0005-agent-instruction-files]]
- [[ADR-0006-vault-structure]]
- [[ADR-0007-claims-and-evidence]]
- [[ADR-0008-model-set]] (propuesto)
- [[ADR-0010-model-handling]]
- [[ADR-0011-load-pinned-remote-code]] (reemplaza solo la regla de vendoring de ADR-0010)

## Preguntas abiertas

Ver [[open-questions]].

## Documentos de referencia

- [[ref-extension-fastdllm]] (vigente)
- [[ref-dllm-resumen]] (fondo válido)
- [[ref-main-idea]] (superado)
- [[ref-factibilidad]] (superado)

Conceptos: [[planner]], [[count-rule]], [[grouping-rule]], [[fertility]], [[nfe]]. Glosario: [[glossary]].

Modelos (borradores sin revisión humana): [[models-comparison]], [[fast-dllm-v2]], [[llada-8b]], [[dream-7b]], [[qwen3-0.6b-mdlm]], [[sdar]], [[llada-moe-7b-a1b]]; método: [[fast-dllm-v1]].

Investigaciones: [[2026-10-17-model-handling]], [[2026-10-17-cloud-gpu-options]], [[2026-10-17-compute-accounting]]. Guía de uso de la 4090: [[runbook-gpu-4090]]. GPU L4 en Google Cloud con los créditos de la materia: [[runbook-gcp-l4]]. Cómo levantar el trace viewer: [[runbook-trace-viewer]].
