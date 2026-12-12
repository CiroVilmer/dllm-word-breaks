---
type: map
status: active
created: 2026-10-17
updated: 2026-12-12
author: ciro
written_by: claude-code
tags: [overview, entry-point]
stage: both
related: ["[[stage-1-investigation]]", "[[stage-2-efficient-planners]]", "[[open-questions]]", "[[ref-extension-fastdllm]]", "[[ADR-0001-planner-naming]]", "[[models-comparison]]", "[[ADR-0008-model-set]]", "[[ADR-0010-model-handling]]", "[[runbook-gpu-4090]]", "[[runbook-trace-viewer]]", "[[runbook-gcp-l4]]"]
---

# Visión general del proyecto

> Nota de entrada. Si es tu primera vez en el vault o en el repo, empezá acá. Dueño: Ciro.

## Estado final (cierre, 2026-12-12)

El proyecto está cerrado. Lo que quedó:

- **Paper**: el paper en formato ACL, en [`paper-acl/`](../../paper-acl/) (PDF: [`paper-acl/main.pdf`](../../paper-acl/main.pdf), 19 páginas). Es un preprint, sin revisión por pares. Según [`paper-acl/README.md`](../../paper-acl/README.md), los autores revisaron el texto, los números y los análisis en cada una de las cuatro iteraciones (2026-12-09 a 2026-12-11).
- **Resultados**: índice en [`results/README.md`](../../results/README.md). Experimento 1 (comparación de planners, checkpoints 0 a 4), experimento 2 (Nemotron-Labs-Diffusion-3B), experimento 3 (fine-tune LoRA en español) y las corridas de huecos del paper (H2 a H4, en `results/paper-gaps/`). Los reportes en español están en [`reports/`](../../reports/).
- **Código**: harness, adapters, planners, bench, análisis y viewer. Ver [`ARCHITECTURE.md`](../../ARCHITECTURE.md).
- **Nunca construido**: los contrafactuales `snapshot()`/`restore()`, la regla de conteo `factor` y las reglas de agrupamiento `word-serial` y `word-gated` (ver [`ARCHITECTURE.md`](../../ARCHITECTURE.md)).

Las secciones "Historial" más abajo son del 2026-10-25 y están superadas.

## El problema

Los masked diffusion language models (dLLMs, como LLaDA y Dream) completan una secuencia revelando varias posiciones por paso de denoising, y de ahí sale su ventaja de velocidad frente a los modelos autoregresivos. Pero el modelo produce una distribución marginal por posición, no una conjunta, así que las posiciones reveladas juntas se eligen de forma independiente. `[fuente]` ([[ref-dllm-resumen]], §1.3, p. 3; nota de lectura, sin cotejar con el paper). Según [[ref-main-idea]] (Resumen e Introducción, p. 1), que cita una identidad de Wen et al. (2026) sin que la hayamos cotejado, el error es exactamente la correlación de lo que se agrupa. `[fuente]` ([[ref-main-idea]], p. 1; de segunda mano)

[[ref-main-idea]] (p. 1) plantea que las piezas de una misma palabra son el caso extremo de correlación (in|creí|blemente vs in|medi|atamente). `[hipótesis]` Es una expectativa teórica que no medimos; con qué frecuencia ocurre y cuánto cuesta en la práctica es lo que la Etapa 1 busca medir. Reportado por [[ref-main-idea]] (Tabla 1, p. 2; no re-medido por este repo): con el tokenizador de LLaDA el 49,1 % de las palabras del español se parte en más de una pieza, contra el 5,4 % del inglés, que según ese documento es el régimen donde se validaron las políticas publicadas (afirmación del grupo, no verificada acá). `[fuente]` ([[ref-main-idea]], Tabla 1, p. 2; cifras a re-medir por nosotros, ver [[fertility]])

## El mecanismo

En cada paso un forward pass produce confianzas y predicciones para todas las posiciones enmascaradas, y el [[planner]] elige cuáles fijar. Un planner es un par: [[count-rule]] (cuántas posiciones por paso: `top-k`, `threshold`; `factor` no se implementó) x [[grouping-rule]] (cómo se tratan las piezas de una palabra: `co-reveal`, `one-per-word`, `no-adjacent-pair`, `shifted-boundary`, `random-paced`; `word-serial` y `word-gated` no se implementaron). Nombres según [[ADR-0001-planner-naming]] (provisional). Nunca usar las letras A/B/C/D de los documentos viejos.

## Las dos etapas

1. **Etapa 1, investigación y observación** ([[stage-1-investigation]]). Cómo revelan tokens los dLLMs (LLaDA, Dream, Fast-dLLM) y los planners publicados en español vs inglés. Medir, observar, formular hipótesis sobre cómo sería un buen planner para estos idiomas. Los primeros experimentos probablemente sobre el modelo chico Fast-dLLM v2 1.5B, y luego LLaDA-8B-Instruct y Dream-7B. El "costo de co-revelar" (contrafactual: revelar juntas vs serializar desde el mismo estado) es un diagnóstico, no el objetivo.
2. **Etapa 2, planners eficientes** ([[stage-2-efficient-planners]]). Comparar planners en velocidad, calidad (proficiencia) y robustez a cómputo real igualado (frontera de Pareto calidad vs forward passes reales, barriendo τ / k, modos de cache y tamaño de bloque), probablemente en el régimen de Fast-dLLM (bloques, τ, PrefixCache / DualCache), y diseñar un planner mejor.

## Marco vigente

El marco de trabajo durante el proyecto fue [[ref-extension-fastdllm]]; el marco de la versión final es el del paper en `paper-acl/`. [[ref-main-idea]] y [[ref-factibilidad]] están superados en marco y nombres. [[ref-dllm-resumen]] es fondo válido. Resumen del marco: la pregunta central es qué planner gana y en qué régimen (k fijo vs umbral), cuán robusto es, y si conviene decidir por grupo. Se conjetura que el ranking puede cambiar de un régimen a otro (`[hipótesis]`, no medido).

## Hardware

Una RTX 4090 de 24 GB, compartida según `AGENTS.md`. Los experimentos principales corrieron en GPUs NVIDIA L4 en Google Cloud. El diseño original era solo inferencia; el experimento 3 agregó un fine-tune LoRA (ADR-0016, propuesto). El plazo no es un factor que guíe las decisiones. (Nota: [[ref-factibilidad]] asumía una placa distinta; el modelo de costo de ese documento hay que recalcularlo.)

## Equipo

Cuatro estudiantes de la Universidad de San Andrés (UDESA), materia de Procesamiento del Lenguaje Natural: Ciro Vilmer, Baltasar Oostdijk, Lorenzo Door, Franco Sandri. Cada uno trabaja con agentes de código (principalmente Claude Code; también posiblemente Codex, Cursor, Gemini), en paralelo sobre el mismo repo.

## Historial: estado al 2026-10-25 (superado)

Al 2026-10-25 (detalle en [[2026-10-25-ciro-gcp-l4-large-model-adapters]]; nada de esto lo revisó todavía el resto del equipo):

- **Harness** (`src/dllm_planners/`): un solo loop de decodificación con contador de NFE, planners enchufables (`top-k`, `top-k-schedule`, `top-k-schedule-dream`, `threshold`, todos con `co-reveal`), traza por paso y `scripts/run.py`. Ver `ARCHITECTURE.md`.
- **Modelos con adapter y paridad exacta** (tokens y NFE iguales al sampler oficial) [medido]:
  - Fast-dLLM v2 1.5B: 14 de 14, fp16, RTX 2060 ([[2026-10-20-ciro-harness-gpu-parity]]).
  - Qwen3-0.6B MDLM: 38 de 38, fp16, RTX 2060 ([[2026-10-20-ciro-qwen3-mdlm-gpu-parity]], [[2026-10-20-ciro-qwen3-mdlm-blocks]]).
  - Fast-dLLM v2 7B (15 de 15), LLaDA-8B-Instruct (14 de 14) y Dream-7B-Instruct (14 de 14, con muestreo): bf16, NVIDIA L4 en Google Cloud ([[2026-10-24-large-model-adapters]]).
- **GPU en la nube:** cada integrante tiene 50 USD de créditos de GCP; una L4 de 24 GB rinde unas 65-70 h por persona `[hipótesis: aritmética con precios de terceros]`. Cuota aprobada en la cuenta de Ciro; guía en [[runbook-gcp-l4]].
- **Trace viewer** (`web/` + API local): tabla de corridas, viewer de una corrida y comparador; muestra el puntaje y el muestreo de Dream. Guía en [[runbook-trace-viewer]].
- **Observaciones en español** (n = 2 prompts por modelo, sin métrica): los tres modelos grandes responden en español; el 7B con τ 0,9 deforma palabras ("posesación", "golaro"), LLaDA y Dream (un token por paso) fallan de otra manera. Datos para [[H-001-co-reveal-broken-words]], no evidencia.
- Las notas de modelo (`10-research/models/`) son borradores de agente; tienen una sección "Estado en el harness" con lo medido.

## Historial: próximo paso planteado el 2026-10-25 (superado)

A charlar con el equipo (sesión 2026-10-25). Lo más directo para la Etapa 1:

- Control de H-001: el mismo prompt con un token por paso (`--tau 1.0` en el 7B) y mirar en el viewer si las piezas de las palabras rotas se revelaron juntas.
- Una métrica de palabra rota y un set chico de prompts en español e inglés, para pasar de observaciones a mediciones (ver [[open-questions]]).
- Grouping rules distintas de `co-reveal` (`one-per-word`, `word-serial`), que necesitan el mapeo token-palabra por tokenizer.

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
- [[ADR-0016-training-in-scope]] (propuesto: suma entrenamiento con LoRA; cambia el "solo inferencia" de Hardware cuando se acepte)

## Preguntas abiertas

Ver [[open-questions]].

## Documentos de referencia

- [[ref-extension-fastdllm]] (vigente)
- [[ref-dllm-resumen]] (fondo válido)
- [[ref-main-idea]] (superado)
- [[ref-factibilidad]] (superado)

Conceptos: [[planner]], [[count-rule]], [[grouping-rule]], [[fertility]], [[nfe]]. Glosario: [[glossary]].

Modelos (borradores sin revisión humana): [[models-comparison]], [[fast-dllm-v2]], [[llada-8b]], [[dream-7b]], [[qwen3-0.6b-mdlm]], [[sdar]], [[llada-moe-7b-a1b]]; método: [[fast-dllm-v1]].

Investigaciones: [[2026-10-17-model-handling]], [[2026-10-17-cloud-gpu-options]], [[2026-10-17-compute-accounting]], [[2026-10-22-gcp-education-credits-gpu]], [[2026-10-24-large-model-adapters]]. Runbooks (`55-runbooks/`): [[runbook-gpu-4090]], [[runbook-gcp-l4]], [[runbook-trace-viewer]].

Proyecto de ingeniería (servidor de inferencia de dLLMs con agentes, borrador sin revisión del equipo): diseño en `specs/engineering_project/2026-11-25-dllm-agent-server-design.md`, investigación [[2026-11-25-dllm-agent-server]], decisión propuesta [[ADR-0015-interactive-server-and-agent-tools]]. Fase 4 (loop de agente propio con un modelo local): [[2026-11-25-agent-loop-local-model]]. Fase 5 (usuarios simulados, multiagente; no es para el paper): [[2026-11-26-simulated-users]]. Fase 2 (páginas Chat, Agentes, Personas y Conceptos en `web/`): [[2026-11-26-chat-and-agent-pages]]. Demo del 12/12 (corridas en s004 con los dos 7B, repetición de conversaciones, marcas automáticas de fallas; exploratorio, sin revisión humana): [[2026-12-04-s004-demo-replay]], [[2026-12-04-s004-demo-run]], [[2026-12-04-reply-failure-flags]]. Cierre del proyecto (2026-12-05: qué se construyó, pruebas con modelos reales incluido el MCP, inspección y correcciones): [[engineering-project]].
