---
type: research
status: draft
created: 2026-11-02
updated: 2026-11-02
author: ciro
written_by: claude-code
tags: [research, harness, audit, experiment-spec, issue-14, issue-12]
stage: both
related: ["[[2026-10-31-harness-cost-metrics-audit]]", "[[2026-11-02-comparison-metrics]]", "[[2026-11-02-comparison-models]]", "[[2026-11-02-ciro-harness-comparison-experiment]]", "[[2026-11-02-ciro-comparison-spec-plan]]"]
---

# Auditoría: qué le falta al harness para el experimento de comparación

> **Revisión (2026-11-02):** un segundo subagente chequeó 15 afirmaciones contra el código. El contenido se sostiene, pero algunos números de línea están mal: `planner.py` (la negativa a otros agrupamientos está en `:77-78`, la selección vacía en `:45` y `loop.py:220-221`), `grouping.py` (`CoReveal` en `:10-21`) y `data/io.py` (el chequeo de campos en `:42-44`). Tomá los números de línea como aproximados.
>
> Un subagente de solo lectura (Opus, esfuerzo medio) auditó el código en el commit `9f7305f` (2026-11-02) contra las decisiones de `specs/comparison_experiment/decisions/01-05`. No se editó código ni se usó GPU. `uv run pytest --collect-only -q`: 1513 de 1597 tests recolectados (84 de GPU deseleccionados). **Sin revisión humana.** `[fuente: archivo:línea leído por el subagente]` salvo que diga `[hipótesis]`. Actualiza [[2026-10-31-harness-cost-metrics-audit]], cuyos hallazgos siguen valiendo.

## Resumen

El núcleo funciona: un solo loop con NFE contado adentro, los adapters de Fast-dLLM v2, LLaDA, Dream y AR, y el script de velocidad AR. Casi todo lo que agrega el experimento falta:
- loaders y scorers de calidad de los benchmarks;
- reglas de agrupamiento distintas de `co-reveal`;
- tiempo y batch para dLLMs;
- estadística entre modelos e idiomas;
- el CSV único de resultados.

Varios huecos están en el formato del spec de bench y en contratos compartidos (interfaz del planner, esquema de traza, registro de modelos), que según AGENTS.md van por PR.

## Estado por área

### 1. Modelos y adapters

| Requisito | Estado | Evidencia | Cambio necesario | Tamaño |
|---|---|---|---|---|
| Fast-dLLM v2 7B, bloque 32, sub-bloque 8, threshold | existe (sin caché de sub-bloque) | `profiles.py:22-23,263-272`; `count.py:203-230`; `fast_dllm_v2.py:146-152` alimenta los 32 tokens del bloque | P2.4 pide caché de sub-bloque on/off: un modo con la ruta remota `use_block_cache`, con paridad | M |
| LLaDA difusión completa (bloque = largo de generación) | existe | `profiles.py:54-56,89-109` | fijar `block_size == max_new_tokens` en el spec | S |
| LLaDA supresión del EOS por tarea | parcial | solo por CLI (`config.py:48`; `llada.py:51,68`); el bench no tiene la clave (`spec.py:49`) | clave `eos_suppress` por celda; flag para `logits_eos_inf` (`mdlm.py:46,100`) | S |
| Dream con muestreo, 2 semillas, entropía, 2 y 4 tokens por paso | existe | `profiles.py:114,155-164`; `count.py:148,184` (algunos pasos revelan 0) | ninguno | — |
| Nemotron-Labs-Diffusion-8B y su modo AR | falta | no está en `models.yaml` ni en `PROFILES` | adapter nuevo (posición 0 de cada bloque fijada por AR, threshold 0,9, caché KV exacta), entrada en el registro, tipo de par "mismos pesos", oráculo, paridad en GPU | L |
| Qwen2.5-7B / Llama-3-8B por nuestro loop | existe | `models.yaml:82-106`; `ar.py:96-195` | todavía no corrieron en GPU | — |
| AR por HF `generate`, guardando las salidas | parcial | `generate_greedy` (`ar.py:76`) solo lo usa `speed/ar.py`, sin traza ni salidas | camino de bench que guarde las salidas para puntuar, o decidir que las del loop las reemplazan | M |

### 2. Planners

| Requisito | Estado | Evidencia | Cambio | Tamaño |
|---|---|---|---|---|
| top-k con k fijo | parcial | `count.py:15-34`; existe en `run.py --k`, falta como tipo de rate en el bench (`spec.py:51-55`) | tipo `topk` en el bench | S |
| threshold | existe | `count.py:203-230` | — | — |
| factor, EB-Sampler | falta | `planner.py:330-350` | reglas nuevas (EB usa la entropía, que ya está en `StepView`) | S-M |
| top-k en orden aleatorio | falta | el planner no tiene RNG | RNG con semilla desde `DecodeState.rng` | S |
| `one-per-word`, `word-serial`, `word-gated`, `random-paced`, sin pares adyacentes, placebo de fronteras corridas | falta | solo `CoReveal` (`grouping.py:13-24`; `planner.py:328-329`) | 6 reglas. Las de palabra necesitan saber a qué palabra pertenece cada candidato enmascarado, y ni `StepView` ni `DecodeState` lo tienen: **PR de interfaz del planner** | L |
| DUS, PARD (leftmost-k estático), SetCommit (solo selección) | falta | — | cada uno con su nota de investigación | M c/u |
| Regla del faltante (revelar menos y reportarlo) | falta | `planner.py:296-297` rechaza una selección vacía | reportar "menos de k elegibles" por paso (campo en la traza) | S |
| Mapa token→palabra por tokenizer | parcial | lado salida: `WordMap.from_token_ids` (`tokenization/words.py:25-29,68-94`). Lado decodificación: solo la heurística 'Ġ', probada en Qwen (`:19-22`) | tabla por vocabulario de "empieza palabra" para Qwen, LLaDA y Nemotron; los marcadores de LLaDA y Nemotron no se verificaron | M |

### 3. Benchmarks

| Requisito | Estado | Evidencia | Cambio | Tamaño |
|---|---|---|---|---|
| Loaders de MGSM, IFEval/IFEval_es, MMLU-ProX-Lite, FLORES+ | falta | `datasets/` solo tiene `es-handwritten-v1.jsonl`; `read_dataset` rechaza campos desconocidos (`data/schema.py:11-22`, `data/io.py:75-77`) | convertidores desde revisiones fijadas de HF; ampliar el esquema (ids de instrucción de IFEval, opciones de MMLU, claves de pareo) | M |
| MGSM con 8 ejemplos | falta | `text` es de un solo turno | renderizar los ejemplos | S |
| Plantillas de chat | existe | `encode_prompt` en `runs/config.py` | — | — |
| Mismo tope en es y en | parcial | `max_new_tokens` va por spec (`spec.py:47-48`) | un spec por benchmark × idioma con el mismo tope, o un chequeo | S |
| FLORES cortado en el primer salto de línea | falta | `StopPolicy` corta solo por ids (`stop.py:10-49`) | parar en salto de línea o cortar después (sin parada temprana, el NFE y el tiempo incluyen texto de más) | S-M |
| Split del piloto apartado | falta | `limit` es un subconjunto estratificado, no un split (`spec.py:257-278`) | campo o archivo de split | S |
| Revisión del dataset fijada | parcial | solo el sha256 del JSONL (`spec.py:20-24`) | repo y revisión de HF en la metadata y el manifest | S |

### 4. Puntuación

| Requisito | Estado | Evidencia | Cambio | Tamaño |
|---|---|---|---|---|
| Replay de lm-eval 0.4.13, o scorers reimplementados (MGSM flexible/estricto, IFEval, regex de MMLU-ProX, chrF++ con estadísticas por oración) | falta | nada de lm_eval, sacrebleu ni chrF en `src`; `item.answer` y `reference` no se leen; las dependencias no están en `pyproject.toml` | módulo de puntuación con filas por ítem; probar antes el replay en CPU | L |
| Cortar la salida en el primer EOS | existe | `stop.py:44-49`; `metrics/words.py` | usar el mismo corte | — |

### 5. Métricas de idioma

| Requisito | Estado | Evidencia | Cambio | Tamaño |
|---|---|---|---|---|
| Palabras rotas en es y en (Hunspell vía spylls + wordfreq; no-palabra / empalme / duplicado; clase "extranjera") | parcial | `broken_words@1` está fijo en español (`metrics/words.py:90,98`); sin empalmes ni clase extranjera | `broken_words@2` | M |
| Fidelidad de idioma (fastText lid.176) | falta | — | métrica nueva | S |
| LanguageTool | falta | — | métrica nueva (Java 17) | S-M |
| Planillas de validación humana es + en; precisión, recall estratificado, kappa | parcial | `export_annotation` (`aggregate.py:489`) | planilla en inglés y los cálculos | S-M |

### 6. Costo y velocidad

| Requisito | Estado | Evidencia | Cambio | Tamaño |
|---|---|---|---|---|
| NFE por ítem | existe | `trace/schema.py:217-226` | — | — |
| Tokens por forward, sobre contenido y crudo | parcial | `sample.py:114`; `aggregate.py:8-16` | columna explícita | S |
| Exposición: palabras co-reveladas / que cruzan un borde de bloque | parcial / falta | `broken_words.py:13-14` | métrica de cruce de bordes | S |
| FLOPs y bytes analíticos | falta | `ForwardCost` se registra (`loop.py:65-76`); no hay dimensiones de arquitectura (`manifest.py:132-141`) | `speed/cost.py`, dimensiones del `config.json` y marca de lectura/escritura de KV | M |
| Modo de tiempo sin traza (eventos CUDA, sincronización solo en los bordes, warmup, repeticiones) | falta | `loop.py:34-47` sincroniza en cada forward | `decode(..., timing=True)` con test de invariancia (mismos tokens y NFE) y `speed_dllm.py` | M |
| Prefill/decode separados | parcial | solo bajo sincronización de traza; el AR no lo tiene (`speed/ar.py:247-350`) | separarlos en modo de tiempo | S |
| dLLM en batch, estático, con largo forzado | falta | `loop.py:259-260`; `DecodeState` es 1-D | loop y estado en batch; largo forzado ignorando el EOS. Sin máscara de atención hacen falta prompts de exactamente el mismo largo, o agregar máscara y perder paridad `[hipótesis]` | L |
| Barrido de batch hasta OOM | parcial (solo AR) | `speed/ar.py:61,337` | reusar para dLLMs | S |
| Memoria pico (allocated y reserved), p95 | parcial | solo AR y solo allocated; da p50/p90 (`speed/ar.py:40-52,318,347`) | agregar reserved, p95 y dLLMs | S |
| Fracción de tiempo en GPU (torch.profiler) | falta | — | corrida con profiler | S-M |
| Rezagados estimados desde las trazas a batch 1 | falta | los datos están en las trazas | script de análisis | S |
| Prompt corto vs largo | parcial | — | depende de los loaders (8 ejemplos) y del modo de tiempo | S |

### 7. Resultados

| Requisito | Estado | Evidencia | Cambio | Tamaño |
|---|---|---|---|---|
| CSV único de columnas fijas | falta | solo `summary.csv`, `paired.csv`, `report.json`; el #14 no lista columnas | definir columnas (lo hace el spec, `results-schema.md`) y escribirlo | M |
| Bootstrap pareado de 10k | parcial | 2000 remuestreos, por prompt (`aggregate.py:26-31`, `paired.py:35-36`) | parametrizar a 10k | S |
| Contrastes pareados dLLM−AR y es−en | falta (la regla que lo prohibía se eliminó el 2026-11-02, decisión de Ciro) | `ARCHITECTURE.md:74`: "no dLLM cell is paired against an AR cell" | pareo entre modelos e idiomas por id de ítem alineado. Cambiar esa regla es decisión humana (ADR o PR) | M |
| chrF++ de corpus por remuestreo, Holm, equivalencia | falta | — | módulo de estadística | M |
| Plots y tablas desde el CSV | falta | plotting "planned" (`ARCHITECTURE.md:25`) | un script por ítem de `05-plots-and-tables.md` | M |
| Manifest: SHA, revisión del modelo, GPU, versiones | existe | `manifest.py:70-104,124-148` | sumar revisión HF del dataset, dimensiones de arquitectura, `gpu_exclusive` (hoy siempre None, `:88`) y versiones de paquetes nuevos | S |

### 8. Infraestructura

| Requisito | Estado | Evidencia | Cambio |
|---|---|---|---|
| Runbook de la L4 | parcial, desactualizado | `runbook-gcp-l4.md` L24-26 dice que el registro solo tiene el 1.5B y Qwen3 | actualizarlo para 7B/8B, Java 17, lid.176 y diccionarios Hunspell |
| Dependencias aprobadas (lm-eval 0.4.13, sacrebleu 2.6.0, spaCy + es_core_news_sm, spylls, fastText, language-tool-python) | falta | `pyproject.toml` solo tiene pyspellchecker y wordfreq | agregarlas (aprobadas por Ciro el 2026-11-02) |
| Nemotron con transformers 4.57.6 | sin verificar en GPU | — | prueba en GPU, corrida por un humano |

`ARCHITECTURE.md:3` todavía dice que Fast-dLLM v2 corre "without block cache". Tiene caché de prefijo, pero no de sub-bloque: hay que corregir la redacción.

## Paquetes de trabajo propuestos (`[hipótesis: orden del subagente]`)

**Contratos compartidos, cada uno por PR (AGENTS.md):**
- **WP-A, interfaz del planner:** pertenencia a palabra de los candidatos, RNG para las reglas aleatorias, reporte del faltante. Bloquea E3b y las reglas aleatorias, PARD y DUS.
- **WP-B, esquema de traza (aditivo):** dimensiones de arquitectura, rol de lectura/escritura de KV, campos de tiempo, faltante, revisión del dataset, bordes de bloque.
- **WP-C, registro de modelos:** Nemotron y el tipo de par de mismos pesos.
- **WP-D, `DecodeState` y loop en batch:** después de WP-F.

**Independientes, en paralelo:**
- **WP-E, agregados al spec de bench:** rate `topk`, `eos_suppress` y `logits_eos_inf` por celda; la clave de agrupamiento espera a WP-A.
- **WP-F, modo de tiempo:** más `speed_dllm.py`, profiler, memoria reserved y p95. Después siguen WP-D, el barrido hasta OOM y la caché de sub-bloque de v2.
- **WP-G, convertidores de datasets y esquema:** MGSM con 0 y 8 ejemplos, IFEval, MMLU-ProX y FLORES+ (requiere acceso gated de un humano); split del piloto; ids es/en alineados; parada en salto de línea.
- **WP-H, scorers de calidad:** primero la prueba en CPU del replay de lm-eval. Necesita las dependencias y WP-G.
- **WP-I, métricas de idioma:** palabras rotas v2, fidelidad, LanguageTool y la estadística de validación.
- **WP-J, FLOPs y bytes analíticos y estimación de rezagados:** los campos de traza esperan a WP-B.
- **WP-K, estadística:** 10k remuestreos, pareo entre modelos e idiomas, chrF++ de corpus, Holm y equivalencia. Necesita la decisión humana sobre `ARCHITECTURE.md:74`.
- **WP-L, CSV único y scripts de plots:** necesita las columnas del spec.
- **WP-M, runbook e instalación de dependencias.**

**Detrás de la prueba en GPU:** el adapter de Nemotron y los planners nuevos (factor, EB-Sampler, DUS, PARD, SetCommit), cada uno después de su nota de investigación.

## Lo que faltaba (agregado por la revisión)

- E0 / P0.1: fertilidad por tokenizer e idioma (`tokenization/` la lista como planeada).
- Registrar que la plantilla de prompt es idéntica dentro de cada comparación (los pares Qwen usan `dllm-ids`, Llama usa `own-template`).
- Convertidores que rendericen exactamente los prompts de lm-eval si se puntúa con el replay.
- Chequeos de contexto y truncamiento por ítem: Dream con 8 ejemplos; truncamiento por idioma con el tope compartido.
- Estimación de horas con `bench.py plan` para las celdas nuevas.
- Submuestras fijas para los modelos de canvas completo (MMLU-ProX si hace falta, los 100 ítems de P2.9).
- `analysis/paired.py` parea contra una referencia de un token por paso que E2 ya no tiene; el pareo nuevo va en un módulo nuevo.
- El AR por nuestro loop también necesita modo de tiempo (el control de P2.7).

## No verificado

- Las columnas del CSV.
- Los marcadores de inicio de palabra de LLaDA y Nemotron.
- Si la ruta remota `use_block_cache` de v2 coincide con nuestro loop.
- Si el replay de lm-eval funciona.
- Si hay acceso a FLORES+.
- Nada se probó en GPU.
