---
type: log
status: active
created: 2026-11-02
updated: 2026-11-02
author: ciro
written_by: claude-code
tags: [log, experiment-spec, issue-14, issue-12, issue-13, planners, metrics, models, benchmarks]
stage: both
branch: "cv/docs-experiment-spec"
prompt: "[[2026-11-02-ciro-harness-comparison-experiment]]"
related: ["[[2026-11-02-ciro-comparison-spec-plan]]", "[[2026-11-02-ciro-harness-comparison-experiment]]", "[[2026-10-31-experiment-spec-research]]", "[[2026-11-02-comparison-metrics]]", "[[2026-11-02-comparison-models]]", "[[2026-11-02-harness-readiness-audit]]", "[[2026-10-31-ciro-ar-baselines-literature-cost-metrics]]"]
---

# 2026-11-02 Spec del experimento de comparación (issue #14): fase de orquestador

> Sesión del 2026-10-31 al 2026-11-02. Arrancó con instrucciones propias de Ciro, no desde un prompt del vault. Dejó dos prompts de arranque: [[2026-11-02-ciro-harness-comparison-experiment]] (cambios al harness) y [[2026-11-02-ciro-comparison-spec-plan]] (escribir el spec).

## Objetivo de la sesión

Decidir con Ciro, punto por punto y con respaldo en papers, qué va en el spec de medición de las Etapas 1 y 2: experimentos, métricas, modelos con sus baselines, benchmarks y plots. Es la fase de orquestador del issue #14 (con los issues #12 y #13 como requisitos). Al final, dejar listos el one-shot del #14 y las sesiones que siguen.

## Qué se hizo

- **Lectura de los issues #12, #13 y #14 y del estado del repo y del vault.**
- **Investigación con ~22 subagentes de solo lectura** (Opus, esfuerzo medio; Ciro pidió fijar el modelo con `[pin]`). Temas:
  - los pares AR de cada dLLM;
  - métricas de idioma y de palabras inexistentes;
  - planners, en 4 grupos (~45 papers de `literature/`);
  - cómo compara planners la literatura;
  - eficiencia dLLM vs AR y lectura dedicada de Kim et al.;
  - serving y guías de reporte;
  - batching y rezagados;
  - métricas de calidad por benchmark (lm-eval 0.4.13);
  - fórmulas de eficiencia para nuestros modelos en la L4;
  - diseño de la métrica de palabras rotas;
  - Nemotron, SDAR y otros candidatos;
  - puntos de uso y decodificado;
  - el paper de LLaDA;
  - protocolo de benchmarks y topes;
  - prompt largo y novedad de E2;
  - auditoría del harness.
- **Cuatro revisores independientes:**
  - dos jueces del borrador v1 de preguntas (E0/E2 y E3);
  - un revisor del prompt del harness con su auditoría;
  - un revisor del prompt del plan junto con `prompt.md`.
  Las correcciones de todos se aplicaron.
- **Entregables en `specs/comparison_experiment/`:**
  - `decisions/01-05`;
  - `drafts/`: v1, v3 y las dos revisiones;
  - `inputs/`: los issues con sus comentarios;
  - `prompt.md`, `agent.json`, `run.sh`, `run-codex.sh` y `README.md`.
- **Notas de investigación:** [[2026-10-31-experiment-spec-research]], [[2026-11-02-comparison-metrics]], [[2026-11-02-comparison-models]], [[2026-11-02-harness-readiness-audit]].
- **Prompts de arranque** para dos sesiones paralelas, ya revisados (ver el encabezado).
- **Prueba en seco de `claude -p`.** Falló por auth del lado nuestro (ver Problemas).

## Decisiones

**Proceso**
- Esta sesión fue la fase de orquestador del #14: lo decidido acá alimenta el prompt del one-shot.

**Experimentos**
- Orden E0 → E2 → E3a → E3b.
- E1 eliminado. Un dLLM a 1 token por paso no es su uso real, y aislar el efecto de la conversión no cambia decisiones sobre planners.
- E2 cuenta la historia completa de calidad, velocidad y costo: batch 1 y barrido hasta OOM, prefill/decode, roofline. No lleva celdas de referencia.
- Se agregó P2.9, prompt corto vs largo (MGSM con 0 y con 8 ejemplos). Ciro rechazó los recortes por redundancia: nadie lo probó a fondo en español.
- P2.5 (rezagados) no es un experimento medido. El protocolo de P2.4 es batch estático con largo forzado, como Peng, más una estimación desde las trazas a batch 1.
- P2.6 (fracción de tiempo en GPU) se mide.
- P2.7: el AR principal va con HF `generate` y caché KV; el AR por nuestro loop queda como control; vLLM y decodificado especulativo, fuera de alcance.
- P0.2 y P0.3 eliminadas. dLLM vs AR también se compara por token, con la fertilidad de P0.1 como control.

**Planners**
- Lista de E3a/E3b por familia de modelo, con controles de adyacencia y un placebo de fronteras corridas.
- k = 1 se queda en E3a.
- Faltante: revelar menos y reportarlo.

**Métricas** (aprobadas)
- MGSM con la extracción flexible como principal.
- Hunspell más wordfreq para las palabras rotas.
- LanguageTool como métrica secundaria.
- Energía, fuera.
- Puntuación con el replay de lm-eval, que se prueba más adelante.
- Dependencias nuevas aprobadas.
- Márgenes: 5 pp, 2 chrF++, 1 palabra cada 100, 10 %.

**Modelos y configuración**
- Pares: Fast-dLLM v2 7B ↔ Qwen2.5-7B-Instruct; LLaDA-8B-Instruct en difusión completa ↔ Llama-3-8B-Instruct; Dream-7B-Instruct ↔ Qwen2.5-7B-Instruct.
- Nemotron-Labs-Diffusion-8B ↔ su propio modo AR, condicional a una prueba en GPU.
- SDAR fuera.
- Los modelos chicos salen del plan, piloto incluido.
- Puntos principales: τ = 0,9 para Fast-dLLM v2 y Nemotron; 2 tokens por paso para LLaDA y Dream. Dream con muestreo, 2 semillas.

**Benchmarks**
- MGSM con 0 ejemplos, tope 512.
- MMLU-ProX con 0 ejemplos y razonamiento, tope 512.
- FLORES completo, en las dos direcciones, tope 128.
- IFEval por ahora solo para modelos por bloques y AR: en canvas completo es inviable por costo.

**Plots y tablas**
- Lista de `05` aprobada.

**Infraestructura**
- Todo se mide en las VMs de GCP con L4 de 24 GB.
- La corrida del spec-writer usa la configuración normal de Claude Code de Ciro.
- Los cambios al harness van en una sesión paralela, no en esta.

**Sin ADR.** Candidato a proponerle al equipo: cambiar la regla de `ARCHITECTURE.md:74`, que prohíbe parear una celda dLLM con una AR. El plan necesita esos contrastes, y es una decisión de equipo cara de revertir.

## Hallazgos

Ningún humano revisó estos hallazgos ni las notas que los respaldan.

**Literatura**
- Ningún paper de la carpeta evalúa planners ni compara dLLMs vs AR en español, ni cruza el largo del prompt con el idioma. `[fuente: búsquedas de subagentes por palabras clave, no exhaustivas]`
- Fast-dLLM v2 y SDAR separan el efecto de la conversión del efecto del paralelismo, pero nadie lo hace por idioma. `[fuente: vía subagente]`
- No hay métrica validada de palabras inexistentes. Los precedentes son NEWR (2410.18836) e Intent-Triggered Anchoring (2610.16516 §4.6). `[fuente: vía subagente]`
- El threshold de confianza en difusión completa colapsa: GSM8K 38,7 contra 79,7 con bloque 32. `[fuente: Jazbec 2512.09106, vía subagente]`
- Dream con T = 0 colapsa (GSM8K 81,8 → 35,0). `[fuente: DreamLM issue #56, vía subagente]`
- La model card de Llama-3-8B lo declara pensado para inglés; la de 3.1 lista el español. `[fuente: model cards de Meta, vía subagente]`

**Mediciones chicas en CPU** (de subagentes, no son experimentos del proyecto)
- pyspellchecker cubre 53 % (es) contra 99 % (en) de las palabras frecuentes; Hunspell, 0,91 contra 0,90. `[medido: CPU, subagente]`
- Nemotron carga con transformers 4.57.6 (config, tokenizer, modelo diminuto). `[medido: CPU, subagente]`

**Hipótesis**
- Fast-dLLM v2 recalcula el bloque de 32 en cada paso: unas 13× más FLOPs por token que el decode AR. `[hipótesis: aritmética]`
- Con el tope de lm-eval, IFEval cuesta ~41× MGSM en modelos de canvas completo. `[hipótesis: aritmética]`
- El alcance decidido estima ~550 h de L4 contra ~260-280 disponibles. `[hipótesis]`

**Harness** ([[2026-11-02-harness-readiness-audit]])
- Falta casi todo lo que agrega el experimento: loaders y scorers, agrupamientos, tiempo y batch para dLLMs, FLOPs, palabras rotas en inglés, estadística entre modelos, CSV único y Nemotron.

## Archivos y ramas tocados

- Rama: `cv/docs-experiment-spec`.
- Commits: `9f7305f` (decisiones, notas, prompt) y `f54c1b3` (conflictos resueltos, prompts de arranque, auditoría). `main` quedó en `f54c1b3` por fast-forward, con push; incluye `f5218bd` de la sesión anterior.
- PR: ninguno.
- Memoria de Claude Code (fuera del repo): estilo de las preguntas, mediciones solo en VMs de GCP, solo modelos grandes.

## Problemas / bloqueos

- **Auth de `claude -p`.** La prueba en seco falló con "Credit balance is too low": en el shell hay una `ANTHROPIC_API_KEY` sin crédito, que tiene prioridad sobre el login de claude.ai. Para correr: `env -u ANTHROPIC_API_KEY bash specs/comparison_experiment/run.sh`, desde una terminal normal.
- **El MCP de GitHub falla por auth;** `gh` funciona.
- **Los archivos de salida de los subagentes quedaron vacíos.** Sus resultados solo existían en la conversación, así que se pasaron a las notas.
- **Codex no está instalado acá.** `run-codex.sh` lleva `--sandbox workspace-write` sin verificar; lo tiene que correr Juan.
- **El presupuesto de GPU no alcanza** para el alcance decidido. El piloto mide tiempos reales y después se recorta por prioridad.
- **El prompt [[2026-10-31-ciro-cost-metrics-and-new-models]] sigue `open`.** Su parte de modelos quedó resuelta acá (Nemotron sí, SDAR no) y su parte de harness la toma [[2026-11-02-ciro-harness-comparison-experiment]]. No lo marqué como consumido: lo decide Ciro.

## Próximos pasos

- **Abrir las dos sesiones paralelas** con [[2026-11-02-ciro-harness-comparison-experiment]] y [[2026-11-02-ciro-comparison-spec-plan]], en worktrees separados.
- **Pasos humanos:**
  - pedir acceso a FLORES+ en HF;
  - asignar quién etiqueta las palabras rotas, en español y en inglés;
  - decidir la regla de `ARCHITECTURE.md:74`;
  - agregar a [[open-questions]] la hipótesis del #12 sobre threshold y batching (o descartarla con motivo);
  - correr la prueba de Nemotron en GPU;
  - revisar las notas de investigación y los resúmenes de papers.
- **Corregir la redacción de `ARCHITECTURE.md:3`:** Fast-dLLM v2 tiene caché de prefijo, pero no de sub-bloque.
