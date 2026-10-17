---
type: map
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [stage-1, moc]
stage: 1
related: ["[[project-overview]]", "[[stage-2-efficient-planners]]", "[[open-questions]]", "[[models-comparison]]", "[[ADR-0008-model-set]]"]
---

# Etapa 1: investigación y observación

> MOC. Dueño: Ciro. Se actualiza por PR.

## Qué cubre

Cómo revelan tokens los dLLMs (LLaDA, Dream, Fast-dLLM) y los planners publicados, en español vs inglés. Medir, observar y formular hipótesis sobre qué hace bueno a un planner en idiomas de alta [[fertility]]. El costo de co-revelar (contrafactual) es un diagnóstico, no el objetivo. Experimentos iniciales probablemente con Fast-dLLM v2 1.5B; después LLaDA-8B-Instruct y Dream-7B.

## Conceptos base

[[planner]], [[count-rule]], [[grouping-rule]], [[fertility]], [[nfe]], [[glossary]].

## Marco y fondo

[[ref-extension-fastdllm]], [[ref-dllm-resumen]].

## Modelos de la Etapa 1

Notas de modelo (borradores sin revisión humana; la selección está propuesta en [[ADR-0008-model-set]]). Tabla y trampas transversales: [[models-comparison]].

- Dev proxies (GPU local de 6 GB): [[fast-dllm-v2]] 1.5B (régimen de bloques, proxy principal) y [[qwen3-0.6b-mdlm]] (debug de la mecánica full-diffusion; no representa la calidad ni el español).
- Grandes (4090): [[llada-8b]] y [[dream-7b]] (full diffusion), [[fast-dllm-v2]] 7B (contraparte del 1.5B). Mapeo proxy a grande propuesto: Fast-dLLM v2 1.5B a 7B (mismo código, tokenizer y `generate()`); Qwen3-0.6B-mdlm a Dream (mismo vocabulario) y a LLaDA (solo la mecánica, otro tokenizer). Que los hallazgos se trasladen es `[hipótesis]`.
- Opcionales: [[llada-moe-7b-a1b]] (otro tokenizer, solo 4090) y [[sdar]] (solo Ampere o superior).
- Método que se aplica sobre LLaDA y Dream: [[fast-dllm-v1]].
- Antes de sacar conclusiones en español: ninguno de los seis modelos reporta datos ni benchmarks en español ([[open-questions]]).

## Se va a enlazar acá (todavía no existe)

- Nota de research del harness (`10-research/investigations/`).
- Notas de papers de los demás planners publicados, con verificación contra el PDF (`10-research/papers/`); ya existe [[fast-dllm-v1]] (cotejo parcial contra el PDF).
- Medición de fertility propia sobre el corpus paralelo.
- Hipótesis (`20-hypotheses/`) y experimentos (`30-experiments/`): piloto de observación, pasos de fallback, contrafactual.
