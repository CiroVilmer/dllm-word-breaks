---
type: reference
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [reference, background, llada, fast-dllm]
stage: both
source: "vault/90-attachments/dllm_resumen.pdf"
related: ["[[ref-extension-fastdllm]]", "[[planner]]", "[[count-rule]]", "[[nfe]]"]
---

# Referencia: Modelos de difusión para lenguaje: LLaDA, Fast-dLLM y Fast-dLLM v2

**Validez: FONDO VÁLIDO.** Notas de lectura del grupo; sirve de base conceptual. No contiene la propuesta del proyecto ni usa las letras A/B/C/D.

## Qué es

Notas de lectura, 13 páginas, 14 de octubre de 2026, sobre LLaDA (Nie et al., 2025), Fast-dLLM (Wu et al., 2025a) y Fast-dLLM v2 (Wu et al., 2025b). Son reconstrucciones del grupo, no los papers: las cifras citadas ahí se toman como `[fuente]` de estas notas y no están cotejadas con los papers originales.

## Mapa del contenido

| Sección | Páginas | Tema |
|---------|---------|------|
| 1. Del modelo autoregresivo a la difusión enmascarada | 2-3 | Planner; marginales vs conjunta (§1.3) |
| 2. LLaDA | 3-6 | Arquitectura, preentrenamiento, SFT, muestreo (§2.4), commit irreversible |
| 3. Fast-dLLM | 6-9 | Por qué no hay KV cache, bloques, cache aproximado (PrefixCache/DualCache), umbral (§3.4) |
| 4. Fast-dLLM v2 | 9-12 | Atención block-causal, entrenamiento, inferencia, comparación |
| Glosario | 12-13 | Forward pass, planner, commit, confianza, KV cache, bloque |

## Datos útiles para el proyecto

- Fast-dLLM v1 no es un modelo: son técnicas de inferencia sobre LLaDA o Dream. Fast-dLLM v2 sí es un modelo (Qwen2.5 adaptado, 1,5B y 7B). (p. 1)
- Umbral τ = 0,9 por defecto, bloque 32 por defecto; al menos una posición por paso. (§3.2, §3.4, p. 7-8)
- Números de velocidad que reportan las notas, sin cotejar con los papers: v1 hasta 27,6x contra LLaDA sin optimizar; v2 2,5x contra Qwen2.5 con KV cache; según las notas no son comparables entre sí. (§3.5 y §4.6, p. 9 y 12)
- Ojo con la notación: τ es el umbral de generación; t es la proporción de máscaras en entrenamiento. (§4.1, p. 10)

## Documento original

![[dllm_resumen.pdf]]
