---
type: reference
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [reference, framing]
stage: both
source: "vault/90-attachments/extension_fastdllm.pdf"
related: ["[[ref-dllm-resumen]]", "[[ref-main-idea]]", "[[ref-factibilidad]]", "[[project-overview]]", "[[ADR-0001-planner-naming]]"]
---

# Referencia: Extensión del TP a Fast-dLLM

**Validez: VIGENTE. Es el marco actual del proyecto.**

## Qué es

Borrador interno del grupo "para discutir", fechado 14 de octubre de 2026, 4 páginas. Propone ampliar la comparación de políticas de revelado del régimen de LLaDA (k fijo, sin cache) al régimen de Fast-dLLM (bloques, KV cache aproximado, umbral de confianza). Supone leídas las notas de [[ref-dllm-resumen]].

## Qué dice (resumen con ubicación)

- **Objetivo** (§1, p. 1): determinar qué política de revelado es más proficiente, robusta y rápida en idiomas de alta fertility, comparando a cómputo igualado. El costo de agrupar es un supuesto a medir como diagnóstico, no el objetivo.
- **Por qué cambiaría el ranking con umbral** (§2, p. 1-2; conjetura del borrador, condicionada a que el costo de agrupar exista y sin medir): con k fijo ese costo se pagaría en calidad; con umbral, en velocidad (más forward passes por palabra); y con τ bajo la garantía del umbral se cae: (n+1)(1-τ) <= 1 cubre 9 posiciones con τ = 0,9 y solo 2 con τ = 0,7.
- **Las políticas en los dos regímenes** (§3, p. 2): tabla de cuatro políticas (hoy `co-reveal`, `one-per-word`, `word-serial`, `word-gated`; ver traducción abajo).
- **Preguntas P1-P3** (§4, p. 2-3): qué política gana y en qué régimen; qué tan robusta es (τ/k, modo de cache, tamaño de bloque, tokenizador); si conviene decidir por grupo. Más un diagnóstico auxiliar.
- **Diseño experimental** (§5, p. 3): LLaDA-8B-Instruct y Dream-7B con Fast-dLLM; MGSM en inglés y español; τ en {0,5; 0,7; 0,8; 0,9; 0,95}; bloque de 32; cache sin cache / PrefixCache / DualCache. Resultado principal: frontera calidad vs forward passes reales.
- **Piloto** (§6, p. 3): 20 problemas de MGSM por idioma, LLaDA-8B-Instruct con Fast-dLLM, τ = 0,9, DualCache.
- **Alcance y riesgos** (§7, p. 4).

## Traducción de letras (según [[ADR-0001-planner-naming]])

Este documento usa A/B/C/D. No propagar las letras. Equivalencias:

| Letra | Nombre nuevo |
|-------|--------------|
| A | `co-reveal` |
| B | `one-per-word` |
| C | `word-serial` |
| D | `word-gated` |

Aclaración: el doc dice que B "revela al mismo ritmo que C pero sin respetar el orden interno" y sirve de control. En ADR-0001 el control puro es `random-paced`, aparte. Inconsistencia señalada en [[ADR-0001-planner-naming]].

## Cosas a tener en cuenta

- El doc menciona que las políticas publicadas con código (PARD, DAWN, DAPD, CoDiLA) "se corren tal cual"; **no verificamos** a qué familia pertenece cada una (ver [[open-questions]]).
- Las cifras de fertility (49,1 %, 1,771, 1,461) vienen de [[ref-main-idea]] y hay que re-medirlas por nuestra cuenta.
- El doc propone Fast-dLLM v2 como extensión opcional; el proyecto planea arrancar con Fast-dLLM v2 1.5B para el harness (decisión de alcance posterior al doc; ver [[project-overview]]).

## Documento original

![[extension_fastdllm.pdf]]
