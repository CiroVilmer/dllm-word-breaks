---
type: reference
status: superseded
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [reference, superseded, compute]
stage: both
source: "vault/90-attachments/factibilidad.pdf"
related: ["[[ref-extension-fastdllm]]", "[[ref-main-idea]]", "[[ADR-0001-planner-naming]]", "[[nfe]]"]
---

# Referencia: Factibilidad, evaluación y plan de trabajo

**Validez: SUPERADO en marco y nombres.** Algunas partes (modelo de costo, tabla de VRAM, validaciones del harness) pueden seguir siendo útiles como punto de partida, pero hay que revisarlas contra el marco actual y el hardware real.

## Qué es

Documento de 8 páginas "para el oral del Survey", 15 de octubre de 2026 (fecha del texto; metadatos del archivo: 14 de octubre). Evalúa si el proyecto es factible, estima cómputo, define la evaluación y propone un plan de 7 semanas. Menciona un archivo `costo_computo.py` y notas `raw-research/*` que **NO son parte de este proyecto y no deben usarse**: no existen en este repo ni en los documentos de `90-attachments/`.

## Qué NO propagar

Usa **A/B/C/D** y **C1-C3**. Además, la letra D significa acá un **placebo** (agrupado aleatorio al mismo ritmo), mientras que en [[ref-extension-fastdllm]] D es la política adaptativa propia. Colisión de significados: otra razón para no usar letras.

Traducción (según [[ADR-0001-planner-naming]], provisional):

| Letra vieja | Significado en este doc | Nombre nuevo |
|-------------|-------------------------|--------------|
| A | co-revela | `co-reveal` |
| B | separa | `one-per-word` |
| C | serializa | `word-serial` |
| "adaptativa" (C3) | decide por grupo | `word-gated` |
| D | placebo | `random-paced` |

El mapeo de planners publicados a familias que aparece en [[ref-main-idea]] y que este doc hereda es **NO VERIFICADO**.

## Puntos a tener presentes

- **Hardware inconsistente con el proyecto actual.** Supuesto de ese doc (no vigente): escenarios por VRAM (RTX 4080 de 16 GB, 4090, Kaggle, A100) y placa sin confirmar con nvidia-smi. El equipo confirmó una RTX 4090 de 24 GB. Los números de horas hay que recalcularlos con medición propia.
- **Régimen.** Supone que "un dLLM no reutiliza KV cache entre pasos" (§3.1, p. 3) y deja el cache de Fast-dLLM como variable aparte; el marco vigente pone el régimen de Fast-dLLM (bloques, cache, umbral) como foco.
- **Afirmaciones sobre papers publicados** (Tabla 1, p. 2: ocho planners, "verificamos contra el PDF cada uno") **no se re-verificaron acá** y las notas de esos papers no están en el vault. Tratarlas como `[source]` sin cotejar.
- **Validaciones del harness** (§4, p. 6): reproducir LLaDA-8B-Instruct en GSM8K dentro de +-2 puntos; con un token por paso, todas las políticas dan texto idéntico; costo contrafactual exactamente cero en palabras de un token; dos trampas de Dream (`top_k=1` da confianza 1,0; el algoritmo por defecto es aleatorio). Pueden servir de checklist para el harness; las trampas de Dream hay que verificarlas.
- **Plan por semanas** (§5, p. 6-7): referencia histórica; no es el plan vigente (el plazo no es un criterio).

## Documento original

![[factibilidad.pdf]]
