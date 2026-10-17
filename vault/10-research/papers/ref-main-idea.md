---
type: reference
status: superseded
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [reference, superseded]
stage: both
source: "vault/90-attachments/main_idea.pdf"
related: ["[[ref-extension-fastdllm]]", "[[ref-factibilidad]]", "[[ADR-0001-planner-naming]]", "[[fertility]]"]
---

# Referencia: Políticas de desenmascarado para tokens altamente correlacionados (propuesta original)

**Validez: SUPERADO en marco y nombres.** Sigue siendo fuente de ideas, de la tabla de fertility y de la bibliografía citada. El marco vigente es [[ref-extension-fastdllm]].

## Qué es

Propuesta original del TP (paper corto de 4 páginas, sin fecha en el PDF; metadatos del archivo: 23 de septiembre de 2026). Autores: Ciro Vilmer, Baltasar Oostdijk, Lorenzo Door, Franco Sandri. Plantea medir el costo de co-revelar piezas correlacionadas en dLLMs, comparar las políticas publicadas a cómputo igualado y evaluar una política que decide por grupo.

## Qué NO propagar

Usa los rótulos **A/B/C/D** (políticas) y **C1-C3** (preguntas). No usar esas etiquetas en notas ni en código.

Traducción de letra vieja a nombre nuevo (según [[ADR-0001-planner-naming]], provisional):

| Letra vieja | Nombre nuevo |
|-------------|--------------|
| A (co-revela) | `co-reveal` |
| B (separa sin orden; también control) | `one-per-word` (el control puro es `random-paced`) |
| C (serializa en orden) | `word-serial` |
| (sin letra; es la "política que decide caso por caso", C3, §2.4) | `word-gated` (en [[ref-extension-fastdllm]] se la llama D) |

**Mapeo de políticas publicadas a familias: NO VERIFICADO.** El doc asigna PARD, LSP y CLAD a "revelar juntas"; CoDiLA y DC-Leap a "serializar"; DUS, DAWN y DAPD a "separar" (§1 p. 2; §2.3 p. 2; §3 p. 3). Ese mapeo debe cotejarse contra los papers originales; no usarlo como hecho.

## Qué contiene que sigue siendo útil

- Argumento del error marginal-vs-conjunta y la identidad que el documento atribuye a Wen et al. (2026): la KL entre lo que muestrea una política y la distribución verdadera es igual a la conditional total correlation acumulada (Resumen y §1, p. 1). `[fuente]`, sin cotejar con el paper original.
- Tabla 1 de fertility (FLORES-200 devtest), ver [[fertility]] (§2.2, p. 2). A re-medir por nosotros.
- Protocolo contrafactual por grupo (§2.1, p. 2): costo de k-1 forward passes adicionales por grupo.
- Cómo detectar grupos, que según el documento no cuesta cómputo extra: marcador BPE de inicio de palabra e información mutua de pares (§2.3, p. 2-3). Propuesta no verificada: no se probó con los tokenizadores de LLaDA ni Dream.
- Evidencia metodológica reportada: pasos nominales vs forward passes reales (Shah et al., 2026) (§3, p. 3); sin cotejar con ese paper.
- Lista de referencias (p. 4), útil para armar las notas de papers.

## Documento original

![[main_idea.pdf]]
