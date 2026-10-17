---
type: experiment
status: draft
created: {{date}}
updated: {{date}}
author: # ciro | baltasar | lorenzo | franco
written_by: # human | claude-code | codex | cursor | other
tags: [experiment]
stage: # 1 | 2 | both
hypothesis: ""    # wikilink entre comillas, ej. "[[H-001-slug]]"
model: ""         # ej. "Fast-dLLM-v2-1.5B (revision SHA)"
planner: ""       # ej. "Threshold + WordSerial"
dataset: ""       # ej. "MGSM-es (20 problemas)"
commit: ""        # SHA del repo con el que se corrió
result: ""        # resumen de una línea una vez terminado
related: []
---

# {{title}}

## Objetivo

Qué pregunta responde y qué hipótesis pone a prueba.

## Setup

- Modelo y revisión (SHA):
- Planner (count rule x grouping rule) y parámetros (τ, k, bloque, cache):
- Datos y semilla:
- Comando exacto:
- Directorio de la corrida: `runs/<run_id>/` (no se commitea; los agregados chicos van a `results/`)

## Resultados

Tabla o figura. Reportar NFE real, no solo pasos nominales. Etiquetar `[observed]`.

## Interpretación

Qué dicen los resultados. Qué no dicen. Separar `[observed]` de `[hypothesis]`.

## Siguientes pasos

- 
