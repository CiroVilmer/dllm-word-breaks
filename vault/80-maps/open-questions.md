---
type: map
status: active
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [open-questions]
stage: both
related: ["[[project-overview]]", "[[ADR-0001-planner-naming]]", "[[nfe]]"]
---

# Preguntas abiertas

> Dueño: Ciro. Para agregar una pregunta, proponerlo por PR. Cuando una se resuelve, se tacha con un enlace a la nota o al ADR que la cierra (no se borra).

## Organización del equipo

- **Mecanismo de coordinación de tareas.** ¿GitHub Issues / Project, o notas del vault? A decidir con el equipo. Mientras tanto: una rama por tarea `<iniciales>/<tipo>-<slug>`, PR a `main`, sin commits directos a `main`.
- **Quién se ocupa de qué.** A decidir con el equipo.
- **Confirmar o cambiar la nomenclatura** de [[ADR-0001-planner-naming]] (provisional), incluida la separación entre `one-per-word` y `random-paced`.

## Literatura

- **Mapeo de planners publicados a familias de grouping rule** (PARD, LSP, CLAD, DC-Leap, DUS, DAWN, DAPD, CoDiLA, etc.). La asignación de [[ref-main-idea]] no está verificada. Revisar cada paper original y escribir una nota de paper por cada uno (plantilla `_meta/templates/paper.md`, con la sección "Verificación").

## Cómputo y métricas

- **Cómo contar el cómputo de forma justa con KV cache.** Forwards completos vs parciales; NFE vs FLOPs vs reloj. Ver [[nfe]].
- **Definición del placebo `random-paced` bajo régimen de umbral.** Con `threshold` el número de tokens por paso depende del texto; hay que decidir cómo igualar el ritmo de `word-serial` con agrupamiento aleatorio.

## Implementación

- **Qué base usar para el harness.** Loop propio y delgado (recomendado por la investigación previa del proyecto: los repos existentes hardcodean la política con `if/elif`, no tienen un contador uniforme de NFE y no tienen snapshot/restore) vs construir sobre ZHZisZZ/dllm. Lo decide la nota de research del harness (ver [[project-overview]]). `[hypothesis]` La recomendación citada no está respaldada por una nota de research en el vault todavía.

## Datos a re-medir

- Cifras de fertility (49,1 % / 5,4 %; 1,771 / 1,461): vienen de [[ref-main-idea]]; re-medir con nuestro pipeline ([[fertility]]).
