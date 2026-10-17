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

- **Qué base usar para el harness.** Loop propio y delgado (recomendado por la investigación previa del proyecto: los repos existentes hardcodean la política con `if/elif`, no tienen un contador uniforme de NFE y no tienen snapshot/restore) vs construir sobre ZHZisZZ/dllm. Lo decide la nota de research del harness (ver [[project-overview]]). `[hipótesis]` La recomendación citada no está respaldada por una nota de research en el vault todavía.

## Afirmaciones sin verificar (auditoría de 2026-10-17)

Todas siguen marcadas en las notas como `[hipótesis]`, "reportado por" o "de segunda mano / sin verificar" hasta que se resuelvan.

- ¿Los tokenizadores de LLaDA y Dream marcan la continuación de palabra como supone [[ref-main-idea]] (§2.3), y con qué tasa acierta predecir la frontera desde el token más probable? Ver [[grouping-rule]].
- ¿La identidad de Wen et al. (2026) y las cifras de Shah et al. (2026) dicen lo que citan [[ref-main-idea]] y [[nfe]]? Leer los papers originales.
- ¿Es cierto que todos los planners publicados se validaron solo en inglés y código? Afirmación de [[ref-main-idea]] y [[ref-factibilidad]], no verificada por nosotros.
- ¿El umbral traslada el costo de co-revelar a forward passes (pasos de fallback) o las piezas extra salen casi gratis? Ver [[count-rule]]; es lo que mide el diagnóstico de [[ref-extension-fastdllm]].
- Cifra de Gloaguen et al. (2026) de [[ADR-0005-agent-instruction-files]] y comportamiento de Claude Code con `AGENTS.md`: de segunda mano, no verificados en el repo.

## Datos a re-medir

- Cifras de fertility (49,1 % / 5,4 %; 1,771 / 1,461): vienen de [[ref-main-idea]]; re-medir con nuestro pipeline ([[fertility]]).
