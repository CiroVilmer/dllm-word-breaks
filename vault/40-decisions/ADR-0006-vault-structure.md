---
type: decision
status: accepted
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [adr, vault, process]
stage: both
supersedes: ""
related: ["[[ADR-0003-language-policy]]", "[[ADR-0004-research-before-doing]]", "[[ADR-0005-agent-instruction-files]]", "[[conventions]]"]
---

# ADR-0006: Estructura del vault

## Contexto

La primera estructura separaba la literatura, los conceptos y las notas de research en tres carpetas de primer nivel, y tenía una carpeta de reuniones. Con cuatro personas y varios agentes trabajando en paralelo aparecieron tres problemas:

- Un mismo paper se podía resumir en la nota de literatura, en un concepto y en una nota de research, con riesgo de resúmenes duplicados que se contradicen.
- Las reuniones no aportaban nada que no fuera una decisión (que ya tiene su ADR) o una tarea (que va a issues).
- No quedaba registro de qué hizo cada sesión de agente ni cómo retomar un trabajo cuando el contexto se llena. Dos sesiones en paralelo no deben pisarse los archivos.

## Opciones consideradas

1. Mantener la estructura y agregar reglas de "no duplicar".
2. Unificar en `10-research/` con tres subcarpetas, eliminar reuniones y sumar logs y prompts.
3. Un solo tipo de nota "research" sin subcarpetas.

## Decisión

Opción 2.

- **`10-research/`** agrupa `papers/` (una nota por paper o documento interno), `concepts/` (solo ideas que necesitan más que un párrafo) e `investigations/` (research before doing, [[ADR-0004-research-before-doing]]). Regla: un paper se resume una sola vez, en `papers/`; las investigaciones y los conceptos enlazan a esa nota en lugar de re-resumirla. Las definiciones de una línea viven en [[glossary]].
- **Hipótesis, experimentos, decisiones y mapas** pasan a `20-hypotheses/`, `30-experiments/`, `40-decisions/` y `50-maps/` (mismo contenido, nueva numeración).
- **Se elimina la carpeta de reuniones**, su plantilla y el tipo correspondiente del esquema. Las decisiones de reuniones se registran como ADR.
- **`60-logs/`**: un log por sesión de agente, con nombre `YYYY-MM-DD-<author>-<topic>.md` (`author` = nombre de pila en minúsculas). Carpeta plana, sin subcarpetas por persona. Nuevo tipo `log` y plantilla `log.md`. Nunca se edita el log de otra persona.
- **`70-prompts/`**: prompts de arranque o relevo para cuando el contexto se llena o el trabajo sigue en otra sesión, con el mismo esquema de nombres. Nuevo tipo `prompt` con `status: open | consumed`, y los campos `log` y `consumed_by`. El cuerpo va en inglés porque es texto para agentes ([[ADR-0003-language-policy]]).
- Para Claude Code, la skill `session-wrapup` automatiza el cierre de sesión; los otros agentes siguen los README de `60-logs/` y `70-prompts/`.

## Consecuencias

- Un solo lugar para la literatura y una regla clara contra los resúmenes duplicados.
- El autor y la fecha en el nombre evitan colisiones entre sesiones en paralelo, y el orden alfabético es el cronológico para todo el equipo.
- Queda un historial de sesiones y un camino explícito para retomar trabajo sin depender de la memoria de una conversación.
- Hubo que actualizar las rutas en todo el repo. Los ADR `accepted` anteriores recibieron solo correcciones de ruta, sin cambiar la decisión.
- Costo: cada sesión agrega un log, y hay que cuidar que los prompts `open` no se acumulen sin usar.

## Estado

`accepted`, 2026-10-17.
