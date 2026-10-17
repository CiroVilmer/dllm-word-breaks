---
type: decision
status: accepted
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [adr, process, agents]
stage: both
supersedes: ""
related: ["[[ADR-0005-agent-instruction-files]]", "[[conventions]]"]
---

# ADR-0004: Regla "research before doing"

## Contexto

Cuatro personas y varios agentes escriben código en paralelo. Sin una regla, es fácil que cada agente reinvente cosas que ya existen (loops de generación, wrappers de modelos, utilidades) o que haga suposiciones sobre APIs que cambiaron. Según la investigación previa del proyecto (todavía sin nota de research en el vault; no verificado por nosotros), los repos de referencia de dLLMs hardcodean la política de revelado con `if/elif`, no tienen un contador uniforme de NFE ni restauración de estado. `[hipótesis]` Construir sobre ellos sin entenderlos tiene costo.

## Opciones consideradas

1. Sin regla; confiar en el criterio de cada agente.
2. Regla estricta para todo cambio, incluidos los triviales.
3. Regla obligatoria para todo lo no trivial, con excepciones explícitas.

## Decisión

Opción 3. Antes de construir algo no trivial, la persona o el agente debe:

1. Leer las notas relevantes del vault (`50-maps/`, `40-decisions/`, `10-research/investigations/`) y `ARCHITECTURE.md`.
2. Buscar en el repo código existente.
3. Investigar buenas prácticas externas: documentación oficial (Context7 si está disponible o docs del proveedor), implementaciones de referencia (ML-GSAI/LLaDA, NVlabs/Fast-dLLM, HKUNLP/Dream, ZHZisZZ/dllm), papers y registries de paquetes.
4. Escribir una nota de research en `10-research/investigations/YYYY-MM-DD-<slug>.md` (fuentes con URL, qué existe, reutilizar vs construir, enfoque elegido, preguntas abiertas) **antes** de escribir código.
5. Enlazar esa nota desde el PR.

**Excepciones:** typos, renombres y arreglos triviales.

**Implementación:** una regla corta en `AGENTS.md`, el skill `.claude/skills/research-first/SKILL.md` con el procedimiento completo, y un checkbox en la plantilla de PR. Plantilla de nota: `_meta/templates/research.md`.

## Consecuencias

- Hay un paso previo de lectura y escritura que enlentece un poco el arranque, a cambio de menos retrabajo.
- Las notas de research quedan como memoria compartida; el siguiente agente las lee en vez de repetir la búsqueda.
- Primera aplicación esperada: la nota de research del harness (ver [[project-overview]]).

## Estado

`accepted`, 2026-10-17.
