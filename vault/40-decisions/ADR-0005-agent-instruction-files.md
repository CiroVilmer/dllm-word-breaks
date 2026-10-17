---
type: decision
status: accepted
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [adr, agents, process]
stage: both
supersedes: ""
related: ["[[ADR-0004-research-before-doing]]", "[[ADR-0003-language-policy]]"]
---

# ADR-0005: Archivos de instrucciones para agentes

## Contexto

Usamos varios agentes (principalmente Claude Code; posiblemente Codex, Cursor, Gemini). Cada herramienta lee su propio archivo de instrucciones. Según la documentación de Claude Code (no re-leída al escribir esta corrección), Claude Code lee `CLAUDE.md` e ignora `AGENTS.md` si existe un `CLAUDE.md` y este no lo importa. Según Gloaguen et al. (2026), arXiv:2602.11988, los archivos de contexto generados o demasiado amplios bajaron la tasa de éxito y subieron el costo alrededor de un 20 %. `[fuente]` Dato de segunda mano, tomado de la especificación del proyecto (que no está en el repo); no se cotejó contra el paper y no es un resultado nuestro.

## Opciones consideradas

1. Un archivo largo y detallado por herramienta.
2. `AGENTS.md` canónico, y `CLAUDE.md` que lo importa con `@AGENTS.md` más notas exclusivas de Claude.
3. Sin archivo de instrucciones; todo en el prompt.

## Decisión

Opción 2.

- `AGENTS.md` es la fuente canónica de reglas para agentes. Corto (menos de 150 líneas): comandos primero, límites en tres niveles (siempre / preguntar antes / nunca), cosas concretas, y punteros a archivos en vez de contenido en línea.
- `CLAUDE.md` contiene `@AGENTS.md` y solo notas específicas de Claude.
- El conocimiento del proyecto vive en el vault y se lee bajo demanda; no se copia a los archivos de instrucciones.
- No se escriben reglas que un linter pueda hacer cumplir.

## Consecuencias

- Una sola fuente de verdad para todas las herramientas.
- Agregar una regla a `AGENTS.md` tiene costo (todos los agentes la leen siempre): cada regla nueva debe justificarse.
- Si crece de más, se mueve a una nota del vault y se deja un puntero.

## Estado

`accepted`, 2026-10-17.
