---
type: decision
status: accepted
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [adr, language, conventions]
stage: both
supersedes: ""
related: ["[[conventions]]", "[[frontmatter]]"]
---

# ADR-0003: Política de idioma

## Contexto

El equipo habla español y el proyecto es sobre español, pero se asume (sin medirlo) que el código, las herramientas y los agentes funcionan mejor y se comparten mejor en inglés. Algunas personas le piden cosas a los agentes en inglés y otras en español.

## Opciones consideradas

1. Todo en español.
2. Todo en inglés.
3. Código y metadatos en inglés; contenido de las notas en español.

## Decisión

Opción 3.

**Inglés:** código, comentarios, docstrings, mensajes de commit, PRs, issues, `AGENTS.md`, `CLAUDE.md`, `ARCHITECTURE.md`, `README.md` de la raíz, skills y definiciones de subagentes; en el vault, nombres de carpetas y archivos (ASCII, minúsculas, kebab-case), claves de frontmatter y valores de enum.

**Español:** el contenido de las notas del vault (los títulos H1 pueden estar en español). Los términos técnicos se quedan en inglés dentro del texto en español: planner, forward pass, NFE, unmasking, KV cache, fertility.

**Agentes:** responden a la persona en el idioma en que esa persona les escribe.

## Consecuencias

- Los archivos del vault se pueden enlazar y buscar sin problemas de acentos o espacios.
- Quien escribe una nota en español usa claves y enums en inglés (ver [[frontmatter]]).
- Un agente que recibe un prompt en español no traduce el repo: responde en español y escribe código y commits en inglés.

## Estado

`accepted`, 2026-10-17.
