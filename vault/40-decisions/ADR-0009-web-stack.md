---
type: decision
status: superseded
created: 2026-10-17
updated: 2026-10-21
author: ciro
written_by: claude-code
tags: [adr, web, tooling]
stage: both
supersedes: ""
related: ["[[2026-10-17-web-scaffold]]", "[[ADR-0002-repo-and-environment]]", "[[ADR-0004-research-before-doing]]"]
---

# ADR-0009: Stack web (Next.js con static export)

## Contexto

Necesitamos un visualizador de traces de decodificación (qué posiciones revela cada planner en cada paso) y, más adelante, un sitio público del proyecto para una conferencia universitaria. El harness es Python; los traces se escriben como archivos JSON. Detalles de versiones y limitaciones: [[2026-10-17-web-scaffold]].

## Opciones consideradas

1. **Streamlit (o similar en Python)**: una sola toolchain; visuales a medida limitados, y no sirve como sitio de conferencia.
2. **Next.js con static export**: visuales a medida, el mismo proyecto sirve de sitio público estático; agrega Node/pnpm.
3. **Next.js con servidor propio / API**: habilita modo en vivo, pero suma infraestructura que no necesitamos todavía.

## Decisión

Opción 2. App en `web/` con `output: 'export'`; lee archivos de traces producidos por el harness. **El contrato entre Python y la web son los archivos de traces** (schema por definir en un ADR aparte; no se inventa acá). Sin backend. Un modo en vivo vía un servidor Python pequeño queda diferido.

## Consecuencias

- Node y pnpm solo los necesita quien desarrolla la web; quien corre experimentos no los necesita.
- Dos toolchains (uv y pnpm). El schema compartido debe generarse o validarse en ambos lados (mecanismo por definir).
- Limitaciones de static export: sin server actions, API routes dependientes del request, ni features dinámicas de servidor (ver `web/AGENTS.md`).
- Tailwind viene del scaffold por defecto; el diseño no está decidido y requiere nota de investigación aparte.
- `[hipótesis]` Que Next.js rinda mejor que Streamlit para los visuales previstos no está medido.

## Estado

`accepted`, 2026-10-17 (decisión tomada con el responsable del proyecto).
