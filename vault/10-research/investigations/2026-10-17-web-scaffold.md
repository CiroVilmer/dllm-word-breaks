---
type: research
status: draft
created: 2026-10-17
updated: 2026-10-17
author: ciro
written_by: claude-code
tags: [research, web, nextjs, tooling]
stage: both
related: ["[[ADR-0004-research-before-doing]]", "[[ADR-0009-web-stack]]"]
---

# Scaffold de la app web (Next.js, static export)

> Nota de "research before doing" ([[ADR-0004-research-before-doing]]). Ninguna conclusión de esta nota fue revisada por un humano todavía.

## Pregunta

Qué versiones y comandos usar para crear una app Next.js con static export (visualizador de traces, luego sitio del proyecto), en Windows, con pnpm.

## Notas del vault y código existente consultados

- Notas leídas: `AGENTS.md`, `ARCHITECTURE.md`, ADR-0004, ADR-0005, ADR-0007, `_meta/frontmatter.md`.
- Búsqueda en el repo: no existía código web previo.

## Fuentes externas

| Fuente | URL | Qué aporta |
|--------|-----|-----------|
| Next.js: Static Exports | https://nextjs.org/docs/app/guides/static-exports (leída 2026-10-17; `lastUpdated: 2026-08-09`) | `output: 'export'` genera `out/`; lista de features no soportadas |
| Context7 `/vercel/next.js` v16.2.9 | https://github.com/vercel/next.js/blob/v16.2.9/docs/01-app/02-guides/static-exports.mdx | Mismo contenido; chequeos de build (imagen default, Server Actions, intercepting routes) |
| `create-next-app --help` v16.4.2 | ejecutado localmente | Flags no interactivos: `--ts --tailwind --eslint --app --src-dir --import-alias --use-pnpm --disable-git --yes` |
| pnpm: Installation | https://pnpm.io/installation (leída 2026-10-17) | En Windows recomienda instalar con npm (`npx get-pnpm`); la página no menciona Corepack |
| npm registry / nodejs.org | `npm view next dist-tags`, `nodejs.org/dist/index.json` | Versiones vigentes |

## Qué existe

- `[fuente: npm registry, 2026-10-17]` `next@latest` = 16.4.2 (engines node >=20.9.0); `create-next-app` 16.4.2; pnpm latest 12.14.0.
- `[fuente: nodejs.org dist index, 2026-10-17]` LTS más nueva: 24.22.0 (línea Krypton). Local: Node 24.13.1 (misma línea LTS, parche anterior), pnpm 10.33.0 (global, sin Corepack; `corepack` 0.34.6 existe como paquete npm global pero no se usó).
- `[fuente: doc Static Exports]` No soportado: dynamic routes sin `generateStaticParams()`, route handlers que leen el request, cookies, rewrites/redirects/headers, proxy, ISR, imagen con loader default, draft mode, Server Actions, intercepting routes. Soportado: Server Components (corren en build), Client Components, route handlers GET con `dynamic = 'force-static'`.
- `[medido: scaffold de esta rama, 2026-10-17]` `create-next-app@16.4.2` genera `next.config.ts` con `cacheComponents: true` y `partialPrefetching: true`; con `output: 'export'` el build falla con `Invariant: PPR cannot be enabled in export mode`. Sacar ambas opciones lo resuelve (n=1 build, esta máquina).
- `[medido: idem]` `layout.tsx` por defecto usa `next/font/google` (Geist): el build necesita red para bajar la fuente. `[hipótesis]` En CI sin red habría que self-hostearla.
- El scaffold incluye un `AGENTS.md` con un bloque "nextjs-agent-rules" que `next dev` regenera; se conservó dentro de `web/AGENTS.md`.

## Enfoque elegido

- `pnpm dlx create-next-app@16.4.2 web --ts --tailwind --eslint --app --src-dir --import-alias "@/*" --use-pnpm --disable-git --yes`, versión fijada para reproducibilidad.
- `packageManager: pnpm@10.33.0` (la que está instalada y probada; pnpm 12 existe pero no se probó). Instalación de pnpm si falta: `npx get-pnpm` (recomendación oficial en Windows).
- Tailwind queda por defecto; es removible. `images.unoptimized: true` por el loader default no soportado.
- Alternativas descartadas: Corepack (no se verificó su estado en Node 24 más allá de que está como paquete npm global); Streamlit (ver [[ADR-0009-web-stack]]).

## Preguntas abiertas

- Schema de traces (será un ADR; no inventado acá).
- Si conviene subir a pnpm 12 y Node 24.22 (no probado).
- Cómo validar el schema compartido Python/TypeScript.
