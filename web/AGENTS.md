# web/AGENTS.md

Next.js app (static export): trace visualizer now, public project website later. Global rules (research first, claims and evidence, git, language) are in the root `AGENTS.md`. Decision: `vault/40-decisions/ADR-0009-web-stack.md`.

## Commands (run inside `web/`)

```
pnpm install      # setup (Node LTS; pnpm pinned in package.json "packageManager")
pnpm dev          # dev server
pnpm build        # static export to out/
pnpm lint         # ESLint
```

## Static-export constraints (`output: 'export'`)

- No server actions, API routes that read the request, cookies, rewrites/redirects/headers, proxy, ISR, draft mode, intercepting routes, default image loader (`images.unoptimized` is set).
- Dynamic routes need `generateStaticParams()`.
- Do not enable `cacheComponents` / `partialPrefetching`: the build fails ("PPR cannot be enabled in export mode").
- Browser APIs only inside `useEffect` of Client Components.

## Data

Traces are read from files produced by the Python harness. The schema is TBD and will be an ADR; do not invent one here.

## Design

Not decided. Do not add UI work without a research note and a design decision. Tailwind comes from the scaffold defaults and can be removed.

<!-- BEGIN:nextjs-agent-rules -->

## This is NOT the Next.js you know

This version has breaking changes — APIs, conventions, and file structure may all differ from your training data. Read the relevant guide in `node_modules/next/dist/docs/` (resolved from this file's directory; in monorepos the `next` package may not be visible from the repo root) before writing any code. Heed deprecation notices.

This block is written and re-added by `next dev` — verify at `node_modules/next/dist/server/lib/generate-agent-files.js`. Removing it from a diff only re-creates the uncommitted change; committing it with your work keeps the tree clean.

<!-- END:nextjs-agent-rules -->
