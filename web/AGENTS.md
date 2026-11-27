# web/AGENTS.md

Next.js app: the trace viewer, backed by a local Python API. Global rules (research first, claims and evidence, git, language) are in the root `AGENTS.md`. Decision: `vault/40-decisions/ADR-0012-trace-viewer-architecture.md` (supersedes ADR-0009; the app is no longer a static export). Requirements and plan: `vault/10-research/investigations/2026-10-20-trace-viewer-design.md`.

## Commands (run inside `web/`)

```
pnpm install      # setup (Node >= 22.18, see package.json "engines"; pnpm pinned in "packageManager")
pnpm dev          # dev server
pnpm build        # production build
pnpm lint         # ESLint
pnpm gen:types    # regenerate src/lib/api/schema.d.ts from openapi.json
pnpm test         # node --test over the pure modules (src/**/*.test.ts); needs Node >= 22.18 (type stripping)
pnpm check:types  # fails when src/lib/api/schema.d.ts differs from openapi.json
```

## Status

Built: the API client and types, the pure trace logic (`src/lib/trace/`, `src/lib/compare/`), the design tokens and the shell. The viewer pages (runs list, single run viewer, comparator) are built (stage 1), pending human review. The Benchmarks pages (`/benchmarks`, experiment view, prompt view; `src/lib/bench/`, `src/components/bench/`) and the viewer's sample selector are built, pending human review. Engineering project phase 2 (built, CPU smoke-tested, pending human review): Chat (`/chat`, `/chat/[cid]`, `/chat/requests/[rid]`; `src/components/chat/`, `src/lib/chat/`; a finished reply is animated step by step from its stored trace, `src/lib/chat/live.ts` (replay, not live decoding), above `RunViewer`; try it on CPU with `serve.py --chat-stub`), Agentes (with the pending approvals panel, `ApprovalsPanel`, the page's human-in-the-loop button; it writes only through the chat server's `/api/chat/approvals`, never through the read-only API), Personas and Conceptos (`/agents`, `/personas`, `/concepts`; `src/components/agents/`, `src/lib/agents/`). The chat page's client code has not run in a real browser yet (only lint, types and the pure-module tests). `/concepts` is not in the sidebar (Franco, 2026-11-27); the concept chips on session events link to it. Concept tags and session parsing come from the API; the chat form re-checks only the first settings rules before posting.

## Dev

Two terminals from the repo root: `uv run python scripts/serve.py` (API on 127.0.0.1:8000) and `pnpm --dir web dev`. A one-command launcher may come later.

## Architecture

- Not a static export: do not set `output: 'export'`. Rewrites and route handlers are allowed.
- The app talks to the local FastAPI app in `src/dllm_planners/api/` through a Next rewrite `/api/:path*` -> `http://127.0.0.1:8000/api/:path*` (`next.config.ts`; the `DLLM_API_URL` variable overrides the origin). The API is local research tooling (127.0.0.1, no auth), not user-facing serving. It only reads: `runs/`, and per ADR-0013 (proposed) `results/`, `configs/experiments/` and `datasets/`.
- Domain logic (token pieces, grouping, derived metrics, rates, CIs, paired differences, word flags) lives in Python, behind the API. Do not reimplement it in TypeScript; the Benchmarks pages only order, label and draw what the API serves.

## Data and types

- Trace schema source of truth: pydantic models in `src/dllm_planners/trace/schema.py`. Do not invent a schema here.
- API types come from `web/openapi.json` via `pnpm gen:types` (openapi-typescript) into `src/lib/api/schema.d.ts`. Generated: never hand-edit it; regenerate instead. After an API change run `uv run python scripts/export_openapi.py`, then `pnpm gen:types`; `pnpm check:types` fails on drift.

## Design

Follow the "Dirección visual" section of `vault/10-research/investigations/2026-10-20-trace-viewer-design.md`. Do not add UI work that contradicts it without updating that note first.

<!-- BEGIN:nextjs-agent-rules -->

## This is NOT the Next.js you know

This version has breaking changes — APIs, conventions, and file structure may all differ from your training data. Read the relevant guide in `node_modules/next/dist/docs/` (resolved from this file's directory; in monorepos the `next` package may not be visible from the repo root) before writing any code. Heed deprecation notices.

This block is written and re-added by `next dev` — verify at `node_modules/next/dist/server/lib/generate-agent-files.js`. Removing it from a diff only re-creates the uncommitted change; committing it with your work keeps the tree clean.

<!-- END:nextjs-agent-rules -->
