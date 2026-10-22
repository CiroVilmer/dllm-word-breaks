---
type: prompt
status: open
created: 2026-10-21
updated: 2026-10-21
author: ciro
written_by: claude-code
tags: [prompt, web, api, trace, viewer]
stage: both
log: "[[2026-10-21-ciro-trace-viewer-stage1]]"
consumed_by: ""
related: ["[[runbook-trace-viewer]]", "[[2026-10-20-trace-viewer-design]]", "[[ADR-0012-trace-viewer-architecture]]"]
---

# 2026-10-21 Trace viewer: seguir refinando el diseño y después la etapa 2

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Keep refining the trace viewer's design with Ciro: he has more points to raise. Then plan and build stage 2, the chat that runs one request with several planners on a resident model and opens the comparator.

### Current state

- Stage 1 is **merged to `main`** (merge commit `1400aeb`, pushed) with no PR, because Ciro asked for a direct merge and reviewed it in the session. It includes:
  - a read-only FastAPI API (`src/dllm_planners/api/`, `scripts/serve.py`);
  - pydantic trace schema (`trace/schema.py`, `trace/pieces.py`);
  - the Next.js app in `web/`: runs table home, single-run viewer, comparator, navigation shell, and the mascot.
- How to run it: `[[runbook-trace-viewer]]` (Spanish) and `web/README.md` (English). Short version, two terminals from the repo root: `uv run python scripts/serve.py` and `pnpm --dir web dev`, then open http://localhost:3000.
- **Ciro continues on his laptop.** `runs/` is gitignored, so a fresh clone has no runs and the table is empty. Copy run folders from the desktop PC, or generate new ones; generating needs a GPU and weights, so ask first. The HF cache is also empty there: opening old runs downloads the tokenizer (a few MB, no weights).
- The full gate suite was not re-run right before the merge. Ciro cancelled that run; see the log for exactly what last passed. Run it once when resuming:
  - `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`
  - `pnpm --dir web test`, `lint`, `check:types`, `build`
- Design system: `web/DESIGN.md` (with sidecar `web/.impeccable/design.json`), `web/PRODUCT.md`, and the direction contract comment at the top of `web/src/app/layout.tsx`. Visual reference: a dark violet "AI chat" UI (Zyricon dribbble shot) that Ciro chose. Ciro's taste so far:
  - sidebar on the darkest ground, with a lighter, more opaque floating main panel;
  - small, sophisticated type;
  - navigation lives in the sidebar, with a back button in the top bar;
  - the home is a table, not grouped by prompt;
  - a big mascot perched on top of the NFE/token card.

### Branch and files

- Start from `main` (`git pull`). Create a branch per change, e.g. `cv/feat-viewer-<slug>`.
- Web: `web/src/app/**`, `web/src/components/{shell,runs,viewer,compare,brand}/**`, `web/src/lib/**`, `web/src/app/globals.css`.
- API: `src/dllm_planners/api/**`.

### Done so far

- See `[[2026-10-21-ciro-trace-viewer-stage1]]`: decisions, findings, and what no human has reviewed yet.

### Next steps

1. Ask Ciro for his next design refinements and apply them. Use the Impeccable skill (`impeccable`) and check the result with headless Edge screenshots, since the chrome-devtools MCP may be unavailable. Respect `web/DESIGN.md`, or update it when the system changes.
2. Pending decisions for Ciro:
   - tokenizer download policy: allow the download, or force `local_files_only`;
   - `.canvas` also uses `backdrop-filter`, which contradicts the contract's "glass only on panel/timeline" rule;
   - the cyan model colour in the home chart may be too loud;
   - `content_tokens` does not exclude `<|endoftext|>`;
   - error-code policy (400/404/409/500/503).
3. Look into why the three `top-k-schedule 64 pasos` runs have only 5 output tokens (see `[[open-questions]]`).
4. Stage 2, per the design note:
   - move the `scripts/run.py` profiles into the package, with a CLI parity test;
   - model manager and a single GPU worker thread;
   - `POST/GET /api/requests`, tested with the fake adapter;
   - `manifest.request`;
   - chat UI following the reference home screen;
   - a GPU smoke test run by Ciro.
5. Optional: a script that writes fake-adapter runs into a `runs/` dir, so the UI can be tried without a GPU or copied runs.

### Constraints

- Follow `AGENTS.md` and `web/AGENTS.md`. No AI co-author trailers. Do not edit accepted ADRs or other people's conclusions.
- Never load model weights without asking Ciro. GPU runs are human-only.
- Ask before adding dependencies. The trace schema stays `trace/0`, append-only.
- Read `web/node_modules/next/dist/docs/` before writing Next code (Next 16.4.2).

### Read first

- Vault notes: `[[runbook-trace-viewer]]`, `[[2026-10-20-trace-viewer-design]]`, `[[ADR-0012-trace-viewer-architecture]]`
- Origin session log: `[[2026-10-21-ciro-trace-viewer-stage1]]`
- `web/README.md`, `web/DESIGN.md`

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
