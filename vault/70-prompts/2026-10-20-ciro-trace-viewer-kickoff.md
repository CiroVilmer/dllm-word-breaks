---
type: prompt
status: consumed
created: 2026-10-20
updated: 2026-10-21
author: ciro
written_by: claude-code
tags: [prompt, web, api, trace, viewer]
stage: both
log: "[[2026-10-20-ciro-session-harness-qwen3-viewer]]"
consumed_by: "[[2026-10-21-ciro-trace-viewer-stage1]]"
related: ["[[2026-10-20-trace-viewer-design]]", "[[ADR-0012-trace-viewer-architecture]]", "[[ADR-0009-web-stack]]"]
---

# 2026-10-20 Arranque del trace viewer (etapa 1 viewer/comparador, etapa 2 chat)

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Build the trace viewer for the dLLM planners harness in two stages. Stage 1: a read-only viewer and comparator of existing runs in `runs/`. Stage 2: a chat where Ciro picks the model, several planners and the basic dLLM parameters, sends one request that runs with every chosen planner, and then jumps to the comparator of those traces. Architecture B: Next.js app in `web/` + local FastAPI app in `src/dllm_planners/api/` that reads `runs/` and, in stage 2, decodes with the model kept in memory, calling the harness directly (no subprocess).

### Current state

- Repo `C:\dev\dllm-planners`, `main` at `7453c21` (plus the planning commit(s) on `cv/docs-viewer-plan`, see the origin log). Harness core done: single decode loop, Fast-dLLM v2 and Qwen3-0.6B MDLM adapters with GPU parity against the official samplers (semi-AR blocks included, default `--block-size 32` for Qwen3), trace v0 writer (`manifest.json`, `samples/s0/steps.jsonl`, `samples/s0/result.json`), `scripts/run.py`, `scripts/explore_qwen3_mdlm.py`. CPU test suite: 768 passed (reported by Ciro, not re-run by the planning session).
- Traces live in `runs/` (gitignored, local to Ciro's PC). A good one to inspect: `runs/20261021-002425-qwen3-0.6b-mdlm-topk-steps128/`. Note: `prompt_text` is the raw user prompt WITHOUT the chat template; `prompt_ids` holds the full templated prompt; there are no per-token prompt pieces; `steps.jsonl` ids (`tok`, `top_ids`) have no text; `result.tokens` stops at the first stop token (97 of 128 revealed positions in that trace). Read the files with UTF-8 (`PYTHONIOENCODING=utf-8` on Windows).
- `web/` is a Next.js 16.4.2 scaffold with `output: 'export'` (ADR-0009). No UI built.
- ADR-0012 (supersedes ADR-0009) is `proposed`, not accepted. ADR-0009 stays untouched until ADR-0012 is accepted.
- No new dependencies have been added. FastAPI/uvicorn and frontend libs are pending Ciro's approval.

### Branch and files

- Branch: create `cv/feat-trace-viewer` from an up-to-date `main` (`git pull` first; merge `cv/docs-viewer-plan` first if it is not on `main` yet). This is a new subsystem and a shared contract: open a PR for human review.
- Design note: `vault/10-research/investigations/2026-10-20-trace-viewer-design.md`.
- ADR: `vault/40-decisions/ADR-0012-trace-viewer-architecture.md`.

### Done so far

- Requirements, trace v0 data gaps (with exact fixes), architecture, endpoint sketch, type contract, canvas reconstruction choice, staged increments, risks and open decisions are all in the design note.

### Next steps

1. **FIRST, before any UI code: ask Ciro for his visual reference** and agree the design direction with him. Use the design skills available in Claude Code (`frontend-design:frontend-design`, `impeccable`, `ui-ux-pro-max`) to analyze the reference and propose a direction (layout of the five views, decision panel, co-reveal highlighting). Record the agreed direction in the session log ("Decisiones") or in a short addition to the design note. The design note deliberately makes no visual choices.
2. Confirm the open decisions with Ciro (defaults are in the design note, section "Decisiones abiertas"): approval of dependencies (`fastapi`, `uvicorn` in a uv dependency group `api`; `openapi-typescript` in `web/`; any frontend library), the type-generation mechanism (recommended: pydantic models → FastAPI OpenAPI → `openapi-typescript`, with drift tests), `schema_version` policy, and acceptance of ADR-0012.
3. Once ADR-0012 is accepted: set ADR-0012 to `accepted` and ADR-0009 to `superseded`, then update the rules that assume static export or forbid a server: `web/AGENTS.md` (static-export constraints, commands, data section), `AGENTS.md` ("Where things live" line for `web/`; edit via PR), `README.md` and `README.en.md` (the trace viewer line near the top and "Mapa del repo" / "Repo map"; keep both in sync), `ARCHITECTURE.md` (non-goal "No serving or API layer", invariant "no serving code", codemap entry for `web/` and the new `api/`).
4. Write the implementation plan with skill `superpowers:writing-plans` (save under `docs/plans/`), following the increments of the design note: stage 1 (schema models + type generation + drift tests; new optional trace fields; read-only API; `web/` without static export + typed client; single-run viewer; comparator), then stage 2 (move `run.py` profiles into the package with a CLI parity test; model manager + single GPU worker thread + request endpoints tested with the fake adapter; `manifest.request`; chat UI; human GPU smoke).
5. Execute the plan with skill `superpowers:subagent-driven-development`.

### Constraints

- Follow `AGENTS.md` and `web/AGENTS.md`. In `web/`, read the Next.js guide in `node_modules/next/dist/docs/` before writing Next code (this Next version has breaking changes).
- Keep your own context clean: delegate reading, research and implementation tasks to subagents; keep conclusions, not file dumps.
- Research before doing (`vault/10-research/investigations/`; the design note covers the architecture; add to it rather than duplicating).
- Claim labels in vault notes: `[medido: ...]`, `[fuente: ...]`, `[hipótesis]`, `[no verificado]` (see `vault/_meta/conventions.md`). Flag unreviewed conclusions.
- No AI attribution in commits or PRs (no `Co-Authored-By` trailers, no "Generated with" lines). Conventional Commits. Stage explicit paths only.
- Never load model weights without asking Ciro. GPU runs (`uv run pytest -m gpu`, `scripts/run.py`, stage-2 smoke) are run by Ciro, not by the agent. Stage 1 must not need a GPU (loading a tokenizer only is fine once Ciro agrees).
- Do not add dependencies before approval. Trace schema stays versioned and append-only (new fields optional; never reinterpret old ones).
- `README.md` (Spanish) and `README.en.md` (English) stay in sync. Vault note content in Spanish, file names in English.
- Do not edit accepted ADRs; ADR-0009 only changes status when ADR-0012 is accepted.

### Read first

- `AGENTS.md`, `web/AGENTS.md`, `README.md`, `ARCHITECTURE.md`.
- `vault/10-research/investigations/2026-10-20-trace-viewer-design.md` (design note), `vault/40-decisions/ADR-0012-trace-viewer-architecture.md`, `vault/40-decisions/ADR-0009-web-stack.md`.
- Trace code: `src/dllm_planners/trace/{manifest,sample,io}.py`, `src/dllm_planners/runner.py`, `src/dllm_planners/decoding/records.py`, `scripts/run.py` (`PROFILES`, flags), `src/dllm_planners/decoding/planners/planner.py` (`build_planner`).
- One real trace: `runs/20261021-002425-qwen3-0.6b-mdlm-topk-steps128/` (`manifest.json`, `samples/s0/result.json`, first lines of `samples/s0/steps.jsonl`).
- Origin session log: `[[2026-10-20-ciro-session-harness-qwen3-viewer]]`.

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
