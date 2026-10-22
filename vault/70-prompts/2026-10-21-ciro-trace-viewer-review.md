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
related: ["[[2026-10-20-trace-viewer-design]]", "[[ADR-0012-trace-viewer-architecture]]"]
---

# 2026-10-21 Trace viewer: verificación humana, PR y etapa 2

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Close stage 1 of the trace viewer: Ciro verifies it with real runs, review findings get fixed, the PR is opened and reviewed. Then plan stage 2 (the chat that runs one request with several planners on a resident model and opens the comparator).

### Current state

- Branch `cv/feat-trace-viewer`, about 40 commits ahead of `main` and not pushed. Stage 1 is built:
  - pydantic trace schema (`src/dllm_planners/trace/schema.py`, `trace/pieces.py`);
  - read-only FastAPI API (`src/dllm_planners/api/`, `scripts/serve.py`, `scripts/export_openapi.py`);
  - Next.js viewer and comparator (`web/`).
- All gates passed at the end of the session: 848 pytest, ruff check and format, 66 `node --test`, `pnpm lint`, `check:types` and `build`.
- No human has reviewed the UI yet. Visual review used synthetic fake-adapter traces only, and the last visual fixes have no screenshots.
- The 5 real runs in `runs/` are old traces without the new presentation fields. The API refills them by loading only the tokenizer (`AutoTokenizer.from_pretrained`), which downloads from the network when the file is not in the HF cache. Ciro has not decided between allowing that download and forcing `local_files_only`.
- `web/DESIGN.md` notes that `.canvas` also has `backdrop-filter`, which contradicts the "only `.page` and timeline are glass" rule in the direction contract (`web/src/app/layout.tsx`). Decide which way and align the code or the rule.
- `.claude/worktrees/` holds untracked leftovers from agent worktrees; delete it by hand.

### Branch and files

- Branch: `cv/feat-trace-viewer` (run `git pull` first if it was pushed).
- Plan: `docs/plans/2026-10-21-trace-viewer-stage1.md` (Task 19 is the hand-off checklist).
- Design: `web/PRODUCT.md`, `web/DESIGN.md`, section "Dirección visual" of `vault/10-research/investigations/2026-10-20-trace-viewer-design.md`.

### Done so far

- ADR-0012 accepted and ADR-0009 superseded; rules and READMEs updated.
- Stage 1 tasks 1-18 implemented. Every task had spec and quality review by subagents, plus a final whole-branch review; all Critical and Important findings were fixed.

### Next steps

1. Ciro runs `uv run python scripts/serve.py` and `pnpm --dir web dev` (two terminals) and opens http://localhost:3000. Check against real runs:
   - the runs list;
   - the single-run viewer: canvas defrost, fresh-token marking, timeline keys ←/→/Home/End/Space, decision panel;
   - the comparator for the `qwen3-0.6b-mdlm-topk-steps64` group;
   - mobile width.
2. Decide the tokenizer download policy, then apply it in `src/dllm_planners/api/tokenizers.py` with a test.
3. Resolve the `.canvas` glass divergence.
4. Review the unreviewed decisions in the origin log: error-code policy (400/404/409/500/503), `content_tokens` not excluding `<|endoftext|>`, and "fewer forced reveals = better" marked as a hypothesis.
5. Open the PR (`gh pr create`). It is a shared contract, so one human review. No AI attribution.
6. After merge, plan stage 2 per the design note:
   - move the `run.py` profiles into the package, with a CLI parity test;
   - model manager and a single GPU worker thread;
   - `POST/GET /api/requests`, tested with the fake adapter;
   - `manifest.request`;
   - chat UI that follows the reference home screen;
   - a human GPU smoke test.

### Constraints

- Follow `AGENTS.md` and `web/AGENTS.md`. No AI co-author trailers. Do not edit accepted ADRs or other people's conclusions.
- Never load model weights without asking Ciro; GPU runs are human-only.
- Ask before adding dependencies. The trace schema stays `trace/0`, append-only.
- Read `web/node_modules/next/dist/docs/` before writing Next code (Next 16.4.2).

### Read first

- Vault notes: `[[2026-10-20-trace-viewer-design]]`, `[[ADR-0012-trace-viewer-architecture]]`
- Origin session log: `[[2026-10-21-ciro-trace-viewer-stage1]]`

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
