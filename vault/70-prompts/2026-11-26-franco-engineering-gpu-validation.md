---
type: prompt
status: open
created: 2026-11-26
updated: 2026-11-26
author: franco
written_by: claude-code
tags: [prompt, engineering-project, agents, gpu]
stage: both
log: "[[2026-11-26-franco-engineering-simulated-users-and-pages]]"
consumed_by: ""
related: ["[[2026-11-25-dllm-agent-server]]", "[[2026-11-25-agent-loop-local-model]]", "[[2026-11-26-simulated-users]]", "[[2026-11-26-chat-and-agent-pages]]"]
---

# 2026-11-26 Proyecto de ingeniería: validación en GPU y entregable

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Get the first real evidence that the engineering project works with real models on the GPU, and use those sessions to start the course deliverable. The deliverable must show the course's agentic-AI topics, each with evidence. The project is the local dLLM chat server plus agents. It is a course deliverable, separate from the paper.

### Current state

All five phases are merged into `main` (PRs #31 to #35, last merge 91f5fbb):
1. server (`src/dllm_planners/serving/`);
2. web pages `/chat`, `/agents`, `/personas`, `/concepts`;
3. tools and MCP (`agents/tools.py`, `scripts/mcp_server.py`);
4. our own agent loop (`agents/loop.py`, `scripts/agent.py`);
5. simulated users (`agents/orchestrator.py`, `scripts/personas.py`).

Everything is tested on CPU only, with fake backends and scripted models: 3388 passed, deselecting `tests/unit/test_ar_prompt_parity.py`. Nothing has run on a GPU or with a real model. The chat page's client-side JavaScript has never run in a browser. No teammate has reviewed any of it, and ADR-0015 is still `proposed`.

### Branch and files

- Branch: create one from `main`, e.g. `fs/exp-engineering-gpu-validation` (run `git pull` first).
- Key files: `scripts/serve.py`, `scripts/agent.py`, `scripts/personas.py`, `configs/agent_eval/tasks.yaml`, `configs/personas/starter.yaml`, `src/dllm_planners/api/concepts.py`, and `vault/50-maps/open-questions.md` (section "Proyecto de ingeniería").

### Done so far

- Phases 1 to 5 are built, reviewed by fresh agents, and their important findings fixed with TDD. The deferred minors are listed in PRs #33, #34 and #35.
- Node 22 is installed through nvm on Franco's machine. Run `export NVM_DIR="$HOME/.nvm"; . "$NVM_DIR/nvm.sh"` before `pnpm`, and run `pnpm` from `web/`.

### Next steps

1. Ask Franco to delete the partial HF snapshot first: `rm -rf ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct`. It breaks `test_ar_prompt_parity`. Then run the full suite without the deselect.
2. Ask the group before any GPU use, and ask Franco before downloading anything over 2 GB:
   - Qwen2.5-1.5B-Instruct (about 3 GB), with `scripts/download_models.py`;
   - possibly Qwen2.5-7B-Instruct (about 15 GB).
3. With the GPU free and approved, all human-run:
   1. `uv run python scripts/serve.py --chat-model fast-dllm-v2-1.5b`;
   2. try `/chat` in a browser (`cd web && pnpm dev`);
   3. `uv run python scripts/agent.py eval --model qwen2.5-1.5b-instruct-ar` (then the 7B if it fits);
   4. `uv run python scripts/personas.py run`.

   Record peak GPU memory, to answer the open question of whether the agent model fits next to Fast-dLLM v2 on the 24 GB card.
4. Write an experiment note in `vault/30-experiments/`. Label every number exploratory, state n, and record what failed.
5. Check the concept list in `api/concepts.py` against the course syllabus (ask Franco for it).
6. Draft the deliverable: each concept, where it lives in the code, and a real session showing it (the `/concepts` page links to sessions).

### Constraints

- Follow `AGENTS.md`. No AI co-author trailers. Do not edit accepted ADRs or other people's conclusions.
- GPU runs are human-run: the 4090 is shared by four people, so ask first. Downloads over 2 GB need Franco's approval. Do not upgrade Next.js 16.4.2 without the team, even though a known vulnerability is flagged.
- Agent and persona numbers are exploratory, never paper data (Franco, 2026-11-26).

### Read first

- Vault notes: `[[2026-11-25-dllm-agent-server]]`, `[[2026-11-25-agent-loop-local-model]]`, `[[2026-11-26-simulated-users]]`, `[[2026-11-26-chat-and-agent-pages]]`
- Spec: `specs/engineering_project/2026-11-25-dllm-agent-server-design.md` and the phase 2 and 5 designs next to it.
- Origin session log: `[[2026-11-26-franco-engineering-simulated-users-and-pages]]`

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
