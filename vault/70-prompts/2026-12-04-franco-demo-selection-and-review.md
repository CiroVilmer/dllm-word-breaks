---
type: prompt
status: open
created: 2026-12-04
updated: 2026-12-04
author: franco
written_by: claude-code
tags: [prompt, engineering-project, demo, personas, failures, web]
stage: both
log: "[[2026-12-04-franco-s004-demo-run-and-failures]]"
consumed_by: ""
related: ["[[2026-12-04-s004-demo-run]]", "[[2026-12-04-reply-failure-flags]]", "[[2026-12-04-s004-demo-replay]]", "[[2026-11-26-franco-engineering-gpu-validation]]"]
---

# 2026-12-04 Demo del 12/12: elegir conversaciones y revisar la web

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Prepare the engineering-project demo of 2026-12-12. The demo replays recorded persona conversations (Fast-dLLM v2 7B server, Qwen2.5-7B personas, recorded on the lab machine s004) in the web app, and makes their failures visible.

### Current state

- Everything is merged into `main` (last commit 8676f1e).
- The recorded data lives only on Franco's laptop, gitignored, under `runs/s004/`:
  - `chat/`: 213 traces;
  - `persona-sessions/`: four sessions, each with `failures.json`;
  - `agent-sessions/`: one eval session;
  - `logs/`.
- Sessions:
  - `20261204T200022519419Z`: demo-20, tau 0.9, 512 tokens. Recommended for the demo: 10 of 91 replies cut.
  - `20261204T185653410633Z`: tau 0.9, 256 tokens.
  - `20261204T190407385895Z`: tau 0.7, 256 tokens.
  - `20261204T185320302307Z`: smoke run.
- To view the data:
  1. From the repo root: `uv run python scripts/serve.py --chat-dir runs/s004/chat --persona-sessions-dir runs/s004/persona-sessions --agent-sessions-dir runs/s004/agent-sessions`.
  2. In another terminal: `cd web && pnpm dev` (load nvm first: `export NVM_DIR="$HOME/.nvm"; . "$NVM_DIR/nvm.sh"`).
  3. Open `/personas`.
- Each replay page `/personas/<session>/<persona>` animates every reply from its trace and shows its latency.
- After the animation, every failure flag is highlighted in the text, with a legend. `?vista=completa` shows the whole conversation with no animation.
- The failure flags are automatic detectors with no human review. They include known false positives:
  - "tupla" marked as a broken word;
  - Python code marked as "wrong language";
  - legitimate repeated phrases marked as loops.
- They cannot see content errors.
- No human has reviewed the code, the counts or the notes. Claude has never looked at the highlights or the animation of real data in a browser.

### Branch and files

- Branch: create one from `main` (run `git pull` first), e.g. `fs/docs-demo-selection`.
- Key files:
  - `web/src/components/personas/ConversationReplay.tsx`;
  - `web/src/components/personas/HighlightedText.tsx`;
  - `web/src/lib/personas/failures.ts`;
  - `src/dllm_planners/agents/failures.py`;
  - `scripts/personas.py` (`failures` subcommand).

### Done so far

- The s004 runs were recorded, copied to the laptop, and the weights deleted from s004.
- `failures.json` was written for all four sessions.
- The pages are built and the tests pass.
- Branch `fs/docs-agents-md-engineering-commands` is pushed with the root AGENTS.md command lines. Its PR is not opened.

### Next steps

1. With Franco, open the replays in a browser and check that the highlights, the tooltips and the animation look right.
2. Help Franco and Ciro pick the conversations to show, and list them (session, persona, why) in a vault note or in the log.
3. Open the AGENTS.md PR if Franco agrees. The human is the author; add no AI trailers.
4. If the presentation will quote failure percentages, propose option C: a blinded human annotation sheet over a sample of replies, to measure the detectors' false positives.
5. Remind Franco to delete `~/hf-s004-staging` (32 GB of weights on the laptop) and, if he wants, `/scratch/fsandri/dllm` on s004 (7.9 GB, no weights).

### Constraints

- Follow `AGENTS.md`. Add no AI co-author trailers. Do not edit accepted ADRs or other people's conclusions.
- Engineering work never edits research code: `metrics/`, decoding, runner, trace, bench, and their tests are import-only.
- Label every number exploratory (one machine, one run per config) and never paper data.
- Any new GPU run on s004 needs the weights again. s004 downloads slowly, so download them on the laptop and rsync them over: see the runbook notes in `specs/engineering_project/2026-12-04-s004-demo-runbook.md`.

### Read first

- Vault notes:
  - `[[2026-12-04-s004-demo-run]]`;
  - `[[2026-12-04-reply-failure-flags]]`;
  - `[[2026-12-04-s004-demo-replay]]`.
- Origin session log: `[[2026-12-04-franco-s004-demo-run-and-failures]]`.

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
