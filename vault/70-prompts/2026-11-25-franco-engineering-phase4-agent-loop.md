---
type: prompt
status: consumed
created: 2026-11-25
updated: 2026-11-26
author: franco
written_by: claude-code
tags: [prompt, engineering-project, agents]
stage: both
log: "[[2026-11-25-franco-engineering-agent-server]]"
consumed_by: "[[2026-11-26-franco-engineering-agent-loop]]"
related: ["[[2026-11-25-dllm-agent-server]]", "[[ADR-0015-interactive-server-and-agent-tools]]"]
---

# 2026-11-25 Proyecto de ingeniería, fase 4: loop de agente propio con un modelo local

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Build phase 4 of the engineering project: our own agent loop that uses the phase 3 tools with a local open-weights model. It needs a hard budget, human approval for costly actions, full transcripts and an evaluation on tasks with known answers. No paid API. Explain each agentic-AI concept to Franco as you go, in Spanish.

### Current state

- The spec is `specs/engineering_project/2026-11-25-dllm-agent-server-design.md` (phase 4 section). It was approved by Franco and rewritten for "no paid API".
- Phase 1, the chat server `src/dllm_planners/serving/`, is in PR #31, branch `fs/feat-serving-core`.
- Phase 3, tools plus MCP `src/dllm_planners/agents/`, is on branch `fs/feat-agent-tools`, stacked on #31, in its own PR.
- Both are CPU-tested only. Neither is merged: ADR-0015 is `proposed` and needs team acceptance.
- Nothing has run on GPU, and Claude Code over MCP has not been tried against a real model.
- The tools are `ToolBox.call(name, arguments) -> dict` in `src/dllm_planners/agents/tools.py`. `TOOLS` carries a name, a description and a JSON schema per tool. Errors come back as `{"error": ...}`. The budget is enforced in code, atomically, and rebuilt from the call log.

### Branch and files

- Branch: create `fs/feat-agent-loop` from `fs/feat-agent-tools` (run `git pull` first; rebase on `main` if #31 has merged).
- Read: `src/dllm_planners/agents/tools.py` and `client.py`; `configs/models.yaml` (`qwen2.5-7b-instruct-ar`); `src/dllm_planners/models/ar.py` (how the AR model is loaded today).

### Done so far

- The spec, phase 0 (research note, ADR-0015 draft), phase 1 and phase 3, each with a final fresh-reviewer pass and fixes.

### Next steps

1. Research first: write a vault investigation note.
   - Check how Qwen2.5-7B-Instruct's chat template expresses tools and tool calls, from its tokenizer config at the pinned revision; never from memory.
   - Check how to parse its tool calls robustly.
   - Find a smaller fallback model in case the 7B and the dLLM server do not fit together on the 24 GB 4090 (unmeasured).
2. Brainstorm the phase 4 design with Franco, briefly, since the spec already fixes most of it. Then write the plan in `docs/plans/`.
3. Design. A small model interface, `chat(messages, tools) -> reply with optional tool calls`, so another backend can plug in. The loop:
   - send;
   - parse the tool calls;
   - validate them through `ToolBox.call`;
   - append the results;
   - repeat until there is an answer or the turn limit is reached;
   - handle malformed calls with a readable error back to the model.
4. Guardrails in code: max turns, max agent tokens, the phase 3 budget, and a human approval gate (CLI first) before `generate` beyond a small free quota.
5. Transcript of every session: model inputs and outputs, tool calls and results, token counts.
6. Evaluation: tasks with known answers from committed results. Example: `read_results("cp4-dllm-mgsm")` must lead to "PARD tau 0.9 is slower in Spanish, 1.76 vs 2.25 kept tokens per reveal forward". Grade on conclusion, traceability and budget.

### Constraints

- Follow `AGENTS.md`. No AI co-author trailers. Do not edit accepted ADRs or other people's conclusions.
- GPU: the 4090 is shared, so loading a model or running GPU tests is human-run, ask first. Develop on CPU with a scripted fake model that emits tool calls.
- New dependencies: ask Franco first. Prefer `transformers`, which is already a dependency.
- Agent numbers are exploratory, never paper results.

### Read first

- Vault notes: `[[2026-11-25-dllm-agent-server]]`, `[[ADR-0015-interactive-server-and-agent-tools]]`, `[[open-questions]]` (engineering project section).
- Plans: `docs/plans/2026-11-25-engineering-phase3-agent-tools.md` ("Deviations from the spec").
- Origin session log: `[[2026-11-25-franco-engineering-agent-server]]`

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
