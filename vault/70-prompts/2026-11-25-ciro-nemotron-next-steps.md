---
type: prompt
status: consumed
created: 2026-11-25
updated: 2026-11-28
author: ciro
written_by: claude-code
tags: [prompt, nemotron, issue-30, next-steps, finetuning-branch, stage-2]
stage: 2
log: "[[2026-11-21-ciro-checkpoint4-run]]"
consumed_by: "[[2026-11-28-ciro-nemotron-experiment-build]]"
related: ["[[2026-11-02-comparison-models]]", "[[2026-11-21-checkpoint4-analysis]]", "[[fast-dllm-v2-paper]]", "[[2026-11-17-professor-audio-planner-vs-model]]"]
---

# 2026-11-25 Próximos pasos: investigar Nemotron, resumir el issue #30 y ver por qué testear Nemotron

> Prompt de arranque para la sesión que abre la rama de «finetuneo» después del checkpoint 4. El cuerpo (desde «Prompt») está en inglés y listo para pegar. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

````markdown
Project: dllm-planners. Repo `dllm-planners`, branch `main` (in sync with origin), anchored at commit `0977662`; written 2026-11-25. This prompt and the session log update live on branch `cv/docs-nemotron-handoff` until merged.
Uncommitted at handoff: `note21.md`, `specs/comparison_experiment/draft-checkpoints/`, `vault/.obsidian/graph.json` (not ours, leave them). Vault: `vault/` in the repo. Talk to me (Ciro) in Spanish.

## Goal
Open the "fine-tuning" branch: research Nemotron-Labs-Diffusion, summarise issue #30, and argue why and how to test Nemotron on experiment 1's key experiments. Research and discussion only, no GPU.
Done when: I have, in Spanish, (a) a table of the declared differences between Fast-dLLM v2 and Nemotron-Labs-Diffusion with sources, (b) a summary of what #30 proposes and asks us, (c) a proposal of which experiment-1 tests to run on Nemotron and why, with cost; and the research note below exists.

## Start here, before any edit
1. Mark this prompt `status: consumed`, `consumed_by` = your session log.
2. Check drift: `git fetch`, `git log --oneline 0977662..origin/main`, `git status`, `git worktree list`, `git branch -r | grep -i nemotron`. If someone already started on Nemotron or #30, stop and tell me.
3. Load with the Skill tool: `research-first` (before the note), `delegating-web-research` (outside research), `session-wrapup` (at the end). Papers: the `paper-researcher` subagent; read PDFs here by extracting text with pymupdf.
4. Read:
   - `gh issue view 30` (Juan, 2026-11-24), then #29 and #27 for context.
   - `vault/10-research/investigations/2026-11-02-comparison-models.md` §3: what we already know about Nemotron-Labs-Diffusion-8B. Update it, do not duplicate it.
   - `specs/comparison_experiment/decisions/03-models.md`: Nemotron was the gated second block-diffusion model.
   - `vault/10-research/papers/fast-dllm-v2-paper.md` and `reports/checkpoint_4/checkpoint-4-lectura-critica.pdf` §5 and §7.
   - `reports/experiment_1/experimento-1-resultados.pdf`: experiment 1's checkpoints 0 to 3.
   - The professors' meeting transcripts: NOT in the repo at handoff. Ask me for them and save them in `vault/00-inbox/`. The only one in the repo is `vault/00-inbox/2026-11-17-professor-audio-planner-vs-model.md`.
5. Run `ls runs | grep ptau1.0` and confirm the three checkpoint 4 L2R run dirs are there (gitignored, on my laptop only).

## State
- [VERIFIED] Checkpoint 4 is done, reviewed and on `main`: the Spanish deficit is model-side (MGSM es 75.5 Qwen → 64.5 L2R; en 79.0 → 83.0); PARD ≈ L2R in accuracy; 0 of 1,600 sampled adaptation records are Spanish.
- [VERIFIED] #30 (from `gh issue view 30`): Nemotron-Labs-Diffusion-3B on 50 MGSM pairs scores AR 84/94 and diffusion τ0.9 92/94, against Fast-dLLM v2 at 54/82 on the same items. It proposes a latency model of the Spanish *speed* gap and asks us to rerun it on our L2R traces, without GPU, with 4 deliverables (§4 of the issue).
- [VERIFIED] The L2R traces keep `cand`, `conf`, `top_ids`, `top_p`, `chosen`, `tok` and `win` per step (checked in `steps.jsonl`).
- [VERIFIED] No Nemotron weights are on the laptop.
- [SECONDARY] Earlier notes say: own AR mode on the same weights, a different tokenizer, 8B ≈ 17 GB, 3B ≈ 7.7 GB, maybe transformers ≥ 5 (we pin 4.57.6). Re-check.
- [INFERENCE] Nemotron's AR mode on the same weights is the matched control Fast-dLLM v2 lacks: it could separate decoding from weights without training.
- Untested: where the transcripts are; what the professors agreed.

## Decisions and dead ends
- Decided (me, 2026-11-22): the main line is model-side, following the training branch of #27 (1.5B control plus conversion with Spanish data), after two cheap diagnostics (MGSM in other languages, causal decoding). Source: `reports/checkpoint_4/checkpoint-4-lectura-critica.pdf` §7.
- Rejected: an NTP control at 7B, because the paper used 64 A100s for 12 h. Rejected: SDAR, for the reason in `decisions/03-models.md`.

## Next steps
1. Get the transcripts from me and read them.
2. Nemotron-Labs-Diffusion 3B and 8B from primary sources (cards, paper, code): training data and languages, AR mode, tokenizer, block size, decoding, sizes, transformers version. Build the differences table against Fast-dLLM v2.
3. Summarise #30 in Spanish and check whether its 4 deliverables are feasible from our traces (do not run them yet).
4. With the transcripts, propose which experiment-1 tests to run on Nemotron, what each answers and its cost.
5. Write `vault/10-research/investigations/2026-11-25-nemotron-next-steps.md` (`research-first`) and discuss it with me.

## Constraints
- No GPU jobs, no model downloads over 2 GB, and no #30 code without my go-ahead.
- Ask me before opening or commenting on GitHub issues.
````
