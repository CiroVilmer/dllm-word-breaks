---
type: prompt
status: consumed
created: 2026-11-18
updated: 2026-11-18
author: ciro
written_by: claude-code
tags: [prompt, issue-27, planner-vs-model, hypothesis-test, experiment-design]
stage: 2
log: "[[2026-11-12-ciro-checkpoint2-prep]]"
consumed_by: "[[2026-11-18-ciro-issue27-planner-vs-model-test]]"
related: ["[[2026-11-17-professor-audio-planner-vs-model]]", "[[2026-11-10-comparison-checkpoints-0-1]]", "[[ADR-0014-e3b-arms-and-pard]]"]
---

# 2026-11-18 Evaluar el issue #27 y diseñar el test "modelo vs planner"

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

````markdown
Project: dllm-planners. Repo `dllm-planners`, branch `main` (in sync with origin/main), anchored at the commit that adds this prompt; written 2026-11-18.
Uncommitted at handoff: none relevant (`note21.md`, `specs/comparison_experiment/draft-checkpoints/` are not ours). Vault: `vault/` in the repo. Talk to me (Ciro) in Spanish.

## Goal
Evaluate GitHub issue #27 and the professor's request, and design the smallest experiment (or analysis of existing data) that tests statistically whether the planner affects output quality beyond the model, and how much of the measured effect is model vs planner. Stay unbiased: the issue (written by Juan's agent), the professor and I all have a framing; treat each as a hypothesis to check, not as the answer. It is a valid outcome to conclude that existing data already answers part of it, or that the proposed reference does not isolate what it claims.
Done when: a research note `vault/10-research/investigations/2026-11-18-planner-vs-model-test.md` states the estimand(s), null and alternative hypotheses, the test, the cells needed (reusing existing ones where valid), n/power from the variance we already measured, GPU cost, what each result would decide, and the open questions; I approve or reject it; and a short Spanish reply to #27 is drafted for me to post.

## Start here, before any edit
1. Mark this prompt `status: consumed`, `consumed_by` = your session log.
2. Drift: `git fetch`, `git log --oneline -5 origin/main`, `git status`, `git worktree list`. If someone already started this (branch, note or issue comment), stop and tell me.
3. Load with the Skill tool: `research-first` (now), `data:statistical-analysis` (test choice, power), `session-wrapup` (end). Use the `paper-researcher` agent for papers.
4. Read:
   - `gh issue view 27` and `gh issue view 26` (the run #27 would feed).
   - `vault/00-inbox/2026-11-17-professor-audio-planner-vs-model.md`: raw transcript of the professor's audio (with a glossary of transcription errors). His ask, in short: a hypothesis test or statistical decomposition of "model vs planner", and a minimal threshold for a planner effect.
   - `reports/experiment_1/experimento-1-resultados.pdf` (all results so far, no analysis) and `results/comparison-final/checkpoint-3/tables/{pard_vs_threshold,table39}.md`, `checkpoint-3/plots/data/cells.csv`.
   - `src/dllm_planners/decoding/planners/count.py` (`threshold-prefix`), `specs/comparison_experiment/spec-final/spec.md` §17 (risks and confounds), `AGENTS.md` (claims and evidence).
5. Run `uv run pytest -q tests/unit/test_threshold_prefix.py` (10 passed on 2026-11-18).

## State
- [VERIFIED] Same-model planner contrasts already exist, paired, on Fast-dLLM v2 7B, batch 16: PARD τ = 0.9 vs threshold τ = 0.9 (MGSM es +11.5 pp [3.5, 19.5], en +10.5 [5.0, 16.0]); top-k k = 1, 2, 4, 8; E3b arms at k = 2; one-per-word / random-paced at k = 4, 8 — `checkpoint-3/tables/pard_vs_threshold.md`, report.
- [VERIFIED] Per-item rows (`items.csv`) exist on this laptop (gitignored) and in the HF dataset `CiroVil/dllm-planners-experiment-1` (README section "Datos crudos del experimento 1").
- [VERIFIED] `threshold-prefix` reveals the contiguous left run with conf > τ (strict); if empty, the leftmost masked position. [INFERENCE] τ = 1.0 then reveals one token per step, leftmost first, but the model still sees masked positions to its right inside the block: not the same as AR decoding. Verify in code and in the Fast-dLLM v2 paper (literature/pdfs/2509.26328-fast-dllm-v2.pdf).
- [SECONDARY] From the issue, unverified: Fast-dLLM v2 = Qwen2.5-Instruct fine-tuned on LLaMA-Nemotron data; the paper's matched AR control is not published.
- Untested: any τ = 1.0 run; whether `bench.py plan` accepts τ = 1.0 for `threshold-prefix`; that "left to right, one token" is a clean "no planner" reference; cross-VM token identity (checkpoint 1 vs 2–3 ran on two VMs).

## Decisions and dead ends
- None decided for this experiment. Prior context: the comparison experiment (checkpoints 0–3) is finished; PARD is its best Fast-dLLM v2 rule (report).

## Next steps
1. Write down what "effect of the planner" and "model vs planner" mean as estimands (e.g. planner effect at fixed weights; planner × language interaction; share of the Spanish gap vs an AR reference). Check whether the existing paired contrasts already reject "no planner effect".
2. Evaluate #27's design (reference, comparison, predictions) and at least one alternative; say what each can and cannot attribute.
3. Pick the minimal set of new cells, if any; power from existing per-item variance; cost from `checkpoint-1/COST.md` (k = 1 timings) — L4 GPU only on the VMs, never on this laptop.
4. Write the note, then show me the design and the draft reply before anything else.

## Constraints
- Follow `AGENTS.md`. No GPU jobs and no edits to `specs/comparison_experiment/worker/` without my approval. No ADR unless I agree.
- Ask me before: launching anything on a VM, posting on GitHub, changing the plan of record.
````
