---
type: prompt
status: consumed
created: 2026-11-28
updated: 2026-11-28
author: ciro
written_by: claude-code
tags: [prompt, nemotron, launch, extractor, smoke-approval, pr]
stage: 2
log: "[[2026-11-28-ciro-nemotron-smoke-run]]"
consumed_by: "[[2026-11-28-ciro-nemotron-smoke-run]]"
related: ["[[2026-11-28-nemotron-smoke]]", "[[2026-11-26-nemotron-language-curve-design]]", "[[nemotron-labs-diffusion-3b]]", "[[open-questions]]"]
---

# 2026-11-28 Nemotron: decisiones humanas antes de lanzar el experimento A

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Help Ciro take the human decisions that block experiment A (Nemotron-Labs-Diffusion-3B, es/en control), apply them to the frozen specs, prompt and preregistration, open the pull request, and leave the worker ready to launch. Do NOT launch the worker or any GPU job unless Ciro says so explicitly in this session.

### Current state (2026-11-28)

- Branch `cv/feat-nemotron-experiment`, pushed to origin (no PR yet). All plan tasks are implemented, reviewed per task, and the whole branch had a final review (two halves) plus a Codex cross-model review. Full suite at 7f9d244: 3694 passed, 0 failed; ruff clean.
- The GPU smoke ran on the L4 VM `fs-l4` (Franco's project; Ciro's billing account is closed). Results: `results/nemotron/smoke/report.md` (+ sections/, raw/), lead checks in `results/nemotron/smoke-lead-checks/`, write-up `vault/30-experiments/2026-11-28-nemotron-smoke.md`. Nothing is human-reviewed.
- Smoke proposal: batching `padded`, B = 32 for every cell. It is written as a proposal in the preregistration (§7, still TO-CONFIRM) and the design (§6 E2); the four specs carry provisional `batch: [32]` with a `HUMAN-FILL` comment line; the worker prompt has `HUMAN-FILL` fields; `results/nemotron/smoke/HUMAN_APPROVED` does not exist. The launcher refuses to start until all of these are filled.
- Key finding: the experiment 1 MGSM scorer (lm-eval `flexible-extract`) takes `$$` from Nemotron's closing LaTeX as the answer and scores 0.05-0.37 where the Task 9 extractors (`scoring/extractors.py`) give 0.79-0.92 (smoke §4, `results/nemotron/smoke-lead-checks/rescore_mgsm.txt`).

### Decisions Ciro must take (ask him; do not decide for him)

1. MGSM extractor for A and B (prompt `specs/nemotron_experiment/worker/prompt.md` "Scorers"/"Quality", preregistration §7). Options: keep flexible-extract (compatible with checkpoints, broken for Nemotron), the lenient or final-answer extractor of `scoring/extractors.py`, or flexible-extract plus a `$$`-aware fix. The blinded sheet `runs/extractor-eval/2026-11-27/` (Qwen + Fast-dLLM v2 only) is still unlabelled; consider exporting a Nemotron sheet from the smoke outputs too (`scripts/extractor_eval.py export` needs run dirs; the smoke stores outputs in `results/nemotron/smoke/raw/*.jsonl.gz`, so a small adapter or manual sheet may be needed).
2. FLORES+ budget: 128 new tokens (experiment 1 value) cut 48-68 % of en→es rows in the smoke (n = 50). Look at those outputs before deciding (preamble? repetition?).
3. Batching: approve `padded`, B = 32 (or change it), then remove the HUMAN-FILL line from each `configs/experiments/nemo-*.yaml` (and set `batching:` only if not padded), fill the prompt's batching fields, resolve preregistration §7 TO-CONFIRM, and Ciro writes `results/nemotron/smoke/HUMAN_APPROVED` himself.
4. Caps in L4-hours per checkpoint (prompt HUMAN-FILL; proposed 6 and 8). The smoke-based estimate is 2-3 h for A and 2.5-3.5 h for B [hypothesis].
5. Two points Codex raised that the lead left for Ciro (see the log): (a) the padding criterion in fp32 vs an explicit bf16 criterion; (b) `specs/comparison_experiment/worker/job.sh` GPU reservation ends before the job and does not see another checkout's results on the same VM (matters only with jobs from two checkouts; the VM has an extra worktree `~/dllm-nemotron` and `~/dllm-t10` from the smoke — remove them or never run jobs from them concurrently).
6. Optional, needs Ciro's OK (download > 2 GB): GPU AR parity for the `ARAdapter` refactor (`tests/gpu/test_parity_ar_gpu.py` needs Qwen 0.6B/1.5B on the VM).

### Then

- Run the CPU check deferred to before checkpoint 2: `bench.py score --metric broken_words@2` / `aggregate` / `rows` on a synthetic or stub run of `nemo-b-mgsm11.yaml` (9 languages, no es/en) and `scripts/nemotron_report.py --no-figures` on it.
- `uv run pytest` and `uv run ruff check .` once; then open the PR (the registry contract change needs one human review; no AI attribution in the PR body).
- On the VM, the worker launches from one checkout only: bring `~/dllm-planners` to the merged branch by git bundle (no git credentials on the VM; see `vault/55-runbooks/runbook-gcp-l4.md`), with Ciro's OK.

### Constraints

- AGENTS.md rules: label claims, no AI co-author trailers, ask before GPU jobs or downloads > 2 GB, never write `HUMAN_APPROVED` or `L2R_DECISION.md`, never edit an accepted ADR.
- Experiment 1 behaviour must not change (Fast-dLLM v2, Qwen AR, es/en word breaks, dataset hashes, cell ids — `tests/integration/test_committed_cell_ids.py` guards the ids).
- One GPU job per VM; set `--max-run-duration` before starting `fs-l4` and stop it when done.

### Read first

`vault/30-experiments/2026-11-28-nemotron-smoke.md`, `vault/60-logs/2026-11-28-ciro-nemotron-smoke-run.md`, `specs/nemotron_experiment/worker/prompt.md`, `specs/nemotron_experiment/preregistration.md`, `vault/10-research/investigations/2026-11-26-nemotron-language-curve-design.md` (§6), `vault/50-maps/open-questions.md` (section "Experimento Nemotron").
