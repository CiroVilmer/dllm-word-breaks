---
type: prompt
status: open
created: 2026-10-31
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [prompt, harness, flops, wall-clock, batching, sdar, nemotron]
stage: both
log: "[[2026-10-31-ciro-ar-baselines-literature-cost-metrics]]"
consumed_by: ""
related: ["[[2026-10-31-harness-cost-metrics-audit]]", "[[2026-10-31-dllm-candidates-for-harness]]", "[[2026-10-31-bilingual-benchmarks]]", "[[2026-10-27-ar-baselines-harness]]"]
---

# 2026-10-31 Métricas de costo en el harness y nuevos dLLMs

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Make the harness measure everything needed for a fair quality-vs-cost comparison of dLLMs against same-size AR baselines (GitHub issue #12): real wall clock for dLLMs, batch 1 and max batch, peak memory, analytic FLOPs and arithmetic intensity, overhead breakdown. Also add one or two new dLLMs: SDAR and/or Nemotron-Labs-Diffusion. **But first, verify with subagents, against the papers, that each item is worth adding.** Do not build anything the evidence does not justify.

### Current state

- **What the harness has:**
  - LLaDA-8B, Dream-7B, Fast-dLLM v2 and `qwen3-0.6b-mdlm`.
  - Four AR baselines: `qwen3-0.6b-ar`, `qwen2.5-1.5b-instruct-ar`, `qwen2.5-7b-instruct-ar` and `llama-3-8b-instruct-ar`.
  - NFE is counted inside the decode loop, and per-forward shapes and times go to `steps.jsonl`.
  - The AR side has a full speed protocol (`src/dllm_planners/speed/ar.py`, `scripts/speed_ar.py`).
- **What a read-only audit (2026-10-31, not human-reviewed) found missing:**
  - No valid dLLM wall clock: the trace loop syncs at every forward and builds records inside the timed region.
  - No batched dLLM decoding.
  - No shared timing protocol between AR and dLLM.
  - No token-count rule for full-canvas models.
  - No dLLM peak memory.
  - No FLOPs, bytes or arithmetic intensity.
  - Wall clock is not joined to quality in `results/`.
- **FLOP check (CPU, tiny random Llama):**
  - With eager attention, `torch.utils.flop_counter.FlopCounterMode` matches the analytic formula exactly.
  - With SDPA it misses attention FLOPs (ratio 0.749 at 512 tokens).
  - So analytic counting should be primary.
- **Paper summaries:** 7 study summaries of the key papers are in `literature/paper-summaries/` (agent-written and agent-reviewed, not human-reviewed).
- **Benchmarks:** the human accepted MGSM (native CoT), IFEval/IFEval_es, MMLU-ProX lite and FLORES+ en↔es. Native-language instructions are proposed, not confirmed.
- **Undecided (ask the human):**
  - The token-count rule. Proposal: primary axis seconds per answer; tokens/s at fixed length as a secondary diagnostic.
  - The AR reference. Proposal: primary is our loop in a timing mode, reference is HF `generate`, vLLM out of scope.
  - Which of SDAR and Nemotron to add.
  - Whether the speed protocol gets an ADR. The human said "not yet".

### Branch and files

- Start from `main` after `git pull`. Create `cv/feat-cost-metrics` or similar for code, and a separate branch per model adapter.
- Likely files (from the audit, re-check them):
  - `src/dllm_planners/decoding/loop.py`, `types.py`, `records.py`;
  - `src/dllm_planners/trace/sample.py`, `schema.py`, `manifest.py`;
  - new `src/dllm_planners/speed/cost.py`, `arch.py`, `protocol.py`;
  - new `scripts/speed_dllm.py`;
  - `src/dllm_planners/analysis/aggregate.py`, `report.py`;
  - `configs/models.yaml`, plus a new adapter in `src/dllm_planners/models/`.
- Trace schema and model registry changes are shared contracts: they go through a PR (regenerate OpenAPI with `scripts/export_openapi.py`).

### Done so far

- AR baselines merged (PR #15). GPU parity passed on Ciro's laptop for the two small AR models (2026-10-28).
- Literature folder, 7 reviewed paper summaries, and the three 2026-10-31 investigation notes listed under "Read first".

### Next steps

1. **Talk to the human before starting.** Confirm scope and order. They want to be consulted before each task starts.
2. **Research phase, subagent-driven and in parallel, read-only:**
   - **(a) Cost metrics.** For each metric or protocol item in the audit's checklist, have subagents confirm in the papers (`literature/pdfs/` and the summaries; cite section and page they actually read) whether it is needed for our question: planners in Spanish vs English, dLLM vs AR, quality vs real cost.
     - Classify every item: must-have for issue #12, nice-to-have, or not worth it.
     - Check whether reference implementations (NVlabs/Fast-dLLM, ML-GSAI/LLaDA, HKUNLP/Dream, ZHZisZZ/dllm, JetLM/SDAR) already measure it, so we can reuse their code.
     - Re-check the claim that FlopCounterMode undercounts SDPA, using current PyTorch docs.
   - **(b) Models.** Verify SDAR-8B-Chat and Nemotron-Labs-Diffusion-8B in detail. For each, check:
     - licence terms (read the NVIDIA licence);
     - whether Nemotron loads on `transformers==4.57.6` or needs a separate env;
     - whether SDAR's `flash_attn` import can be avoided;
     - whether per-step logits are exposed for our `Planner.select` seam;
     - mask, EOS and stop ids;
     - the AR pairing;
     - Spanish tokenizer fertility. This is a tokenizer-only check, no weights needed.
     - Recommend one or both, with reasons.
   - **(c) Synthesis.** Have a separate reviewer subagent check the synthesis against the sources. Use Sonnet at high effort if the human asks for it.
3. **Write the research note before coding** (`vault/10-research/investigations/YYYY-MM-DD-<slug>.md`, per `.claude/skills/research-first/SKILL.md`). Present the plan and the open decisions to the human, and wait for approval.
4. **Implement in stages, test-first,** each as a reviewed task. The audit's suggested order:
   - **A.** Analytic cost model (CPU only).
   - **B.** No-trace timing mode in the loop. Invariant: same tokens and NFE as trace mode.
   - **C.** Shared speed protocol and `scripts/speed_dllm.py`.
   - **D.** Batched dLLM decoding.
   - **E.** GPU cross-checks, human-run.
   - The model adapter(s) after or in parallel with A, on their own branch.
5. **Close each piece:** `uv run pytest` and `uv run ruff check .`, then update `ARCHITECTURE.md`, the runbook and the vault.

### Constraints

- Follow `AGENTS.md` (claims and evidence, research first). No AI co-author trailers. Do not edit accepted ADRs or other people's conclusions. Never create an ADR on your own.
- Ask before downloading any model over 2 GB (all candidate weights are) and before any GPU job. GPU tests are human-run.
- Do not read `.env`. Never commit weights, HF cache, `runs/` or secrets.
- Keep the main context small: delegate broad reading to subagents. Subagent `description`s start with the task verb (Research, Explore, Implement, Review, Fix). Do not set `model` unless the human asks; then use `[pin]`.
- A hook blocks subagents from writing summary or report files. They return text and you write the file.
- When the human says "ff a main", fast-forward `main` instead of opening a PR. Shared contracts still need the human's OK.
- Reply to the human in Spanish.

### Read first

- `AGENTS.md`, `ARCHITECTURE.md`, `vault/50-maps/open-questions.md`.
- The three investigations: `[[2026-10-31-harness-cost-metrics-audit]]`, `[[2026-10-31-dllm-candidates-for-harness]]`, `[[2026-10-31-bilingual-benchmarks]]`.
- `[[2026-10-27-ar-baselines-harness]]`, `[[runbook-ar-baselines]]`, `[[2026-10-17-compute-accounting]]`, `[[sdar]]`, `[[ADR-0008-model-set]]`.
- `literature/paper-summaries/README.md` and the Kim, Peng and Fayyaz summaries first.
- GitHub issue #12: `gh issue view 12 --comments`.
- Origin session log: `[[2026-10-31-ciro-ar-baselines-literature-cost-metrics]]`.

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
