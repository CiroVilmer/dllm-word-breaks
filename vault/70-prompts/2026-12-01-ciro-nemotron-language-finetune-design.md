---
type: prompt
status: consumed
created: 2026-12-01
updated: 2026-12-02
author: ciro
written_by: claude-code
tags: [prompt, nemotron, fine-tuning, closing-experiment, research, design]
stage: 2
log: "[[2026-12-01-ciro-nemotron-runs-and-reports]]"
consumed_by: "[[2026-12-02-ciro-nemotron-finetune-design]]"
related: ["[[2026-12-01-training-data-nemotron-fastdllm]]", "[[2026-11-29-nemotron-checkpoint2-report]]", "[[2026-11-28-nemotron-checkpoint1-report]]", "[[nemotron-labs-diffusion-3b]]", "[[nemotron-labs-diffusion-paper]]", "[[2026-11-26-nemotron-language-curve-design]]"]
---

# 2026-12-01 Nemotron: investigar y diseñar el experimento de cierre (fine-tuning por idioma)

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

With Ciro, research in depth and design the experiment that will likely close the project: **fine-tuning Nemotron-Labs-Diffusion-3B (NLD-3B) to improve its diffusion decoding in one particular language**.

Ciro will open by sharing a proposal from the course professor. **Evaluate that proposal critically first**, before any broad research:
- feasibility on our hardware and budget;
- whether our measurements can detect the effect;
- fit with what we already measured;
- risks.

Then research, brainstorm with Ciro, and end with a written design for his approval. This is a research and design session: no training runs, no GPU jobs. Talk to Ciro in Spanish.

### Current state (2026-12-01)

**Experiment 1** (Fast-dLLM v2 7B, es/en, checkpoints 0-4) is finished, on `main`.
- The Spanish deficit is already present at one token per step, and no planner closes it (L2R ≈ PARD).
- Fixed parallelism (top-k) widens it and breaks words.

**Experiment 2** (NLD-3B, `main` at `f58bd61`) is finished: worker runs of 2026-11-28/29 on the GCP L4 `fs-l4`.
- Reports:
  - `reports/experiment_2_nemotron/checkpoint_1/nemotron-checkpoint-1.pdf`, note [[2026-11-28-nemotron-checkpoint1-report]];
  - `reports/experiment_2_nemotron/checkpoint_2/nemotron-checkpoint-2.pdf`, note [[2026-11-29-nemotron-checkpoint2-report]].
- Key numbers (measured, not reviewed by a human; MGSM scored with the `final_answer` extractor, which is not validated):
  - **MGSM es / en:** NLD-3B AR 86.0 / 90.5, L2R 86.5 / 89.5, PARD 85.5 / 89.5. Fast-dLLM v2 L2R is 67.0 / 85.5 and Qwen2.5-7B AR 81.0 / 89.5.
  - **Diffusion vs AR on the same weights:** they differ by at most about 1 pp in es and en.
  - **k = 4** keeps 82 % (es) and 89 % (en) of L2R's score.
  - **The language curve** (MGSM, AR / PARD):
    - de, es, fr, ja, zh: 69.5-86;
    - ru, th: 73-82;
    - bn 42 / 39, sw 10.5 / 11.5, te 2.5 / 3.0.

    In every language PARD − AR stays between −3 and +6 pp.
  - **Diffusion speed** (PARD tokens per forward): 1.9-2.5 in most languages, but bn 1.51 and te 1.13.
  - **Telugu:** outputs stop on their own after about 20 tokens; over half have no answer. The cause is not investigated.
  - **Swahili:** 55-62 % of outputs hit the 512-token cap, with heavy repetition.
- **Implication for this design** (a hypothesis to discuss with Ciro, not a decision):
  - in this model, diffusion decoding costs almost nothing in quality relative to its own AR mode, in any language;
  - so "improving diffusion in a language" needs a precise target metric. Options include:
    - the language's overall score (AR and diffusion are both low in bn, sw and te);
    - diffusion parallelism or speed (tokens per forward in bn and te);
    - quality under aggressive parallelism (k = 4);
    - word integrity.

**NLD's own training** ([[2026-12-01-training-data-nemotron-fastdllm]]):
- Recipe: Ministral 3 base → 1T tokens of pure AR continued pretraining → 300B tokens of joint AR + diffusion loss (α = 0.3) → 45B SFT with the joint loss. Data from Nemotron Nano 2 (pretraining) and Nemotron 3 Super (SFT).
- Data mixture:
  - the multilingual share is 4.4-5.0 % in Nano 2's mixtures;
  - its 15 languages include es, ru and th, but not bn, sw or te;
  - which mixture NLD used is not published.
- The paper's ablation (8B): keeping the AR loss is the largest single gain for diffusion quality (+7.48), and the two-stage schedule adds +5.74 [source: 2607.05722 §2.3, Table 1].
- The project's data tiers match how many sources declare each language:
  - tier 2: Ministral card, Nano 2 and Super SFT;
  - tier 1: Nano 2 only;
  - tier 0: none.

**Tooling seen** (from a GitHub code search on 2026-12-01, not read in detail; verify before relying on it):
- Megatron-Bridge has an NLD recipe: `NVIDIA-NeMo/Megatron-Bridge`, `examples/models/nemotron_labs_diffusion/`, with `ar_to_dlm.py`, `continuous_pretraining.py` and a README. Its data path is a placeholder.
- NeMo AutoModel documents full and LoRA fine-tuning recipes for NLD-8B-Base.
- axolotl's `diffusion_lm` lists NLD 3B and 8B, with LoRA and QLoRA.
- unsloth has an absorbing-mask diffusion trainer that mentions NLD.

**Data candidates** (verify each):
- FineWeb-2: public, with per-language subsets.
- `nvidia/Nemotron-CC-v2` Translated-Diverse-QA: manual gating; access was granted on 2026-12-02 and the per-language census is in `reports/experiment_2_nemotron/training_data/` (see [[2026-12-01-training-data-nemotron-fastdllm]], «Conteo por idioma»).
- Translated GSM8K-style data.
- The open `nvidia/Nemotron-Pretraining-Dataset-sample`.

**Issues #27 and #30** (GitHub) hold earlier ideas:
- #27: a training control, i.e. AR vs diffusion adaptation with and without Spanish data;
- #30: a latency model of the Spanish speed gap.

### Branch and files

- Branch: `cv/docs-nemotron-finetune-design` from `main`. Run `git pull` first. The wrap-up branch `cv/docs-nemotron-runs-wrapup` may still be unmerged; it holds only vault notes.
- To write:
  - an investigation note `vault/10-research/investigations/2026-12-0X-nemotron-language-finetune.md`, before any code (research-first);
  - paper notes in `vault/10-research/papers/`.
- Reusable measurement:
  - specs `configs/experiments/nemo-a-*.yaml` and `nemo-b-mgsm11.yaml`;
  - `scripts/nemotron_report.py`;
  - `reports/experiment_2_nemotron/checkpoint_2/extras.py` (output lengths);
  - `reports/experiment_2_nemotron/checkpoint_1/flores_extract.py` (FLORES+ translation extractor).

### Done so far

- Both Nemotron experiments are run, reported and merged.
- The training-data research for NLD and Fast-dLLM v2 is done.
- Ciro's earlier options for the project's final step were a faster planner or fine-tuning Fast-dLLM v2, both proposed before Nemotron. In the previous session, Claude Code suggested Fast-dLLM v2 on the 9 MGSM languages plus a cost-per-word analysis as a cheap closing step. Ciro is now leaning towards fine-tuning NLD-3B for one language.

### Next steps

1. Read Ciro's paste of the professor's proposal. Evaluate it, covering at least:
   - which language and why;
   - what metric "improve diffusion" means and whether our harness measures it;
   - data available for that language;
   - full fine-tuning vs LoRA on a 3B with ~24 GB (L4 or the shared 4090), and the expected cost in GPU-hours;
   - which control separates "more data in language X" from "diffusion-specific training", e.g. AR-only loss vs the joint loss on the same data;
   - risks such as catastrophic forgetting in other languages, and whether the current tooling handles NLD.
2. Research with sources, using the `research-first` skill and the `paper-researcher` subagent for papers. Look for:
   - multilingual or low-resource continued pretraining and fine-tuning of diffusion LMs;
   - language adaptation with LoRA;
   - the NLD fine-tuning recipes;
   - data for the candidate languages.
3. Brainstorm the design with Ciro, offering options with trade-offs, and write the design note (in the style of [[2026-11-26-nemotron-language-curve-design]]) with predictions written before running.
4. At the end, run `session-wrapup`.

### Constraints

- Follow `AGENTS.md`. No AI co-author trailers. Label every claim measured / sourced / hypothesis. Do not edit accepted ADRs or other people's conclusions.
- The project so far was inference only (`vault/50-maps/project-overview.md`: «Solo inferencia, sin entrenamiento»). Training is a scope change: flag it, and propose an ADR only if Ciro agrees it is team-wide.
- Compute:
  - the shared RTX 4090 (24 GB), and the GCP L4 `fs-l4` on Franco's project and credits, whose remaining balance is unknown: ask;
  - no GPU jobs and no downloads over 2 GB without asking;
  - one GPU job per VM.
- Credentials: never put tokens in files or messages. The HF token lives in `.env`.

### Read first

- Vault notes:
  - [[2026-12-01-training-data-nemotron-fastdllm]];
  - [[nemotron-labs-diffusion-paper]];
  - [[nemotron-labs-diffusion-3b]];
  - [[2026-11-29-nemotron-checkpoint2-report]];
  - [[2026-11-28-nemotron-checkpoint1-report]];
  - [[2026-11-26-nemotron-language-curve-design]];
  - [[fast-dllm-v2-paper]];
  - [[open-questions]], section "Experimento Nemotron, checkpoints 1 y 2".
- The two PDFs in `reports/nemotron_checkpoint_{1,2}/` and `paper/outline.md`.
- Origin session log: [[2026-12-01-ciro-nemotron-runs-and-reports]].

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
