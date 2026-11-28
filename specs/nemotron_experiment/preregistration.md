# Experiment 2: Nemotron-Labs-Diffusion-3B, Spanish and English control (A) and per-language MGSM curve (B)

**Status: frozen**, 2026-11-28 (the two open fields of section 7 filled with Ciro's decisions of 2026-11-28 after the smoke; text by Claude Code, Ciro reviews it before the first worker launch). Drafted 2026-11-27. Written by Claude Code from the design approved by Ciro on 2026-11-27 (version 4): `vault/10-research/investigations/2026-11-26-nemotron-language-curve-design.md` (Spanish). Every design decision below is the design's; this file translates it and adds only what section 12 lists as not reviewed. Implementation plan: `docs/plans/2026-11-27-nemotron-experiment.md`. Worker prompt: `specs/nemotron_experiment/worker/prompt.md`.

Labels follow `AGENTS.md`: [measured] by us, [sourced] from a paper section we read, [hypothesis] otherwise. Labels copied from the design keep the design's source; this file adds no new measurement.

## 1. Why this experiment

Experiment 1 (checkpoints 0 to 4, Fast-dLLM v2 7B, Spanish and English) left three results (design §1):
1. **Parallelism is the main cost and it hits Spanish harder.** From k = 1 to k = 4, MGSM keeps 20 % of its score in Spanish and 54 % in English; FLORES+ 68 % against 84 % [measured: checkpoint 1, table 11; ratios without intervals]. Word breaks rise by 7.75 per 100 words more in Spanish [measured: table 37; unvalidated metric].
2. **At the same k, the grouping moves word breaks, not the score** [measured: checkpoint 2].
3. **The Spanish deficit is the model's, not the planner's:** L2R ≈ PARD [measured: checkpoint 4].

Fast-dLLM v2 (7B) was adapted with about 1.31 B tokens [sourced: Fast-dLLM v2 paper, Appendix A.1: 2,500 steps x 524,288 tokens; the abstract says "about 1B", an inconsistency of the paper; note `vault/10-research/models/fast-dllm-v2.md`], on data that are almost all English [measured: our sample of 1,600 records of the post-training dataset, `vault/10-research/papers/fast-dllm-v2-paper.md`; the paper does not state the data language] and with the diffusion loss only [reported by the design, not re-checked here]. Nemotron-Labs-Diffusion starts from a stronger base (Ministral 3) with another recipe [sourced: 2607.05722 §2, §5, as cited in the design]: about 345 B tokens with the diffusion loss while keeping the AR loss, sources that include Spanish, and an AR mode over the same weights.

**Questions** (decided: Ciro):
- how a newer diffusion model trained on more data behaves in Spanish;
- whether the Spanish fragility seen in Fast-dLLM v2 (in score, parallelism and word breaks) appears there too;
- on the per-language curve, the observational version of the professor's "rough count": how scores change with how much of each language the model saw.

**Non-goals:** training; a scaling law; new planners; fixing the checkpoint 4 scorer; Nemotron 8B and 14B; FLORES+ on the curve; IFEval (dropped, Ciro, 2026-11-27); Fast-dLLM v2 and Qwen on the curve.

**Anti-goals:** claiming that data volume causes a score from observational data; comparing scores across different pipelines; treating the data tiers as token counts; running before the extractor, the benchmarks and the predictions are fixed; using padding before the smoke's padding tests pass (design §6, E2).

## 2. Model and the same-weights AR anchor

- **Model:** Nemotron-Labs-Diffusion-3B, `nvidia/Nemotron-Labs-Diffusion-3B` @ `0d51902da1f8869f83413ce642fab402fa5641e0`, bf16, registry keys `nemotron-labs-diffusion-3b` (block diffusion) and `nemotron-labs-diffusion-3b-ar` (the same weights decoded causally).
- **Decoding of the diffusion key:** blocks of 32 starting right after the prompt; the first position of each block is the argmax of the causal pass over the prompt or the previous committed block (the commit forward); the planner sees the whole block. NFE is counted in the loop: prefill + decode + commit.
- **What the AR anchor isolates.** AR mode vs diffusion of Nemotron changes only the way of decoding: same weights, `ar_generate` uses causal attention, KV cache, one token per forward and the same output head [sourced: modeling L534-623, L575, as cited in the design]. Stage 2 (300 B) and SFT (45 B) compute both losses in the same forward, L = L_AR + 0.3·L_diff [sourced: 2607.05722 §2.1-2.2, Eq. 3; §5.1-5.2, as cited in the design]. Qwen vs Fast-dLLM v2 mixed three things: the diffusion objective, the fine-tuning data and the decoding.
- **What it does not isolate.** What the conversion did to the Ministral 3 base (Ministral3-3B-Instruct has another post-training, so it is not paired either). Nor is it a "pure" AR: in the 8B instruct model, training with the diffusion loss moved the AR mode (mean +0.43, IFEval −3.01) [sourced: 2607.05722 Table 3, as cited in the design], and the AR loss weighs more (1 against 0.3).
- **Consequence for the tables:** the Qwen → Fast-dLLM v2 gap and the Nemotron AR → diffusion gap measure different things. In figures they sit side by side; in derived tables they carry different names ("AR → diffusion, same weights" and "Qwen → Fast-dLLM v2").

## 3. Decoders and cells

All diffusion decoders are `co-reveal`, greedy, seed 0, `max_new_tokens` 512 on MGSM and 128 on FLORES+ (the experiment 1 value), finished rows `keep`.

| Decoder | Rule | What it answers | Fast-dLLM v2 cell already measured |
|---|---|---|---|
| AR mode | `nemotron-labs-diffusion-3b-ar`, one token per forward | The anchor on the same weights (section 2) | Qwen2.5-7B AR (checkpoint 3), another kind of anchor |
| L2R | `threshold-prefix` τ = 1.0 | Diffusion without parallelism against AR mode | L2R (checkpoint 4) |
| PARD | `threshold-prefix` τ = 0.9 | Fast-dLLM v2's best planner: score and adaptive speed in Spanish vs English | PARD (checkpoints 3 and 4) |
| top-k k = 2 | `topk` k = 2 | Intermediate fixed parallelism; comparable with checkpoint 2's arms | k = 2 (checkpoint 1) |
| top-k k = 4 | `topk` k = 4 | Does aggressive parallelism hit Spanish harder? | k = 4 (checkpoint 1) |

- **No k = 1** (decided: Ciro: redundant with L2R). Table 37 (k = 1 → k = 4) is not replicated exactly; the equivalent contrast is L2R → k = 4, which Fast-dLLM v2 also has (L2R of checkpoint 4 and k = 4 of checkpoint 1, on another VM; token identity across VMs is not measured). L2R and top-k also differ in order (left to right vs confidence).
- **Window difference:** Nemotron's k picks among the 31 free positions of the block, Fast-dLLM v2's among the 8 of its sub-block. Same tokens per step, another window.
- **Nothing new runs on Fast-dLLM v2 or Qwen:** their cells already exist on the same items and appear only as references.

**Experiment A** (worker checkpoint 1): the five decoders × {es, en} × {MGSM, FLORES+}, on the same items as experiment 1:
- MGSM, native CoT 0-shot, `datasets/mgsm-cot-0shot-v1-main.jsonl`: 200 pairs;
- FLORES+ devtest, `datasets/gated/flores-plus-devtest-v1-main.jsonl`: 962 pairs (en→es is the Spanish condition, es→en the English one).
- Specs: `configs/experiments/nemo-a-mgsm.yaml`, `configs/experiments/nemo-a-flores.yaml`.

**Experiment B** (worker checkpoint 2): MGSM only, `datasets/mgsm11-cot-0shot-v1-main.jsonl`, the same 200 problems in every language with the native CoT prompt (`mgsm_native_cot_<lang>`).
- Core: AR mode and PARD τ = 0.9 on the 9 new languages (bn, de, fr, ja, ru, sw, te, th, zh), selected from the 11-language file by the spec key `langs`. Spanish and English come from experiment A. Spec: `configs/experiments/nemo-b-mgsm11.yaml`.
- Conditional: L2R on the same 9 languages, `configs/experiments/nemo-b-mgsm11-l2r.yaml`, only under the condition of section 5.
- **Why PARD and not L2R in the core** (design §5, a proposal by Claude Code that Ciro accepted): it is the real operating point; it is the only decoder whose speed changes by language; word breaks come from revealing pieces together, and L2R reveals one at a time.
- **x axis: data tiers** in NVIDIA's sources after Ministral 3: tier 2 = de, es, fr, ja, zh; tier 1 = ru, th; tier 0 = bn, sw, te; English as reference. Tiers are not token counts.

## 4. Metrics

Per cell and language, raw, each with a 95% interval:
- **Score:** MGSM exact match with the extractor of section 7; FLORES+ corpus chrF++ (outputs stripped of leading whitespace, then cut at the first newline: OD-74).
- **Word breaks per 100 words:** `broken_words@2`, non_word + splice, Zipf τ 1.5 primary and 2.0 as sensitivity; duplicates reported apart as repetition. Languages: es and en (as in experiment 1) and, in B, de, fr, ru, bn, sw and te (8 of 11). ja, zh and th have no spaces between words, so there is no word-break value for them: the scorer skips their items (null word-break columns, the skipped count is reported), and the other languages of the same spec are scored. Every extension is unvalidated, like Spanish, which waits for table 36's labels. Known weaknesses: sw and te use Hunspell only, bn wordfreq only (`metrics/broken_words_v2.py` docstring).
- **Speed:** tokens per forward, forwards per word, NFE (prefill + decode + commit, counted in the loop).
  - Forwards per word counts (decode + commit) forwards over the output words, and only where that word count is valid: `\p{L}+` words in es, en, de, fr, ru and sw; in bn and te the `broken_words@2` word (a letter run with its combining marks, because `\p{L}+` splits those words at every vowel sign: a 3-word te phrase reads as 11 and a 4-word bn phrase as 6 [measured: 2026-11-28, toy strings of `tests/unit/test_items_rows.py`]); absent (empty, with the reason in the table's `note`) in ja, th and zh, which have no whitespace word boundaries. The es and en values are those of experiment 1's definition.
- **Length cuts:** outputs that hit the token cap.
- **B only:** the token cost of each language's MGSM question relative to English, per tokenizer (`scripts/token_cost.py`). Tokens per word is not used because it is undefined in ja, zh and th.

**Intervals.** Per-cell scores: percentile bootstrap over the cell's items. Paired contrasts (table T6): paired bootstrap over items, 10,000 resamples, seed 0; the Spanish and English versions of an item are resampled together.

**Outputs** (design §7): tables T1 (scores), T2 (speed), T3 (word breaks), T4 (length cuts), T5 (token cost), T6 (the only table with differences: paired per-item differences with CI95, decoder minus anchor, in three families named apart: "AR → diffusion, same weights (Nemotron)", "L2R → diffusion decoder, same weights (Nemotron)" and "Qwen → Fast-dLLM v2 (different weights)"). All six tables come from `scripts/nemotron_report.py`: the worker runs it with `--no-figures` after each checkpoint (Nemotron items only, so the Qwen family is empty there); the humans render figures A1-A3 and B1-B3 and the full T6 with the experiment 1 reference items. The T1 intervals of record are the tool's (percentile bootstrap over pairs, seed 0); `scripts/table37.py scores` intervals are a cross-check with another RNG stream, so their bounds differ slightly.

## 5. The L2R condition for experiment B (decision rule, fixed now)

L2R runs in experiment B **only if** experiment A shows, in Nemotron, that PARD departs from L2R in Spanish **or** in English on MGSM: the paired 95% interval of the score difference PARD − L2R (MGSM, 200 items, per language, paired bootstrap of section 4) excludes 0. The statistic is the row of table T6 in the family "L2R → diffusion decoder, same weights (Nemotron)" with decoder `PARD t=0.9`, benchmark `mgsm`, per language (value, `ci_lo`, `ci_hi`; decoder minus anchor, so PARD − L2R), written by `scripts/nemotron_report.py` to `T6_paired_differences.csv`. If neither interval excludes 0, PARD ≈ L2R, as in Fast-dLLM v2, and PARD stands for the quality of diffusion in this model.

**Who applies it.** The humans, after checkpoint 1 and before approving checkpoint 2. They write `results/nemotron/checkpoint-1/L2R_DECISION.md` with the two differences, their intervals and exactly one line `l2r: run` or `l2r: skip`. The worker cannot write that file (settings deny rule), and `run.sh` refuses checkpoint 2 while it is missing or older than checkpoint 1's last launch or job.

## 6. Predictions, written before running

All are [hypothesis], on raw scores; the contrasts are read in T6. They are frozen with this file, before experiment A.

- **P1.** In Nemotron 3B, AR mode and L2R are within 3 pp of each other, in Spanish and in English, on MGSM.
- **P2.** In Nemotron 3B, k = 4 loses against L2R in both languages, and the Spanish loss is not larger than the English one. In Fast-dLLM v2 it was (MGSM, L2R → k = 4: 64.5 → 12.0 in Spanish and 83.0 → 41.5 in English [measured: checkpoints 1 and 4, another VM]).
- **P3.** In Nemotron, Spanish word breaks at k = 4 are below those of Fast-dLLM v2 at k = 4: its tokenizer splits Spanish less (20 % of words in several tokens against 33 % [measured: fertility smoke 2026-11-25]).
- **P4.** On the curve, Nemotron's PARD is further from its AR mode in tier 0 (bn, sw, te) than in tier 2 (de, es, fr, ja, zh).
- **P5.** Nemotron's PARD tokens per forward fall as the language's token cost rises.

T6 reports decoder minus anchor, so P1's AR − L2R is minus the `L2R` row of the AR family, and P2's L2R − k = 4 is minus the `k=4` row of the L2R family. The paired (es loss − en loss) interval of P2 is not computed by `scripts/nemotron_report.py` (open question, section 11).

How each prediction is scored against T6 (point estimate or interval, and for P4 and P5 the pooling across languages) is not fixed by the design. A proposal, not reviewed by a human (section 12): P1 holds if both paired AR − L2R intervals lie inside (−3, +3) pp; P2 holds if both L2R − k = 4 intervals lie above 0 and the paired interval of (es loss − en loss) does not lie entirely above 0; P3 compares the two models' Spanish k = 4 rates with their intervals (unpaired: different models); P4 compares the mean |PARD − AR| of tier 0 with that of tier 2; P5 is read from figure B3 as a Spearman correlation over the 11 languages, descriptive.

## 7. Settings fixed before the run

| Field | Value | Source |
|---|---|---|
| Model and revision | `nemotron-labs-diffusion-3b` / `-ar` @ `0d51902d…`, bf16 | `configs/models.yaml` |
| Decoders | section 3 | design §3, §5 |
| Datasets and items | section 3 | design §3, §5 |
| `max_new_tokens` | MGSM and mgsm11 512; FLORES+ 128, the experiment 1 value (`cp1-main-flores.yaml`, `cp3-ar-flores.yaml`, `cp4-dllm-flores.yaml`), so the Fast-dLLM v2 and Qwen reference cells are comparable | plan, Global Constraints; lead ruling, Task 11b; specs |
| Seed, sampling | seed 0, greedy, trace top-K 5 | plan, Global Constraints |
| MGSM extractor | **`final_answer`** of `scoring/extractors.py` (decided: Ciro, 2026-11-28), primary MGSM score of T1 and T6 for Nemotron and for the re-scored reference cells; lm-eval `flexible-extract` (`quality_primary`) is reported as a secondary column. Not yet validated against human labels (validation before the results feed the paper). History: the default was the official lm-eval 0.4.13 `flexible-extract` scorer (`quality_primary`), for compatibility with experiment 1 (decided: Ciro: prefer compatibility with the checkpoints). It was to be confirmed or replaced after the human labelling of the extractor-evaluation sheet (`scripts/extractor_eval.py score`, design §6, E1). **Smoke finding (Claude Code, 2026-11-28, not reviewed by a human):** `flexible-extract` takes the last regex match, which is `$$` for the 95-100 % of Nemotron English and 66-78 % of Spanish MGSM outputs that end in LaTeX display math; it scores Nemotron MGSM at 0.05-0.37 where the Task 9 lenient and final-answer extractors give 0.79-0.92 [measured: vault/30-experiments/2026-11-28-nemotron-smoke.md §4]. The default is therefore not usable as is for Nemotron; the extractor needs a human decision before experiment A, ideally after labelling Nemotron outputs too. | design §6, E1; plan Task 9 |
| Batching mode and B | **`padded`, B = 32 for every cell, diffusion and AR** (decided: Ciro, 2026-11-28, from the smoke). Options were `padded` (left padding) or `length-bucketed` (the spec key `batching`), and the batch size of the diffusion and AR cells, from the smoke (`results/nemotron/smoke/report.md`, design §6, E2). Rule: if the artificial-padding test fails, or padded is worse than bucketed in token identity against B = 1, use length buckets. **Proposal from the smoke (Claude Code, 2026-11-28; Ciro decides):** `padded`, B = 32 for every cell (diffusion and AR): the fp32 padding check passes and padded identity >= the unpadded control's at B = 32 in both modes; PARD costs the same at B = 16 and 32, AR is cheaper at 32 [measured: results/nemotron/smoke/report.md; vault/30-experiments/2026-11-28-nemotron-smoke.md]. | design §6, E2; plan Task 10 |
| Hour estimate | The `bench.py plan` fallback estimate of each spec (section 9), to be replaced by the smoke's measured seconds per sample at B. The design's range is 2.7–6.8 L4-hours in total [hypothesis: design §11]. Recomputed from the smoke's measured seconds per sample at B = 32 (MGSM: PARD 2.43, AR 1.67): about 2-3 L4-hours for A and 2.5-3.5 for B [hypothesis: L2R, k = 2, k = 4 and the 9 languages not timed]. | plan Task 11; section 9 |

## 8. Execution

- The smoke (design §6, E2) runs outside the worker, by an agent on the VM with Ciro's OK; a human approves it (`results/nemotron/smoke/HUMAN_APPROVED`).
- Then the worker (`WORKER_EXPERIMENT=nemotron bash specs/comparison_experiment/worker/run.sh`): checkpoint 1 = experiment A, human approval and `L2R_DECISION.md`, then checkpoint 2 = experiment B. Results under `results/nemotron/checkpoint-<N>/`; the bench writes `results/nemo-*/`.
- All runs on L4 VMs. Ask before downloading the 3B weights (7.76 GB) and before each GPU job (the worker's launch is that approval).

## 9. Cost

The design estimates 2.7–6.8 L4-hours in total [hypothesis: design §11, from Fast-dLLM v2 7B seconds per sample at B = 16 with a factor of 0.3–1 for the 3B]: E2 about 1; A 0.8–2.7; B 0.9–3.1; conditional L2R +0.7–2.4. The smoke measures the real seconds per sample, and the projection is redone before A and B.

**`bench.py plan` estimates** (recorded 2026-11-28, Task 11b, on the specs as written: provisional batch 32, `padded`). They come from the bench's fallback constants (`bench/plan.py` `FALLBACK_S_PER_SAMPLE`): placeholder seconds per sample from the design note §11 (Fast-dLLM v2 7B at B = 16 times 0.6 for the 3B; AR mode about 2 s per MGSM sample), scaled by each cell's token cap (divided by k for top-k). They do not depend on the spec's batch size or on the language [hypothesis: placeholders, not measured on Nemotron]. The smoke's measured seconds per sample replace them.

| Spec | Cells | Samples | Fallback estimate (L4-hours) |
|---|---|---|---|
| `nemo-a-mgsm.yaml` | 5 (AR, L2R, PARD, k = 4, k = 2) | 2,000 (400 per cell) | 0.90 |
| `nemo-a-flores.yaml` | 5 (same order) | 9,620 (1,924 per cell) | 1.08 |
| `nemo-b-mgsm11.yaml` | 2 (AR, PARD) | 3,600 (1,800 per cell: 200 × 9 languages) | 2.11 |
| `nemo-b-mgsm11-l2r.yaml` (conditional) | 1 (L2R) | 1,800 | 1.11 |
| Total | 13 | 17,020 | 5.20 (4.09 without the conditional L2R) |

## 10. Limitations

- Observational curve: the tiers are coarse, ordinal and not token counts; any language difference may come from the prompt, the tokenizer or the task translation as much as from training data.
- One model size (3B), one seed, greedy decoding.
- The word-break metric is unvalidated in every language; in sw, te and bn the lexicon is weaker.
- The Fast-dLLM v2 reference cells come from other VMs and another batch size; token identity across VMs is not measured.

## 11. Open questions

- The scoring rule of each prediction (section 6) has no human decision yet.
- bn has no Hunspell dictionary: `bn_BD` does not load in spylls 0.1.7, so bn is scored with wordfreq only (`metrics/hunspell.py` docstring; the design's §5 table says the same). Section 4 follows the code.
- The paired difference-in-differences of P2 (es loss − en loss, items paired by `pair`) has no tool yet; the humans compute it from `items.csv` or a tool is added before checkpoint 1 is read.

## 12. Not reviewed by a human

- The English translation of the design in sections 1-6 and 9 (the Spanish design is the reference).
- The proposed scoring of P1-P5 in section 6.
- The `L2R_DECISION.md` procedure of section 5 (the file name, its format and the `run.sh` gate are Claude Code's, 2026-11-27).
- The wording of the two section 7 fields filled on 2026-11-28 (the decisions are Ciro's).
- The `bench.py plan` fallback hour estimates of section 9 (placeholders, not measurements).
- The third T6 family (each Nemotron diffusion decoder vs Nemotron L2R) as the section 5 L2R-gate statistic, and the sign convention of the paired differences in section 6 (added by Claude Code after the final review, 2026-11-28).
- The forwards-per-word scope by language in section 4 (bn and te with the broken_words@2 word rule; absent for ja, th and zh).
