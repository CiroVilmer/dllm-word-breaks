# ft-es: Spanish LoRA fine-tune of Nemotron-Labs-Diffusion-3B, standard loss (M1) against PARD-aligned loss (M2)

**Status: draft, not frozen.** Written by Claude Code on 2026-12-03 (plan `docs/plans/2026-12-02-nemotron-spanish-finetune.md`, Task 11) from the design approved by Ciro on 2026-12-01, with the Codex-review decisions closed on 2026-12-02: `vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-design.md` (Spanish; it is the reference wherever this translation differs). **Nothing in this file has been reviewed by a human yet.** It is frozen when Ciro and Juan have written their predictions (section 7) before S3 starts, and the fingerprints (section 2) are filled after S3; the worker launch (`WORKER_EXPERIMENT=ft-es`) refuses while a placeholder is left here (the 8 fingerprint cells of section 2 and the 2 prediction lines of section 7). Worker prompt: `specs/ft_es_experiment/worker/prompt.md`.

Labels follow `AGENTS.md`: [measured] by us, [sourced] from a paper section, [hypothesis] otherwise. Labels copied from the design keep the design's source ("[sourced via subagent]" must be rechecked before the paper); this file adds no new measurement.

## 1. Why this experiment

What we measured on Nemotron-Labs-Diffusion-3B (NLD-3B), MGSM, 200 items per language, L4 [measured: checkpoints 1 and 2 of the Nemotron experiment, not reviewed by a human]:
- diffusion scores almost like the AR mode over the same weights: Spanish PARD 85.5, AR 86.0; English 89.5 and 90.5;
- the Spanish speed gap is small in tokens per forward and large in forwards per word: PARD τ = 0.9 tokens per forward 2.29 [2.23, 2.35] in Spanish against 2.43 [2.37, 2.49] in English; forwards per word 1.32 against 1.01. Most of the difference comes from Spanish words splitting into more tokens.

**The idea** (Ciro and Juan): train the dLLM for one planner in one language, so that it gains confidence in that language and improves its speed and quality.

**Decided** (Ciro, 2026-12-01): Spanish only; self-distillation from the AR mode; two arms, standard loss against PARD-aligned loss, no English arms; the adapter on only in diffusion mode; each model's results side by side with a difference column, never "effect = X − Y".

**Anti-goals** (design §2): claiming the improvement is PARD-specific (no other planner is measured); claiming it is Spanish-specific (no English arm; E3 only says whether English changes); changing the AR mode; training on MGSM or FLORES+ items; choosing hyperparameters by looking at MGSM or FLORES+; defining the experiment as a subtraction between arms.

## 2. Models and registry keys

- **M0:** NLD-3B, `nvidia/Nemotron-Labs-Diffusion-3B` @ `0d51902da1f8869f83413ce642fab402fa5641e0`, bf16, no adapter; registry key `nemotron-labs-diffusion-3b`.
- **M1** (standard loss) and **M2** (PARD-aligned loss): M0 plus a LoRA, the same in both arms: r = 32, α = 64, dropout 0, the 7 linears (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) of every layer; one seed (0) per arm. **The adapter is on only in the bidirectional forwards** (decided: Ciro): the prefill, the commit forward of each block and the AR mode use M0's weights. Training recipe and data: design §4-§5 and the plan's Global Constraints.
- **E7 checkpoints:** M1 and M2 at 25, 50 and 75 % of the training horizon (the trainer's `ckpt-p25`, `ckpt-p50`, `ckpt-p75`; the final model is `ckpt-p100`).
- **Registry** (`configs/models.yaml`): each key is `adapter_of: nemotron-labs-diffusion-3b` plus `adapter: {path, fingerprint, scope: bidirectional}`. The fingerprint is the sha256 over the `adapter_model.safetensors` bytes followed by the canonical JSON of `adapter_config.json` (`models/nemotron_lora.py` `adapter_fingerprint`); it enters the cell id, and `bench.py plan` and `run` recompute it from the files and refuse a mismatch. Until S3 the fingerprints are placeholders and `bench.py plan` refuses every adapter cell.

| Key | Path (trainer output) | Fingerprint (filled after S3, from the files on the L4) |
|---|---|---|
| `nemotron-labs-diffusion-3b-ft-m1` | `artifacts/ft-es/m1/ckpt-p100` | `fca0f00aa34cde3f4b9bdd596b851034f9a4ec5c2acccab5dfcbcb40403478c8` |
| `nemotron-labs-diffusion-3b-ft-m2` | `artifacts/ft-es/m2/ckpt-p100` | `c3ec7263f7ccf4d77bf43e7129cfaee2125803c0ddc6e54865e92bf61fe1bb85` |
| `nemotron-labs-diffusion-3b-ft-m1-p25` | `artifacts/ft-es/m1/ckpt-p25` | `18b56cedfdf2fe1e970cf90fa40f0fd2f072f779605de23599f8b996b8649ae2` |
| `nemotron-labs-diffusion-3b-ft-m1-p50` | `artifacts/ft-es/m1/ckpt-p50` | `3d62e20214870c4bf02dfe0113cd68f9e2156fb972da23e08573450e517f8a82` |
| `nemotron-labs-diffusion-3b-ft-m1-p75` | `artifacts/ft-es/m1/ckpt-p75` | `0f98c054bd8ddfa267e462d4fcc9c72ce1a6a95f220bcaf1d6034bda2a4ae3fe` |
| `nemotron-labs-diffusion-3b-ft-m2-p25` | `artifacts/ft-es/m2/ckpt-p25` | `f3dfd111dacc055c2a20adc1cfbf32a9c0686941eeaa2286ff677ebb96fe14f5` |
| `nemotron-labs-diffusion-3b-ft-m2-p50` | `artifacts/ft-es/m2/ckpt-p50` | `185a10b9e75100ec56c003189eead0860a60e8d5e7ce9ed536cea706ce421d2c` |
| `nemotron-labs-diffusion-3b-ft-m2-p75` | `artifacts/ft-es/m2/ckpt-p75` | `60868d01378bbc6b53318a877b9254977313752a6e49ea91c1f747d11255ba23` |

## 3. Cells (design §6.2)

Fixed conditions (design §6): GCP L4; bf16; greedy, seed 0; PARD = `threshold-prefix` × `co-reveal`, block 32, engine `batched`, B = 32, `padded`, finished rows `keep`; MGSM native CoT 0-shot, the same 200 main pairs as experiments 1 and 2, 512 new tokens, extractor `final_answer` (flexible-extract as a secondary column). **M0 is rerun in the same batch as M1 and M2**, and compared with its checkpoint-1 numbers of the Nemotron experiment as an approximate reproducibility check (that checkpoint batched es and en together).

**One Spanish population** (second Codex review): the bench sorts items by prompt length before cutting batches, so a changed population can give an item other neighbours and other padding. MGSM-es and MGSM-en are separate specs, and every Spanish MGSM cell (core, E7, D2, E2) uses the same dataset and `langs: [es]`: the same 200 item ids and the same B = 32 batch composition (checked on CPU by `tests/unit/test_ft_es_specs.py`).

| Part | Models | Benchmark | Decoder | Spec | Worker checkpoint |
|---|---|---|---|---|---|
| Core | M0, M1, M2 | MGSM-es (200) | PARD τ 0.9 | `configs/experiments/ft-es-c1-mgsm-es.yaml` | 1 |
| E7 (core) | M1 and M2 at 25, 50, 75 % of the steps | MGSM-es (200) | PARD τ 0.9 | `ft-es-c1-mgsm-es.yaml` | 1 |
| D2, scale diagnostic (core) | M1 with logits × s, s ∈ {1.15, 1.3} (`conf_scale`) | MGSM-es (200) | PARD τ 0.9 | `ft-es-c1-mgsm-es.yaml` | 1 |
| E3 (core) | M0, M1, M2 | MGSM-en (200) | PARD τ 0.9 | `ft-es-c1-mgsm-en.yaml` | 1 |
| E5 (extra 1) | M0, M1, M2 | FLORES+ en→es (962), 256 tokens | PARD τ 0.9 | `ft-es-c2-flores.yaml` | 2 |
| E2 (extra 2, decided: Ciro) | M0, M1, M2; M0 also at τ 0.6 and 0.55 (deviation below) | MGSM-es (200) | PARD τ ∈ {0.7, 0.8, 0.95} | `ft-es-c3-tau.yaml` | 3 |

- **E5 direction.** `langs: [es]` on `datasets/gated/flores-plus-devtest-v1-main.jsonl` selects the 962 items whose output language is Spanish: tag `en-es`, source `devtest/eng_Latn.jsonl->devtest/spa_Latn.jsonl`, prompt "English sentence: ..." then "Spanish sentence:" [measured: 2026-12-03, the dataset file read by `tests/unit/test_ft_es_specs.py`; the file has no direction field]. 256 tokens (decided: Ciro): at 128, 84.1 % of PARD's en→es outputs hit the cap in checkpoint 1 [measured: Nemotron checkpoint 1, T4], so E5's numbers are not comparable with that checkpoint's; cap hits are reported. Scored with the extractor of `scoring/flores_extract.py` (ported from `reports/experiment_2_nemotron/checkpoint_1/flores_extract.py`) next to the official cut (OD-74), the same rule for M0, M1 and M2 (design §6: E5 uses the rule Ciro decides; open question in `vault/50-maps/open-questions.md`).
- **Deviation, 2026-12-09, before checkpoint 3 ran** (decided: Ciro): M0 also at PARD τ 0.6 and 0.55, two cells appended at the end of `ft-es-c3-tau.yaml`. Reason: a counterfactual on the recorded traces estimates that M0 at τ 0.7 reaches about 3.03 tokens per forward [hypothesis: `specs/paper_gaps/evidence/h3_tau/`]. That is the edge of M2's τ 0.9 point (3.08 [measured]), so Q6's comparison at equal tokens per forward would rest on a boundary point. Estimated M0 tokens per forward: 3.45 at τ 0.6 and 3.74 at τ 0.55 [hypothesis]. Cost about 0.3 L4-hours. Rationale: `specs/paper_gaps/preregistration.md` §4.
- **Extras after the core,** each with its own OK from Ciro: worker checkpoints 2 (E5) and 3 (E2), each behind its own `HUMAN_APPROVED`.

## 4. Metrics (design §6)

Per cell, raw and with a 95 % interval:
- score (MGSM `final_answer` exact match, a proportion; FLORES+ corpus chrF++);
- tokens per forward (`n_content / nfe_to_last_content`, mean per item);
- forwards per word; NFE per answer, prefill included;
- broken words per 100 words (`broken_words@2`, es and en);
- cap hits; content tokens generated, output words and batch forwards;
- seconds per sample (secondary): each loaded model runs one untimed warm-up batch, then the same frozen batches are timed for M0, M1 and M2 (`scripts/ft_diagnostics.py timing`); one time and sample count per batch;
- **empty outputs** (second Codex review): tokens per forward is null on an empty output and the contrasts drop null rows, so per arm the empty outputs and the paired denominators are reported, plus a sensitivity metric over all 200 items (content tokens / total NFE of the answer, an empty output counts 0), and whether the Q2 speed conclusion changes with it.

"More tokens per forward" and "faster" are not the same: the latter is said only from measured time (the unmerged LoRA adds cost to each forward; a padded batch ends when its longest row ends).

**Intervals.** Paired bootstrap over items, 10,000 resamples, seed 0 (`scripts/ft_report.py`, `analysis/ft_es.py`). Each question shows each model's values side by side, plus difference columns (M1 − M0, M2 − M0, M2 − M1) with the paired 95 % CI per item.

## 5. Questions (design §7)

- **Q1 (core).** On MGSM-es with PARD τ = 0.9, what score, tokens per forward, forwards per word and NFE per answer do M0, M1 and M2 reach?
- **Q2 (core, the main one).** Under the same conditions, does M2 reach more tokens per forward than M1, with a score no more than δ below M1's?
  - **Yes:** the paired 95 % CI of M2's tokens per forward against M1's lies entirely above 0, and the lower bound of the paired 95 % CI of the score (M2 − M1) is ≥ −δ.
  - **More tokens per forward, quality loss not ruled out:** tokens per forward as above, but the lower score bound is below −δ.
  - **No detectable tokens-per-forward difference:** the CI includes 0.
  - **M2 with fewer tokens per forward:** the CI lies entirely below 0.
  - Discordant items are reported in both directions.
  - **Scope:** the conclusions hold for these two checkpoints, trained with one seed, not for the recipe in general. Q2 compares the full recipes and does not attribute the difference to one ingredient of M2 (Codex review).
  - **δ = 5 pp** (decided: Ciro), a proportion of 0.05 in the tool. With 200 items the 95 % CI of a score difference is about ±5 pp, so smaller quality differences cannot be claimed [hypothesis: computed with an assumed 15 % of discordant items]. In tokens per forward, M0's marginal CI is ±0.06 [measured: `results/nemotron/checkpoint-1/RESULT.md`, MGSM es PARD τ 0.9, 2.290 [2.233, 2.346], half-width 0.057; not reviewed by a human]; the paired M2 − M1 CI is computed directly, not from that number.
  - **The reading is mostly qualitative** (Ciro): with one seed and a short training, Ciro expects small changes. The rules above order the reading; they do not test a general effect.
  - The automatic verdict is written by `scripts/ft_report.py` (`q2.csv`). The human-corrected one comes after the extractor audit (design §4: every M1/M2 discordant item plus 20 concordant ones drawn with a seed, blinded; `ft_report.py --audit-out`, then `--audit-labels ... --audit-key ...`), run by the humans, never by the worker.
- **Q3 (E3).** On MGSM-en, what score, tokens per forward and agreement with M0 do M1 and M2 reach, next to M0? No detectable forgetting if the lower bound of the paired CI of the English score against M0 is ≥ −δ. Answer agreement and identical outputs are reported apart, as descriptive data (Codex recheck). The detection limit is reported. Items that improve, items that worsen and output drift are reported separately.
- **Q4 (E7).** How do M1's and M2's tokens per forward and score change on MGSM-es at 25, 50, 75 and 100 % of the steps? The paired differences against M0 at each checkpoint are plotted against the training tokens seen. No "data threshold" is declared from the first checkpoint that leaves M0's CI (Codex review).
- **Q5 (E5).** On FLORES+ en→es, what chrF++, tokens per forward, forwards per word and broken words do M0, M1 and M2 reach?
- **Q6 (E2).** What do M0's, M1's and M2's score against tokens-per-forward curves look like as τ is swept? At equal tokens per forward, interpolating between points, which has the higher score?

## 6. Mechanism diagnostics

- **D1 (design §6.3).** From the PARD traces of MGSM-es, plus one causal pass per output, for M0, M1 and M2: the mean length of each PARD commit; the frequency of the forced position (the leftmost one when nothing passes τ); the length of the prefix that matches what the AR mode would commit; the fraction of commits that disagree with the AR mode on the same prefix. Also (second Codex review): the frequency of each frontier PARD visits, the full-vocabulary confidence at the frontier, and AR agreement split into f = 1 and later frontiers (M2 draws f uniformly in training, but PARD starts each block at f = 1). Trace positions include the prompt and are shifted to align with the AR pass; commits that cross the first EOS are cut at the EOS. These diagnostics describe how the commits changed; they do not answer Q2 on their own. Tool: `scripts/ft_diagnostics.py commits --ar-teacher`.
- **D2, scale diagnostic (design §6.2,** added by Ciro after the Codex review). Question: did M2 learn something useful for PARD, or did it only become more confident everywhere? M1 is decoded with PARD on the confidences of softmax(s · logits), s > 1 (`conf_scale` 1.15 and 1.3): the chosen token does not change, only the confidence sharpens. **Reading** (narrowed in the second Codex review): only whether one of the two scales reproduces M2's operating point (score and tokens per forward), with paired uncertainty. It cannot conclude what M2 learned: another scale could match, and equal aggregate metrics can hide different predictions.
- **D2b, the mechanism test.** M1's and M2's argmaxes are compared on the same noisy validation blocks, in fixed PARD states. Multiplying logits by a positive scalar does not change the argmax, so every argmax that differs between M2 and M1 is a change rescaling cannot reproduce. GPU, on the held-out prompts (`datasets/ft-es/val-v1.jsonl`, never MGSM or FLORES+), a few minutes of forwards [hypothesis: design §6.2, ~0.3 h]. Tool: `scripts/ft_diagnostics.py argmax-compare`, which refuses a validation file whose sha256 is not the `val_sha256` of both adapters' `step.json`.

## 7. Predictions, written before running

**Claude Code's** (design §8), all [hypothesis]:
- **Pr1.** M1 on MGSM-es: tokens per forward between 2.3 and 2.6 (M0: 2.29); score within ±3 pp of M0 (85.5).
- **Pr2.** M2 on MGSM-es: more tokens per forward than M1, between 2.6 and 3.4 (1.15-1.5 times M0), and a score between 81 and 87. Confidence ~55 %. For an improvement: NVIDIA's LoRA raises self-speculation by 14 % on the 3B [reported by the design, not rechecked here: it cites 2607.05722 §3.3, Table 6; read the paper before this goes in the report]. Reference ceiling: CForce reaches 1.8 times over a threshold, but with full fine-tuning on 64 GPUs [sourced via subagent]. Our budget and LoRA are small, so the low end is expected.
- **Pr3.** Spanish forwards per word fall with M2, and the es/en gap in forwards per word stays above 20 %. Not predicted: that they fall in the same proportion as tokens per forward rises (the wording can change too: length, equations, EOS; Codex review).
- **Pr4.** E3: on MGSM-en, M1 and M2 stay within ±3 pp of M0 (89.5). English tokens per forward also rise with M2, proportionally less than Spanish.
- **Pr5.** E7: M2 reaches most of its speed gain before 50 % of the steps.
- **Pr6.** E2: at equal tokens per forward, M2 scores the same as or more than M1.
- **Pr7.** Spanish broken words do not rise detectably with M2: the training answers are well-formed AR text.

**Ciro's** (written before S3, then frozen): not written (decided: Ciro, 2026-12-04, after S3 ended; the only predictions written before any result are Claude Code's Pr1-Pr7 above)

**Juan's** (written before S3, then frozen): not written (decided: Ciro, 2026-12-04, after S3 ended; the only predictions written before any result are Claude Code's Pr1-Pr7 above)

Anything Ciro or Juan write after this date is not a prediction: it may have seen training logs or results. How each prediction is scored against the tables is not fixed by the design; the humans read it from `scripts/ft_report.py`'s outputs. The worker assigns no prediction a verdict.

## 8. Settings fixed before the run

| Field | Value | Source |
|---|---|---|
| Model and revision | `nemotron-labs-diffusion-3b` @ `0d51902d…`, bf16; adapters section 2 | `configs/models.yaml` |
| Decoder | PARD `threshold-prefix` τ 0.9 (E2: 0.7, 0.8, 0.95), co-reveal, block 32 | design §6; specs |
| Batching | engine `batched`, B = 32, `padded` (the spec default), finished rows `keep` | plan, Global Constraints |
| Datasets | MGSM `datasets/mgsm-cot-0shot-v1-main.jsonl` (`langs: [es]` / `[en]`, 200 each); FLORES+ `datasets/gated/flores-plus-devtest-v1-main.jsonl` (`langs: [es]`, en→es, 962) | design §6; specs |
| `max_new_tokens` | MGSM 512; FLORES+ 256 (decided: Ciro) | design §6 |
| Seed, sampling | seed 0, greedy | plan, Global Constraints |
| MGSM extractor | `final_answer` (`scoring/extractors.py`), primary; `flexible-extract` (`quality_primary`) secondary; not validated against human labels | design §4, §6 |
| FLORES+ scoring | corpus chrF++ on the official cut (OD-74) and on the extracted translation (`scoring/flores_extract.py`), side by side | design §6 |
| δ | 5 pp (0.05 as a proportion) | design §7 (decided: Ciro) |
| Bootstrap | paired over items, 10,000 resamples, seed 0 | design §7; `analysis/ft_es.py` |
| Acceptance gate (before evaluation) | `FT_REQUIRE_KEYS=1 FT_ADAPTER_KEYS=nemotron-labs-diffusion-3b-ft-m1,nemotron-labs-diffusion-3b-ft-m2 FT_RECORD=results/ft-es/checkpoint-1/adapter_acceptance.json uv run pytest -m gpu tests/gpu/test_ft_adapter_gpu.py` (X1, X2, X4, reload, enabled-changes on the trained final adapters; design §6.1); the checkpoint stops unless the record is complete, all passed, trained mode, strict, exactly these two keys, from this launch | plan Task 11 |
| D2b sample | `--n-blocks all --seed 0` (every validation canvas; Claude Code's choice, not in the design) | this file |
| Timing | `scripts/ft_diagnostics.py timing` on the MGSM-es population of `ft-es-c1-mgsm-es.yaml` for M0, M1, M2 | design §6 |

## 9. Execution

- S1 (training smoke), S2 (data) and S3 (training) are human-run (design §9). A human approves S1 with `results/ft-es/smoke/HUMAN_APPROVED`.
- After S3 the adapters (`artifacts/ft-es/`) and the frozen `datasets/ft-es/val-v1.jsonl` with its sha256 sidecar are copied to the L4, the fingerprints are computed and filled in `configs/models.yaml` and section 2, and `bench.py plan` is run on every ft-es spec on a clean checkout.
- Then the worker (`WORKER_EXPERIMENT=ft-es bash specs/comparison_experiment/worker/run.sh`): checkpoint 1 = the core (gate, MGSM-es and MGSM-en cells, D1, D2b, timing, `ft_report`), human approval, checkpoint 2 = E5, human approval, checkpoint 3 = E2. Results under `results/ft-es/checkpoint-<N>/`; the bench writes `results/ft-es-c*/`.

## 10. Cost

All [hypothesis], from design §10 (measured seconds per sample of the Nemotron experiment on the L4 at B = 32: PARD 2.65 s per MGSM sample and 0.78 per FLORES+ sample at 128 tokens [measured: `results/nemotron/checkpoint-1/COST.md`]):

| Part | L4-hours |
|---|---|
| Core (3 models × 400 samples) + E7 (6 cells × 200) | ~1.8 |
| D2 (2 × 200) | ~0.3 |
| D2b | ~0.3 |
| E5: FLORES+ en→es at 256 tokens (3 × 962 × ~1.5 s, twice the value measured at 128) | ~1.2 |
| E2 (3 τ × 3 models × 200) | ~1.3 |

The acceptance gate, D1's causal passes and the timing runs are not in the design's table [hypothesis: under 1 L4-hour together]. The worker projects every job from the seconds per sample it measures.

## 11. Limitations

- One seed per arm, one model size (3B), greedy decoding; the training is short.
- The `final_answer` extractor both selected the math training examples and scores MGSM; it is not validated against human labels (audit, design §4).
- The word-break metric is unvalidated in Spanish and English.
- No other planner (E4) and no English arm: no PARD-specific or Spanish-specific claim (anti-goals).
- E5 at 256 tokens is not comparable with the Nemotron checkpoint-1 FLORES+ cells (128 tokens).

## 12. Not reviewed by a human

- All of this file: the English translation of the design in sections 1 and 3-7, the cell-to-spec mapping of section 3, the gate record conditions of section 8 and the D2b sample choice (`--n-blocks all`).
- The E5 direction check of section 3 (a CPU test on the dataset file).
- The cost figures of section 10 (hypotheses).
