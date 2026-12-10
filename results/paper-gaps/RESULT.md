Paper gap runs (H2, H3, H4) on one new L4 VM, 2026-12-09/10. Cross-VM replicates, each new run against its original: **5 of 5 token-identical**: Fast-dLLM v2 co-reveal k = 2 400/400 vs checkpoint 1 (`dllm-research-l4`), PARD τ 0.9 400/400 vs checkpoint 4 (`fs-l4`), Nemotron M0 / M1 / M2 τ 0.9 200/200 each vs ft-es checkpoint 1 (`fs-l4`).

Descriptive, written by Claude Code from the stored runs. **No human has reviewed any of it.** Analysis fixed before launch: `specs/paper_gaps/preregistration.md`. Run plan: `vault/30-experiments/2026-12-09-paper-gap-runs-plan.md`.

## Setup

- **VM:** `cv-l4` (stopped by hand at 01:10Z after the copy; the launcher's own shutdown was held off on purpose by a process keeping the GPU busy, as `RUNLOG.md` records), project `dllm-planners-baltasar` (Baltasar agreed), us-central1-c, `g2-standard-8`, Standard. NVIDIA L4, driver 580.196.07, image `common-cu129-ubuntu-2404-nvidia-580-v20261208`. torch 2.9.1+cu128, transformers 4.57.6, Python 3.11.18 [measured: `setup_vm.log`].
  - The old VMs had driver 580.178.04.
  - Billing was disabled on the projects of `dllm-research-l4` and `fs-l4` on 2026-12-09 [measured: `gcloud billing projects describe`].
- **Code:** commit `f8818513`, dirty 0 at launch [measured: `RUNLOG.md`].
- **Launcher:** `specs/paper_gaps/run_gpu.sh`, one spec at a time; log in `RUNLOG.md`; every step exited 0 and every cell decoded all its items.
- **Weights:** `fast-dllm-v2-7b` @ `0661abf5`, `nemotron-labs-diffusion-3b` @ `0d51902d`. The ft-es adapters were copied from the laptop; their sha256 matched [measured: `setup_vm.log`].

| Spec | Cells | Samples | `bench.py run` s |
|---|---|---|---|
| `gap-h2-mgsm` | Fast-dLLM v2 k2-b16, ptau0.9-b16 | 800 | 2,263 |
| `gap-h3-ftes-rep` | Nemotron M0 / M1 / M2 ptau0.9-b32 | 600 | 1,654 |
| `ft-es-c3-tau` | 11 (see `results/ft-es/checkpoint-3/RESULT.md`) | 2,200 | 5,166 |
| `gap-h4-nemo-mgsm5` | Nemotron k1-b32, k4-b32 (es, en, de, fr, ru) | 2,000 | 5,134 |
| `gap-h4-v2-mgsm5` | Fast-dLLM v2 k1-b16, k4-b16 (es, en, de, fr, ru) | 2,000 | 6,668 |

**Cost:** GPU decode 20,885 s = 5.80 L4-hours. The VM ran from 18:52:35Z (created) to 01:10:03Z (stopped): 6.29 h, including setup, reports and copying [measured: gcloud]. That is about 5.3 USD at ~0.85 USD/h [hypothesis: third-party price].

## H2: cross-VM replicates (preregistration §2)

`scripts/batch_agreement.py --replicate`. JSON in `h2/`.

| Replicate on `cv-l4` | Original | Original VM | Identical items | Spanish | English |
|---|---|---|---|---|---|
| co-reveal top-k k = 2 (`7b62fe0222d0`) | checkpoint 1, `cp1-main-mgsm` k2-b16 | `dllm-research-l4` | 400 / 400 | 200 / 200 | 200 / 200 |
| PARD τ 0.9 (`0d793a8c7ca8`) | checkpoint 4, `cp4-dllm-mgsm` ptau0.9-b16 | `fs-l4` | 400 / 400 | 200 / 200 | 200 / 200 |

- The per-language split follows from 400 / 400: every item is identical.
- **Reading (preregistration §2, row 1):** the new VM reproduced `dllm-research-l4` on the k = 2 cell and `fs-l4` on the PARD cell, token for token [measured]. The two old VMs were not compared on a common cell. That they agree with each other rests on a [hypothesis]: machine equivalence does not depend on the cell (same kernels, same weights). The same hypothesis covers other planners and IFEval. Nothing numeric changes in R3 or R4. The paper states each replicate and its n.
- The new VM's newer driver and the packages added since checkpoint 1 (accelerate, peft, mcp) did not change these tokens [measured, for these two cells].

## H3: τ = 0.9 replicate (preregistration §4)

| Replicate on `cv-l4` | Original (ft-es checkpoint 1, `fs-l4`) | Identical items |
|---|---|---|
| M0 τ 0.9 (`335791aa0556`) | `ft-es-c1-mgsm-es` M0 | 200 / 200 |
| M1 τ 0.9 (`6b6a1168690b`) | `ft-es-c1-mgsm-es` M1 | 200 / 200 |
| M2 τ 0.9 (`e7ceab68a4b8`) | `ft-es-c1-mgsm-es` M2 | 200 / 200 |

**Rule (§4):** all three are identical, so Q6 uses checkpoint 1's τ = 0.9 rows (the same tokens). The PEFT adapter path on Nemotron also reproduced across machines [measured, these three cells]. The τ sweep is in `results/ft-es/checkpoint-3/RESULT.md`.

## H4: word breaks in five languages (preregistration §3)

**Code first.** `analysis/gap_h4.py`, `scripts/gap_h4.py` and `tests/unit/test_gap_h4.py` were committed (`27deb6f`) before any H4 number was read; the run is `99f455a`.
- The reproduction test passed: L = es on `results/cp1-main-mgsm/items.csv` gives +6.26 [+4.95, +7.73], table 37's MGSM row [measured].
- The test also requires exact equality with `table37.table37`'s MGSM row.
- `tests/unit/test_table37.py` still passes (49 tests).
- Outputs: `h4/<model>/` (`cells.csv`, `rises.csv`, `contrasts.csv`, `word_mix_*.csv`, `h4.md`).

All word-break numbers: word_break = non_word + splice per 100 words, Zipf τ 1.5, **metric unvalidated** (no human labels at all outside es and en). n = 200 problems per language, one seed, greedy. [measured]

### C_L = Δ_L − Δ_en (paired bootstrap over the problem, 10,000 resamples, seed 0; Holm over 4 languages per model; margin 1; no-first)

| L | Nemotron 3B: C_L [95 % CI] | label | Fast-dLLM v2 7B: C_L [95 % CI] | label |
|---|---|---|---|---|
| es | +2.06 [+1.70, +2.46] | Yes | +7.20 [+5.66, +8.95] | Yes |
| de | +3.36 [+2.74, +4.00] | Yes | +6.78 [+5.14, +8.54] | Yes |
| fr | +1.68 [+1.34, +2.04] | Yes | +6.05 [+4.97, +7.17] | Yes |
| ru | +8.38 [+7.63, +9.13] | Yes | +19.00 [+16.49, +21.60] | Yes |

Every Holm-adjusted p is 0.0008: no bootstrap draw crossed 0, and the floor with 10,000 resamples is 0.0002 per test.

### Per language: word breaks per 100 words at k = 1 and k = 4, the rise, multi-token share, accuracy

| model | lang | k = 1 | k = 4 | Δ_L | multi-token share (k = 1 outputs) | accuracy `final_answer` k = 1 → k = 4 |
|---|---|---|---|---|---|---|
| Nemotron | en | 0.01 | 0.51 | +0.51 | 7.3 % | 0.895 → 0.790 |
| Nemotron | fr | 0.21 | 2.40 | +2.19 | 20.4 % | 0.765 → 0.610 |
| Nemotron | es | 0.14 | 2.71 | +2.57 | 24.4 % | 0.865 → 0.690 |
| Nemotron | de | 0.91 | 4.77 | +3.86 | 30.3 % | 0.770 → 0.595 |
| Nemotron | ru | 0.99 | 9.87 | +8.88 | 57.1 % | 0.840 → 0.635 |
| Fast-dLLM v2 | en | 0.02 | 0.23 | +0.21 | 3.0 % | 0.815 → 0.425 |
| Fast-dLLM v2 | fr | 0.75 | 7.00 | +6.25 | 19.1 % | 0.580 → 0.200 |
| Fast-dLLM v2 | es | 0.72 | 8.13 | +7.41 | 28.2 % | 0.665 → 0.170 |
| Fast-dLLM v2 | de | 0.89 | 7.88 | +6.99 | 12.8 % | 0.680 → 0.115 |
| Fast-dLLM v2 | ru | 3.16 (n = 164, see below) | 22.37 | +19.21 | 53.4 % | 0.700 → 0.105 |

- Spearman ρ(Δ_L, multi-token share) over the 5 languages: Nemotron +1.00, Fast-dLLM v2 +0.90. Against the share of words with 3 or more tokens: +1.00 and +0.90; against the token cost ratio: +0.90 and +0.70. Descriptive only (§3.4), no p-value.

### Reading (§3.4, fixed before the run)

Row 1 for both models: C_L is "yes" for de, fr and ru.
- **It says:** the excess rise is not specific to Spanish. Every tested language with more multi-token words than English shows it, on both models.
- **It does not say:** that fertility causes it (the languages differ in more than fertility), or that the detector is equally sensitive across languages.
- The causal claim (pieces of one word revealed together) stays where R3 tested it: Spanish, Fast-dLLM v2.

### Word-mix decomposition (§3.4; signed parts in word breaks per 100 words, 95 % CI)

| model | L | reference | composition | within-group | share composition / C_L |
|---|---|---|---|---|---|
| Nemotron | es | en rates | +1.34 [+1.01, +1.74] | +0.72 [+0.21, +1.20] | 0.65 [0.48, 0.89] |
| Nemotron | es | es rates | +1.88 [+1.56, +2.23] | +0.18 [+0.04, +0.31] | 0.91 [0.86, 0.98] |
| Nemotron | de | en / de rates | +2.08 / +3.14 | +1.28 [+0.49, +2.02] / +0.22 [+0.07, +0.38] | 0.62 / 0.94 |
| Nemotron | fr | en / fr rates | +0.99 / +1.47 | +0.69 [+0.24, +1.12] / +0.22 [+0.06, +0.37] | 0.59 / 0.87 |
| Nemotron | ru | en / ru rates | +4.96 / +8.10 | +3.42 [+1.72, +4.95] / +0.28 [+0.13, +0.43] | 0.59 / 0.97 |
| Fast-dLLM v2 | es | en rates | +1.86 [+1.24, +2.70] | +5.34 [+3.73, +7.07] | 0.26 [0.17, 0.39] |
| Fast-dLLM v2 | es | es rates | +6.67 [+5.22, +8.36] | +0.52 [+0.34, +0.73] | 0.93 [0.90, 0.95] |
| Fast-dLLM v2 | de | en / de rates | +1.75 / +6.24 | +5.04 [+3.32, +6.75] / +0.55 [+0.33, +0.80] | 0.26 / 0.92 |
| Fast-dLLM v2 | fr | en / fr rates | +1.51 / +5.48 | +4.54 [+3.37, +5.67] / +0.57 [+0.39, +0.76] | 0.25 / 0.91 |
| Fast-dLLM v2 | ru | en / ru rates | +5.42 / +18.54 | +13.58 [+10.16, +16.65] / +0.46 [+0.29, +0.65] | 0.29 / 0.98 |

- In every row the within-group part's CI is above 0. **Reading (§3.4):** in every language and both models, the break rate rises more than English's from k = 1 to k = 4 even after accounting for word mix. This is a statement about the rise, not about which language breaks more.
- How much of C_L the word mix explains depends strongly on the reference: 0.59-0.65 vs 0.87-0.97 on Nemotron, 0.25-0.29 vs 0.91-0.98 on Fast-dLLM v2. English has few multi-token words (3-7 %), so its per-group rates rest on few words [hypothesis: the reason for the spread]. Neither reference is preferred by the preregistration: both are reported.
- No bootstrap draw had C_L ≤ 0 or an empty token-count group.

### Predictions (§3.7, Claude Code's, written before the run)

| | Prediction | Result |
|---|---|---|
| P1 | C_es "yes" on Nemotron | yes |
| P2 | C_de, C_ru "yes"; C_fr smaller than C_es | yes; C_fr 1.68 < C_es 2.06, also "yes" |
| P3 | Δ_ru largest; ρ > 0 | yes on both models |
| P4 | es/en k = 4 Nemotron replicate not identical on all 400 items, rates within ±0.5 | 81 / 400 identical; rates differ by −0.07 (es) and +0.03 (en) |
| P5 | question-based forecast of Nemotron's k = 4 rates: fr 1.2-1.8, es 1.9-2.9, de 2.8-4.1, ru 6.0-8.6 | es 2.71 inside; fr 2.40, de 4.77, ru 9.87 above their ranges |

### Replicates (§3.5)

`batch_agreement.py --replicate --intersect`, shared es/en items. JSON and side-by-side rates in `h4/replicates/`.

| Replicate | Old run | Identical items | word breaks es, old → new | en, old → new |
|---|---|---|---|---|
| Nemotron k4-b32 | `nemo-a-mgsm` (`fs-l4`, `9f8992b`, es+en batches) | 81 / 400 | 2.78 → 2.71 (−0.07) | 0.49 → 0.51 (+0.03) |
| Fast-dLLM v2 k1-b16 | `cp1-main-mgsm` (`dllm-research-l4`, `6276f06`) | 230 / 400 | 0.67 → 0.72 (+0.05) | 0.02 → 0.02 (0.00) |
| Fast-dLLM v2 k4-b16 | `cp1-main-mgsm` | 136 / 400 | 7.24 → 8.13 (+0.89) | 0.34 → 0.23 (−0.10) |

- These change machine, batch composition and code revision together (§3.5). H2 and H3 found the machines token-identical at fixed batches, so the differences here most likely come from the batch composition [hypothesis: the revision was not isolated].
- On Fast-dLLM v2, C_es is +7.20 here against +6.26 in table 37 (one run each, overlapping CIs). The difference comes mostly from the Spanish k = 4 rate.

### Not foreseen by the preregistration (observations, no analysis changed)

1. **Russian on Fast-dLLM v2 at k = 1:** 36 of 200 answers have no scored word. They are entirely in English (subagent's reading; the language was not checked by a tool). So the ru-k1 rate rests on 164 samples, and Δ_ru and C_ru of Fast-dLLM v2 also mix a change of response language between k = 1 and k = 4. Any sensitivity without those items would be exploratory.
2. **Fast-dLLM v2's accuracy collapses at k = 4** in es, de, fr and ru (0.105-0.20). German has 26.5 % loop samples. Per §3.6 and §3.8, those word breaks are measured on degraded text, where duplicates dilute the per-word rate.
3. **`flexible-extract` on Nemotron in English** gives 0.11-0.125, against 0.79-0.90 with `final_answer`, in the old and the new run alike. An extractor issue (H5, unvalidated), not a model change [hypothesis].
4. **The detector's floor at k = 1** is high for de and ru on Nemotron (0.91 and 0.99 per 100 words, vs 0.14 for es). It is about twice the AR floor measured before (0.48 and 0.40, §3.8). The cause is open. k = 1 reveals one token per step, so it co-reveals nothing. One candidate is that it reveals in confidence order rather than left to right, so a later piece of a word can be revealed before an earlier one [hypothesis, unchecked]. The rise subtracts each language's k = 1 rate.

## Not reviewed by a human

Everything above, including the inference that the two old VMs agree through the new one.
