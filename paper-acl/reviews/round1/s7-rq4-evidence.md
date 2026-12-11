# Section 7 (RQ4) and Appendix "Fine-Tuning Details": evidence check, round 1

**Summary (five lines).**
1. Every printed number matches its source: `check.py` reports 0 problems, and I recomputed the key numbers from the per-item files: M0 2.27, M2 3.08, M2 − M0 +0.81 [+0.74, +0.88], accuracy +0.5 [−4.0, +4.5], the per-language tokens per pass, the passes per answer and the three correlations.
2. Several sentences misread the numbers. "6.1 million tokens of Spanish text that the model wrote" is the count of prompt and answer tokens processed over three epochs; the data hold about 2.0 M tokens, about 1.5 M of them written by the model. "A quarter of the data" is a checkpoint after a quarter of the updates, by which point about 75 % of the examples had been seen once. In the Figure 4 caption, "English commits the most" is false: Swahili, at 2.52, commits more.
3. The accuracy claims ("at the same accuracy, in both languages", "unchanged accuracy", "at the accuracy of AR in both") go further than the intervals. The registered English check returns "forgetting not ruled out", and the registered M2-vs-M1 question returns "quality loss not ruled out". Section 7 reports neither result.
4. The section does not say how tokens per pass is averaged. For this model it is the mean of per-item ratios; in Sections 4–6 (Fast-dLLM v2) it is a ratio of sums. The choice does not matter for Fast-dLLM v2. For NLD it raises English by 0.09 and the fine-tune gain from +0.68 to +0.81.
5. Two results depend on choices the text does not disclose. The FLORES+ loss is scored on an extracted span; the first-line cut used elsewhere in the paper gives the opposite sign, and M1 loses more than M2. The 10-language correlation is weak mainly because of Swahili's loop-inflated point, and nothing states why the 8-language subset was chosen. The M2 loss is NVIDIA's distillation toward the AR mode's logits, which the text does not say.

## Method

- `python analysis/check.py --report <scratchpad>`: "2473 entries, 0 problem(s)". The registry matches the published CSVs, the literals and the figure sidecar.
- I recomputed from `results/nemo-a-mgsm/items.csv`, `results/nemo-b-mgsm11/items.csv`, `results/ft-es-c1-mgsm-{es,en}/items.csv`, `results/cp1-main-mgsm/items.csv` and `results/cp4-dllm-mgsm/items.csv`, using numpy, a percentile paired bootstrap, 10,000 resamples and seed 0, as `paperlib.paired_bootstrap` does.
  - Everything I computed is **measured by this review, exploratory, and not reviewed by a human**.
  - The scripts are in the session scratchpad (`recompute_s7.py`, `recompute2.py` to `recompute5.py`), which is temporary. The formulas are given in each row below.
- I read the following:
  - code: `src/dllm_planners/training/{losses,masks,trainer}.py`, `models/nemotron_lora.py`, `models/nemotron.py` (conf_scale) and `analysis/checkpoint4.py` (dose tpf);
  - manifests and logs: `results/ft-es/training/runs/m{1,2}/manifest.json`, `log.jsonl`, `logs/s2s3-chain.txt`, `results/ft-es/data/data/{prompts-v1.counts,filter-v1.manifest}.json` and `results/ft-es/checkpoint-1/adapter_acceptance.json`;
  - result files: `results/ft-es/checkpoint-{1,2}/RESULT.md`, `results/ft-es/speed/phase2-{b1,b32}/{speed.csv,summary.md}` and `results/nemotron/checkpoint-2/RESULT.md`;
  - `specs/ft_es_experiment/preregistration.md`, and the reading logs for fayyaz2026diffusion, najafgholizadeh2026mixft, fu2026nemotron and hu2021lora.

## Answers to the lead's specific questions

1. **Definition of tokens per pass.** Section 3 ("Cost") gives one definition for both models: "the number of tokens before the end-of-text token divided by the forward passes that committed them". The two models use different aggregations.
   - **NLD (Section 7, Table 6, Fig. 4b):** T2 and `ft_es.py` take the mean over items of `n_content / nfe_to_last_content`. The registry notes say "not the ratio of sums".
   - **Fast-dLLM v2 (Sections 4–6):** the numbers are pooled, Σ n_content / Σ n_content_fwds. The source is `analysis/checkpoint4.py` L718–725 for the PARD/L2R values 1.76/2.25 (`dose.csv`). For `table42.csv` (thr 1.71/2.44), I matched the pooled value on `cp1-main-mgsm` items: es 1.710 and en 2.443.
   - The paper does not say this anywhere, so a reader cannot tell that the numbers are not comparable.
   - **Size of the difference** (my recomputation):

     | | per-item mean | pooled |
     |---|---|---|
     | Fast-dLLM v2 PARD, es / en | 1.76 / 2.24 | 1.76 / 2.25 |
     | NLD PARD, es / en | 2.29 / 2.43 | 2.25 / 2.33 |
     | NLD PARD, sw / te | 2.52 / 1.13 | 2.36 / 1.33 |
     | Fine-tune, M0 → M2 (es) | 2.27 → 3.08 (+0.81) | 2.22 → 2.90 (+0.68 [+0.60, +0.75]) |

     - For NLD the two denominators (`nfe_to_last_content` and `n_content_fwds`) have equal sums in every language, so only the aggregation differs.
     - The per-item mean was preregistered for the fine-tune (`specs/ft_es_experiment/preregistration.md` §4: "mean per item"), so keeping it there is legitimate. It must be stated in the text, and the pooled values should appear where the two models are compared.
2. **Forward passes per answer and their ratio.**
   - All the printed values match my recomputation:

     | language | AR | PARD | ratio PARD/AR |
     |---|---|---|---|
     | en | 298.4 | 124.9 | 0.419 |
     | es | 241.4 | 107.8 | 0.447 |
     | bn | 303.7 | 213.6 | 0.704 |

   - These are means of `nfe_total`, prefill included (1 per item in both modes). The ratio is a ratio of two means and has no interval.
   - Part of the Bengali ratio is answer length, not parallelism: Bengali PARD answers have 323 content tokens against 303 for AR.
   - Swahili's ratio (0.418) is as low as English's (0.419). Its loops (item 4) make it look as efficient as English.
3. **The three correlations.** The values are right: −0.657, −0.440 and −0.395.
   - The sentence names the coverage correctly:
     - 11 languages;
     - 10, without te;
     - 8 (en, es, de, fr, ru, zh, ja, th), without te, sw and bn.
   - What is missing:
     - **No reason is given for setting Bengali and Swahili aside.** The code comment in `numbers_nemotron.py` L73–74 and the registry note say this subset is "the only 8-language subset … whose Pearson r rounds to −0.40 (checked over all 165 subsets)". The subset was reconstructed to match a number in the outline ("−0,40 con 8"), not chosen by a stated rule.
     - **A defensible rule gives exactly this subset**: drop the languages where the AR mode solves fewer than half the problems (te 2.5, sw 10.5, bn 42.0; every other language is at 69.5 or more). State that rule and call it post hoc.
     - **No intervals.** Fisher-z 95 % intervals (my computation):

       | subset | r | 95 % interval |
       |---|---|---|
       | 11 | −0.66 | [−0.90, −0.09] |
       | 10 | −0.44 | [−0.84, +0.26] |
       | 8 | −0.40 | [−0.86, +0.43] |

     - **Fragility.** Spearman over the 8 languages is −0.64, so Thai's leverage drives the low Pearson value. Over 10 languages, with Swahili restricted to its non-truncated outputs (1.88), r = −0.66. The "weak" reading rests largely on Swahili's loop-inflated point (item 4).
4. **Telugu and Swahili.**
   - **Telugu.** All numbers are right: 2.5 / 3.0 %, 53.9 / 37.6 passes.
     - The reading "says nothing about decoding" has support in `results/nemotron/checkpoint-2/RESULT.md` "Failures" obs. 1: both modes stop early, and the three outputs read end after a few words.
     - The sentence should say why (both modes end after about 50 tokens) rather than leave the reader to infer it from forward passes.
   - **Swahili.** "55.0 % … reach the length cap" is right, but it stops there.
     - AR also reaches the cap on 61.5 % of items.
     - Accuracy is 10.5 / 11.5 %, near the floor, as in Telugu.
     - Swahili's tokens per pass (2.52) is the highest of all languages, and loops drive it (my computation on `nemo-b-mgsm11` PARD sw):

       | sw items | n | tokens per pass | duplicates per 100 words |
       |---|---|---|---|
       | truncated | 110 | 3.04 | 13.0 |
       | not truncated | 90 | 1.88 | 0.3 |

     - So Telugu is dropped while Swahili stays in the figure, the 10-language correlation and the tokens-per-pass narrative without a note. The tokens-per-pass list in line 24 leaves Swahili out, and the caption then says English commits the most.
5. **Fine-tuning description against the code and manifests.** See the table, rows F1–F12. Summary:
   - **Correct:** rank 32, alpha 64, the 7 projections, 49.4 M parameters, 676 updates of 32 sequences, 3 epochs, cosine schedule, and the M1 loss.
   - **Wrong:** the data size (6.1 M is tokens processed, not data) and "a quarter of the data".
   - **Incomplete:** the M2 loss, which is NVIDIA's self-speculation distillation toward the AR-mode logits of the same weights, not a variant of the masked-diffusion loss. The states are teacher-forced, so "the states that PARD produces" is an approximation.
   - **AR identity.** The "96 outputs" are 2 adapters × (16 prompts at B = 1 + 32 prompts at B = 32), over 32 distinct MGSM-es prompts. Identity holds by construction: the adapter is disabled in causal forwards, and the record shows 0 LoRA calls in AR mode.
6. **"English, which the adapters never saw" and "a quarter of the data".**
   - **"Never saw".** Acceptable if rephrased. The training answers were filtered to Spanish by language ID, which removed 1,266 answers. But the math prompts are Spanish translations of English GSM8K train problems (disjoint from MGSM), from the same problem distribution as MGSM.
     - The tokens-per-pass gain is mostly on the tuned task: on FLORES+ en→es, M2 − M0 is only +0.15 [+0.14, +0.17] (`results/ft-es/checkpoint-2/RESULT.md`).
   - **"A quarter of the data".** Wrong. The p25 checkpoint comes from step 169 of 676 of the same run: 1,535,228 tokens and 5,408 sequences processed, about 75 % of the 7,206 examples seen once, with the cosine learning rate still near its peak.
7. **Wall clock.**
   - Values: 1.2416 and 0.8616 at B = 32, 1.4775 and 0.7878 at B = 1 (`results/ft-es/speed/phase2-*/speed.csv`, mean of 2 passes).
   - Configuration: reference M0, finished rows kept, all rows decoded, one L4, MGSM-es, PARD τ 0.9. B = 32 uses 200 items in 7 frozen batches; B = 1 uses 50 items.
   - The two passes gave identical outputs and times within 0.3 %, so no interval exists and none is printed. The main text does not say this.
   - The "merged" implementation keeps a second bf16 copy W + sBA used only in diffusion forwards. As a result:
     - peak memory is 15.9 GiB against 10.0 GiB for M0;
     - its outputs differ from the evaluated (unmerged) M2 on 77 of 200 items at B = 32 and 25 of 50 at B = 1, with accuracy 85.5 against 84.0 at B = 32.
   - "Only once merged" is too strong: a fused, unmerged implementation gives 0.96 at B = 32.
8. **Confidence-scale control.**
   - The values are right: M1 with cs1.3 gives 3.161 tokens per pass, accuracy 83.0, −1.0 [−6.0, +4.0] against M2.
   - But "scaling the confidence by a constant" is not what the code does: it multiplies the logits by 1.3 (`models/nemotron.py` L132–133), which is a softmax temperature of 0.77 with the argmax unchanged.
   - Not mentioned:
     - cs1.15: 2.99 tokens per pass, −1.5 [−6.5, +3.5];
     - D2b: M1 and M2 disagree on 22.5 % of masked-slot argmaxes in PARD states (`checkpoint-1/RESULT.md` D2b). This is the evidence that M2 changed more than its sharpness.
9. **FLORES+ loss.** The value −0.59 [−0.92, −0.27] is right (n = 962, `flores-es_flores_differences.csv`, `chrf_extracted`). Four facts are not disclosed:
   - (a) It is scored on a translation span cut out by an unvalidated heuristic (`scoring/flores_extract.py`), not on the first-line cut that the rest of the paper's FLORES+ scores use.
   - (b) Under that first-line cut, M2 − M0 is **+2.62 [+1.38, +3.90]**. The cut scores a label line for most outputs: chrF++ 13–16, with 787 of 962 M0 outputs classified `after_label_line`.
   - (c) M1 − M0 is −0.82 [−1.18, −0.49], so the loss is not specific to M2's extra parallelism, and "the gain has a price" is causal wording without support.
   - (d) These runs used a 256-token cap and Spanish only.
10. **Recomputation from per-item files** (`results/ft-es-c1-mgsm-es/items.csv`, 200 paired items, mean of `tpf_content`):
    - M0 2.2688, M2 3.0780, M2 − M0 +0.809 [+0.741, +0.879]: matches.
    - Accuracy 83.5 → 84.0, +0.50 [−4.00, +4.51]: matches.
    - English: 2.404 → 3.129, +0.725 [+0.658, +0.794]; accuracy −2.0 [−6.0, +2.0].
    - Under the Section 3 pooled definition, the Spanish gain is +0.675 [+0.600, +0.754].

## Evidence table

Verdicts: OK, WRONG, UNSUPPORTED, OVERCLAIM, WORDING, CITATION. "Mine" means recomputed by this review (exploratory, not reviewed by a human).

### Figure 4 caption

| # | Text | Verdict | Evidence | Fix |
|---|---|---|---|---|
| C1 | "NLD on MGSM in ten languages" | OK | sidecar `figures/fig4-languages.json` lists 10 languages, no te | – |
| C2 | "(a) only Japanese has an interval that excludes zero" | OK | T6 ckpt-2: ja [+1.0, +11.0]; all others include 0 | Add that panel (a) intervals are paired (T6) and panel (b) marginal (T2) |
| C3 | "(b) … English commits the most" | WRONG | Sidecar and PNG: sw 2.52 [2.38, 2.67] > en 2.43 [2.37, 2.49]; also under pooled tokens per pass (2.36 > 2.33) | "Swahili, whose outputs mostly loop to the length cap, commits the most; of the others, English commits the most and Bengali the fewest" |
| C4 | "Bengali the fewest" | OK | bn 1.51 is the lowest plotted (te 1.13 left out) | – |
| C5 | "Thai breaks the trend" | WORDING | th 2.16 at cost 1.97; sw is further off the trend (2.52 at 1.60), and for a known reason (loops) | Name both; give sw's reason |
| C6 | "95% bootstrap intervals over 200 items per language" | OK | `nld.design.items` 200; every cell has 200 rows (mine) | – |

### Paragraph "The accuracy of the AR mode, in every language"

| # | Text | Verdict | Evidence | Fix |
|---|---|---|---|---|
| A1 | Heading "The accuracy of the AR mode, in every language." | OVERCLAIM | No equivalence margin is registered or tested. Lower bounds: en −4.5, es −5.5, de −5.5, ru −6.0, zh −5.5, bn −10.0. te is at 2.5–3 %, where nothing is matched | "No language loses accuracy detectably" |
| A2 | "−3.0 to +6.0 over the eleven languages (Figure 4a)" | OK | T6 min bn −3.0, max ja +6.0 (`nld.dacc.min/max`); mine identical. Fig. 4a shows ten, but te (+0.5) is inside the range | – |
| A3 | "Japanese at +6.0 [+1.0, +11.0]" | OK | T6 ckpt-2 row ja | – |
| A4 | "with eleven comparisons and no correction, one such interval is what chance alone would often produce" | OK (hypothesis, worded as reasoning) | 1 − 0.95^11 ≈ 0.43 if the comparisons were independent | Optionally give "about 43 %" |
| A5 | "We see no language in which diffusion decoding costs this model accuracy." | OVERCLAIM | True only as "no interval lies below zero". The intervals admit losses of 4.5–10 points (A1). The conclusion also rests on the unvalidated final-answer extractor, including native-script outputs (ckpt-2 RESULT, validation list: bn, ja, ru, te, th, zh). Under the standard extractor (mine) the readings flip in places: fr −12.0 [−19.5, −4.5], th −9.0 [−17.0, −1.0], ja +12.5. That extractor is unusable on this model (English 9.0 %), so this is context, not a counter-result | "No interval lies below zero, but with 200 items per language the intervals admit losses of up to 4.5–10 points (Bengali −3.0 [−10.0, +4.0]). Accuracy uses our final-answer extractor, which is unvalidated, also on native scripts." |
| A6 | Telugu "2.5% and 3.0% … 54 and 38 forward passes … says nothing about decoding" | OK (numbers); WORDING (reading) | T1/T2 ckpt-2; mine 53.9 / 37.6. Reason documented in ckpt-2 RESULT "Failures" obs. 1 (3 outputs read; both modes stop after a few words) | "In both modes the Telugu answers end after about 50 tokens, mostly mid-sentence, so the comparison says nothing about decoding" |
| A7 | "In Swahili 55.0% of the PARD outputs reach the length cap." | OK (number); WORDING (incomplete) | T4 ckpt-2. AR is 61.5 %; accuracy 10.5 / 11.5 %. Mine: the 110 truncated PARD outputs have 3.04 tokens per pass and 13.0 duplicates per 100 words; the 90 others 1.88 and 0.3 | Say what it implies: Swahili is near the accuracy floor, and its tokens per pass is inflated by repetition loops. Treat it like Telugu, or report the non-truncated value |

### Paragraph "The saving in forward passes depends on the language"

| # | Text | Verdict | Evidence | Fix |
|---|---|---|---|---|
| S1 | Heading "depends on the language" | WORDING | Language is confounded with answer length, accuracy and script; nothing here intervenes on language | "differs by language" |
| S2 | tokens per pass: en 2.43, es 2.29, fr 2.14, de 2.13, ru 2.06, zh 2.06, ja 1.93, bn 1.51 | OK (values); WORDING (selection, definition) | T2 ckpt-1/2; mine 2.427, 2.290, 2.142, 2.130, 2.065, 2.058, 1.933, 1.507. The list leaves out sw 2.52, the highest value | Add sw with its caveat. Say "mean over answers of the per-answer ratio" (see D1) |
| S3 | passes per answer: 125 vs 298, 108 vs 241, 214 vs 304 | OK | T2 `nfe_total`; mine 124.9/298.4, 107.8/241.4, 213.6/303.7 | – |
| S4 | "ratio of passes is 0.42 … and 0.70" | OK (values); WORDING | Ratio of two means, no interval. bn PARD answers are longer than AR's (323 vs 303 content tokens, mine), so the ratio mixes length and parallelism | Say "ratio of mean passes" and note the length difference |
| S5 | "at the accuracy of AR in both" | OVERCLAIM | bn −3.0 [−10.0, +4.0]; en −1.0 [−4.5, +2.5] | "with no detectable accuracy difference in either (Bengali −3.0 [−10.0, +4.0])" |

### Paragraph "Token cost predicts the saving only loosely"

| # | Text | Verdict | Evidence | Fix |
|---|---|---|---|---|
| R1 | "tend to commit fewer tokens per pass" | OVERCLAIM (mild) | Only the 11-language r (which includes the discarded Telugu) has an interval excluding 0. Mine: 10 languages [−0.84, +0.26], 8 languages [−0.86, +0.43] | "The sign is negative in every subset, but once Telugu is out the intervals include zero" |
| R2 | r = −0.66 (11), −0.44 (10, no te), −0.40 (8, also no bn, sw) | OK (values and coverage) | Registry computed; mine −0.657, −0.440, −0.395. The 8 are en, es, de, fr, ru, zh, ja, th, as the sentence implies | – |
| R3 | Choice of the 8-language subset | UNSUPPORTED | `numbers_nemotron.py` L73–74: "the only 8-language subset of the 11 whose Pearson r rounds to −0.40 (checked over all 165 subsets)". The outline gives "−0,40 con 8" with no list. No stated rule | State the rule ("languages where the AR mode solves at least half the problems") and that it was chosen after seeing the data, or drop the 8-language number |
| R4 | "the relation is weak" | WORDING (fragile) | Mine: Spearman (8) = −0.64. With sw's non-truncated value, r(10) = −0.66. With pooled tokens per pass: −0.68 / −0.48 / −0.39 (the conclusion does not change) | Give the intervals, and say that the 10-language value depends on Swahili's loop-inflated point |
| R5 | Thai "almost twice the tokens of English", 2.16 per pass | OK | token_cost 1.970; T2 2.164 | – |
| R6 | "We report the tendency and do not claim a law" | OK | – | Keep. The Conclusion contradicts it (see "Propagation") |
| R7 | "\citet{fayyaz2026diffusion} found a correlation of similar size with another model and no control for accuracy" | CITATION / WORDING | Reading log: r = +0.65 between tokens per word of FLORES references and passes per 100 tokens, over the 20 space-delimited of 25 languages, DiffusionGemma, translation; no AR run, no quality matching ("no control" is supported). "Similar size" holds only for our 11-language value, which includes the Telugu point we discount. The variables also differ | "… report r = +0.65 between tokens per word and passes per token over 20 space-delimited languages (another model, translation, no AR or quality control). Our value is that large only with Telugu included." |
| R8 | Status of the correlations | WORDING | Registry: computed, exploratory; App. "Exploratory analyses" lists them; the text has no inline label | Add "(exploratory)" |

### Table 6

| # | Text | Verdict | Evidence | Fix |
|---|---|---|---|---|
| T1 | All cells: tokens per pass 2.27 / 2.40, 2.74 / 2.83, 3.08 / 3.13; accuracy 83.5 / 89.5, 84.0 / 89.0, 84.0 / 87.5; passes 109.3, 90.8, 84.9; M2 − M0 +0.81, +0.72, +0.5, −2.0, −24.4 | OK | ckpt-1 `mgsm-{es,en}_side_by_side.csv`, `_differences.csv`; mine identical | – |
| T2 | Time: M0 1, M1 "--", M2 0.86 | OK (value); WORDING | phase2-b32 `speed.csv` merged-bf16 0.8616 (2 passes, no interval). The merged M2 is not the evaluated model: 77 of 200 outputs differ, accuracy 85.5. Peak memory 15.9 vs 10.0 GiB | Footnote: one L4, B = 32, 2 timed passes, no interval; merged outputs differ on 77/200 items; +5.8 GiB |
| T3 | Caption "The adapters raise tokens per pass in both languages at unchanged accuracy." | OVERCLAIM | English M2 − M0 −2.0 [−6.0, +2.0]. The registered English check (δ = 5 pp) gives "forgetting_not_ruled_out" (ckpt-1 RESULT, Q3 table) | "… raise tokens per pass in both languages. Accuracy changes by +0.5 [−4.0, +4.5] in Spanish and −2.0 [−6.0, +2.0] in English, where our registered check cannot rule out a 5-point loss." |
| T4 | M0 row vs Section 7's own PARD-es numbers (85.5 %, 2.29, 108 passes) | WORDING (undisclosed) | Same weights, decoder and items. The 2-point accuracy gap comes from batch composition (es-only batches vs es+en batches; ckpt-1 RESULT "M0 reproducibility check"). This is the same size as several effects the section reads | Footnote: separate run; outputs depend on batch composition (App. "Batch Size"); give both values |

### Paragraph "A remedy"

| # | Text | Verdict | Evidence | Fix |
|---|---|---|---|---|
| F1 | "rank 32" | OK | manifest `lora_r` 32 (M1, M2) | – |
| F2 | "on 6.1 million tokens of Spanish text that the model wrote itself in AR mode" | WRONG | Registry note: "Training tokens seen over the 676 updates (unpadded)". The trainer docstring says `tokens` = prompt + target tokens. `passes_per_example` 3.0. The first 225 updates (≈ one epoch) processed 2,042,277 tokens. The filter manifest gives 1.62 M answer tokens and 0.54 M prompt tokens over the 7,603 kept examples, so ≈1.5 M answer tokens in the training split (prorated estimate). The prompts are GSM8K-es / Bactrian-X text, not model-written | "on 7,206 Spanish prompts paired with the model's own greedy AR answers (about 2.0 million tokens, 1.5 million of them written by the model), for three epochs" |
| F3 | "M1 trains with the standard masked-diffusion loss" | OK | `losses.py` L7: L_M1 = Σ CE/p_mask / m_r; `masks.py`: per-sequence t ~ U(0, 1), answer slots only | – |
| F4 | "M2 also trains on the states that PARD produces, blocks revealed up to a frontier and masked to its right, in the spirit of … \citep{najafgholizadeh2026mixft}" | WORDING + CITATION | See the details below the table | Name the loss and the teacher, cite fu2026nemotron §3.3, and say "states shaped like PARD's" (details below) |
| F5 | "M0 is the model without adapter" | OK | – | – |
| F6 | "The adapters leave the AR mode untouched: 96 of 96 AR outputs are identical" | WORDING | `adapter_acceptance.json` x1: per adapter, b1 16/16 + b32 32/32 over 32 distinct MGSM-es prompts; `lora_calls_ar` 0. `nemotron_lora.py` docstring: the adapter is enabled only in bidirectional forwards. Identity holds by construction; the test checks the code | "We apply the adapters only in diffusion forwards, so the AR mode is unchanged. A check confirms identical AR outputs for both adapters on 32 MGSM prompts at batch sizes 1 and 32." |

**Details for row F4.**
- `losses.py` L20–34: the PARD branch is "NVIDIA's self-speculation LoRA loss" [sourced in code: 2607.05722 §3.3, Eq. 6–9]. It combines:
  - an LK-hybrid (KL/TV mix) toward the **AR-mode logits of the same weights**, at temperature 3, over the top-200 union;
  - CE on the saved token, over the active set from the frontier to the student's first wrong slot.
- So M2 distills the AR mode; M1 has no such target.
- Mix-FT is described in the reading log as "with no teacher".
- The fu2026nemotron reading log did not read §3.3.
- The PARD-branch states are teacher-forced (the prefix is the saved AR answer), with the frontier f uniform in 1..31.

### Paragraph "Tokens per pass rise at the same accuracy, in both languages"

| # | Text | Verdict | Evidence | Fix |
|---|---|---|---|---|
| F7 | Heading "… at the same accuracy, in both languages" | OVERCLAIM | See T3 | "Tokens per pass rise in both languages" |
| F8 | 2.27 → 2.74 → 3.08; +0.81 [+0.74, +0.88] | OK (values); UNSUPPORTED (comparability) | Mine 2.2688 / 2.7383 / 3.0780; +0.809 [+0.741, +0.879]. Definition: mean of per-item ratios (preregistered for this experiment). The pooled ratio of Sections 4–6 gives 2.22 → 2.90, +0.68 [+0.60, +0.75] | State the definition here and in Section 3. Footnote the pooled values |
| F9 | "Accuracy does not move: 83.5% against 84.0%, +0.5 [−4.0, +4.5]" | OK (values); WORDING | Mine +0.50 [−4.00, +4.51] | "Accuracy stays within 5 points: +0.5 [−4.0, +4.5]" |
| F10 | "The gain is not specific to Spanish. English, which the adapters never saw, rises from 2.40 to 3.13." | OK (values); WORDING | en +0.725 [+0.658, +0.794] (mine). Training answers were LID-filtered to Spanish (1,266 removed), but 6,587 of 11,587 prompts are translations of English GSM8K-train math, the same problem distribution as MGSM. On FLORES+ en→es the gain is only +0.15 [+0.14, +0.17] | "The gain carries over to English MGSM (no English training examples) but is small on translation (+0.15)" |
| F11 | "A quarter of the data, 1.5 million tokens, already gives M2 +0.68 of its +0.81." | WRONG (framing) | E7: the p25 row is step 169 of 676 of the same run, with 1,535,228 tokens processed. 169 × 32 = 5,408 sequences ≈ 75 % of the 7,206 examples, seen once. Cosine learning rate still near its peak. Value +0.678 OK | "After a quarter of the training updates (1.5 million tokens processed), M2 already gains +0.68 [+0.62, +0.73] of its +0.81" |
| F12 | "unmerged, M2 takes 1.24 times as long as M0 at batch size 32; merged, 0.86" | OK (values); OVERCLAIM ("only once merged"); WORDING | phase2-b32: peft-fp32 1.2416, merged-bf16 0.8616, fused-bf16 (unmerged) 0.9602. One L4, 200 items, 7 batches, 2 passes, no interval. The merged copy costs +5.8 GiB and changes 77/200 outputs. The batch-size key `nld.design.batch` is sourced from `nemo-a-mgsm.yaml`, not from the speed run | "With PEFT's unmerged forward M2 is slower (1.24× M0); with the adapter folded into a second copy of the weights used only in diffusion forwards it is faster (0.86×, +5.8 GiB, one L4, B = 32, 200 items, no interval)" |

### Paragraph "What this does not show"

| # | Text | Verdict | Evidence | Fix |
|---|---|---|---|---|
| W1 | "We have not shown that the PARD-aligned loss beats the standard one." | OK; but the registered result is missing | ckpt-1 RESULT Q2: M2 − M1 tokens per pass +0.34 [+0.28, +0.40], accuracy 0.0 [−5.5, +5.0]; automatic registered verdict "more_tpf_quality_loss_not_ruled_out" (δ = 5 pp) | Report the registered contrast and its verdict in one sentence |
| W2 | "Scaling the confidence of M1 by a constant brings it to 3.16 … −1.0 [−6.0, +4.0] from M2" | OK (values); WORDING | `mgsm-es_d2.csv`; mine 3.161, −1.00 [−6.00, +4.00]. The code multiplies the **logits** by 1.3 (`nemotron.py` L132–133): temperature 0.77, argmax unchanged. cs1.15: 2.99, −1.5 [−6.5, +3.5]. D2b: 22.5 % of masked-slot argmaxes differ between M1 and M2 | "Sharpening M1's softmax (logits × 1.3, which leaves its predictions unchanged) brings it to 3.16 …". Optionally add D2b |
| W3 | "that run is pending" | OK | H3 is pending; Limitations item 9 repeats it | – |
| W4 | "The gain also has a price outside the task …: M2 minus M0 is −0.59 chrF++ [−0.92, −0.27]" | OK (values); OVERCLAIM (causal "price of the gain"); UNSUPPORTED (scoring undisclosed) | Details in question 9: extracted span, opposite sign under the first-line cut, M1 loses more, 256-token cap | "Both adapters lose a little translation quality (M1 −0.82, M2 −0.59 chrF++ on the extracted translation, n = 962). On the first line, the cut used elsewhere, both gain, because the model opens with a label line." |

### Appendix "Fine-Tuning Details"

| # | Text | Verdict | Evidence | Fix |
|---|---|---|---|---|
| P1 | "11,587 Spanish prompts (math problems and instructions)" | OK | prompts-v1.counts: gsm8k-es 6,587 + bactrian-x 5,000 | Name the sources (GSM8K-es train translations, Bactrian-X es) |
| P2 | "A filter dropped 3,984 answers that were cut at the length cap, empty, not in Spanish or, for math, wrong" | OK | filter-v1 manifest: capped 2,191 (2,079 of them from 5,000 Bactrian-X), not Spanish 1,266, wrong 527, empty 0, too long 0 | Give the breakdown: 42 % of instruction answers hit the cap, so the kept instruction data favour short answers |
| P3 | "7,206 of the rest were used for training and 397 for validation" | OK | 7,603 = 7,206 + 397 | "of the rest" → "the remaining 7,603: 7,206 for training and 397 for validation" |
| P4 | "6.1 million tokens in all" | WRONG | See F2 | "about 2.0 million tokens per epoch (6.1 million over three epochs)" |
| P5 | "rank 32 and scale 64" | WORDING | manifest `lora_alpha` 64; PEFT scaling = α/r = 2 | "rank 32, alpha 64" |
| P6 | "attention and feed-forward projections, 49.4 million trainable parameters; 676 steps of 32 sequences, 3 passes, cosine schedule" | OK; incomplete | manifest: q, k, v, o, gate, up, down; 49,414,144; 676; 32; 3.0; cosine. Not stated: learning rate 5e-5, warmup 21, AdamW (wd 0), clip 1.0, max length 1024, bf16 base / fp32 LoRA, seed 0 | Add one line with these values |
| P7 | "M1 minimizes the masked-diffusion cross-entropy on randomly masked blocks." | OK | `losses.py`, `masks.py` | Optionally: "answer tokens only, per-sequence mask rate ~ U(0, 1), loss weighted by 1/p" |
| P8 | "M2 applies that loss to half of the blocks and, to the other half, a loss on blocks that are revealed up to a random frontier …, the states that PARD produces." | WORDING (incomplete) | "Half" holds in expectation (ρ = 0.5 per block). "A loss" is the self-speculation distillation of F4. States are teacher-forced, with f uniform in 1..31 | Specify the loss and teacher; cite fu2026nemotron §3.3 |
| P9 | "The adapters took 4.17 and 4.21 hours on one L4 GPU." | OK (approximately) | Source: vault note (secondary), VM session hours. `log.jsonl` elapsed: 4.13 h and 4.16 h | "about 4.2 hours each" or cite the logs |
| P10 | "Data size" paragraph: 1.5/3.1/4.6/6.1 M tokens; M2 +0.68/+0.80/+0.86/+0.81; M1 +0.32/+0.41/+0.45/+0.47 | OK (values); WRONG (heading and framing) | E7 CSV; mine for M2 identical. These are checkpoints at 25/50/75/100 % of one cosine-scheduled run, not runs on data subsets | Heading "Training length". Say "checkpoints of one run" |
| P11 | Wall clock 1.24, 1.48, 0.86, 0.79; "mean of two passes over the same items" | OK; incomplete | phase2-b32: 200 items / 7 batches. phase2-b1: 50 items / 50 batches. Merged output identity vs evaluated M2: 123/200 and 25/50 | Add n and the identity numbers |
| P12 | (missing) Training outcome | UNSUPPORTED by omission | `s2s3-chain.txt`: held-out masked-diffusion CE rose in both runs (M1 1.094 → 1.100, M2 1.094 → 1.106); the trainer flags both "diverged". M2's native loss fell (1.437 → 1.297) | One sentence. A reader judging "a remedy" needs to know the held-out diffusion loss did not fall [the reading that the adapters mainly sharpen confidence is a hypothesis] |

### Definition and comparability

| # | Text | Verdict | Evidence | Fix |
|---|---|---|---|---|
| D1 | Section 3 "Tokens per forward pass is the number of tokens before the end-of-text token divided by the forward passes that committed them", applied to both models | UNSUPPORTED (comparability) | See question 1 | One sentence in Section 3: "For Fast-dLLM v2 we pool tokens and passes over the items of a cell; for NLD we average the per-answer ratio, as registered for the fine-tune." Give pooled NLD values in a footnote |

## Claims no file supports

1. "6.1 million tokens of Spanish text that the model wrote itself" (line 62), "6.1 million tokens in all" (App.) and, propagated, the Introduction's "6.1 million Spanish tokens". 6.1 M is tokens processed over three epochs, prompts included.
2. "A quarter of the data" (line 73) and the appendix heading "Data size". These are checkpoints of one run.
3. "English commits the most" (Fig. 4 caption). Swahili commits more.
4. "At unchanged accuracy" / "at the same accuracy, in both languages" (Table 6 caption, line 68 heading). The registered English check gives "forgetting not ruled out".
5. "At the accuracy of AR in both" for Bengali (line 26), and the equivalence reading of "We see no language in which diffusion decoding costs this model accuracy" (line 18).
6. The reason for setting Bengali and Swahili aside in the 8-language correlation (line 29). The subset was reconstructed to match a number.
7. "The adapter helps only once merged" (line 74). A fused, unmerged implementation also runs faster than M0 at B = 32 (0.96).
8. "The gain also has a price" as a cost of the tokens-per-pass gain (line 80). M1 loses more chrF++ with a smaller gain, and the sign depends on an undisclosed scorer.
9. "A correlation of similar size" to fayyaz2026diffusion (line 31). It holds only with Telugu included.
10. "The states that PARD produces" (line 64 and App.). They are teacher-forced states with a random frontier, trained with a distillation loss toward the AR mode that the text does not mention.

## Propagation outside Section 7

These are for the leads of the Abstract, Introduction and Conclusion. I did not review those sections in full.

- **Abstract:** "matches its autoregressive mode in eleven languages". Telugu cannot be matched in any meaningful sense, and no equivalence was tested.
- **Introduction, line 33:** "6.1 million Spanish tokens … at the same accuracy". Same problems as F2 and T3.
- **Conclusion:** "the saving in forward passes shrinks in languages that cost more tokens" contradicts Section 7's "only loosely … do not claim a law".
- **Conclusion:** "a small fine-tune recovers part of it" has some support. In my computation the en − es tokens-per-pass gap narrows from 0.136 [0.087, 0.185] (M0) to 0.051 [−0.031, 0.133] (M2), a narrowing of 0.085 [0.006, 0.161]. This is exploratory and not in the paper; if the sentence stays, Section 7 should report it.

## Status of these results

All numbers in Section 7 come from RESULT files marked "descriptive only … No human has reviewed it" (nemotron ckpt-1/2, ft-es ckpt-1/2, speed phase 2). The ft-es preregistration is still "draft, not frozen" (its §1), and the human predictions were never written (§7). The appendix nonetheless says "we registered" these comparisons. Say "specified before training (draft, not frozen)".
