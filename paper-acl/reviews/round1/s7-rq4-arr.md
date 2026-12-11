# Section 7 (RQ4: Eleven Languages and a Remedy): ARR review, round 1

**Summary (five lines)**
1. The eleven-language comparison against NLD-3B's own AR mode, with the same weights, is new. The reading logs show no dLLM paper that compares languages against an AR control. This half should stay.
2. Its headline, "the accuracy of the AR mode, in every language", treats intervals of ±4.5 to ±7 points as equivalence, with no margin stated. Telugu sits at the floor and Swahili is mostly truncated, yet the abstract still says "eleven languages".
3. The forward-pass reading is confounded with model competence and truncation. Swahili's top value of tokens per pass comes from truncated outputs, which also makes the Figure 4 caption wrong. The 8-language correlation subset was picked to match an earlier value, and the comparison with Fayyaz et al. is selective.
4. The fine-tune is not a "remedy". Its key control is missing, and the authors' own counterfactual puts M0 at τ 0.7 near M2's tokens per pass. Neither registered verdict is reported, and both contradict the heading "at the same accuracy, in both languages". The data size is misdescribed, and the M2 loss is credited to Mix-FT, although it is the self-speculation LoRA loss of Fu et al.
5. Recommendation for this section: major revision. Keep the eleven-language part with honest bounds and controls. Cut the fine-tune or move it to an appendix as a pilot until the threshold curve (H3) exists.

## Scores (this section)

| Criterion | Score | One-line reason |
|---|---|---|
| Soundness | 2.5 | The numbers are correct (spot-checked), but four readings go beyond them: equivalence, cause of the saving, "similar size" r, and the "remedy". |
| Contribution relative to related work | 2.5 | The AR-anchored multilingual comparison is new (about 3.5 on its own). The fine-tune adds little over Fu et al. §3.3, d3LLM and dParallel, and the closest of these is not credited (about 2). |
| Experimental design | 2.5 | One model, one task, n = 200 per language, and a 512-token cap that binds in two languages. Token cost is measured on inputs. The fine-tune has no threshold curve and one seed. |
| Handling of limitations | 3.0 | "What this does not show", the Telugu and Swahili caveats and the multiplicity remark are good. But the registered verdicts are missing, the data size is misdescribed, and the headings overrule the caveats. |

## What the section does well

- It uses one set of weights in two modes, so the AR anchor removes the model as a confound. This is the right design for the question, and it is what Fayyaz et al. lack (reading log, group3, row `fayyaz2026diffusion`: "no AR run and no quality matching").
- It reports paired intervals per language and says plainly that one interval in eleven excluding zero is unremarkable. The chance that at least one of 11 independent 95% intervals excludes zero under the null is 0.43.
- It says what the fine-tune does not show. It reports the D2 confidence-scaling control, which undercuts its own M2-vs-M1 story, and it reports the FLORES+ cost.

## Weaknesses, most damaging first

### W1. "A remedy" is not supported by the evidence in the files

Five separate problems:
- **The key control is missing, and the authors' own estimate says it may erase the result.** `specs/paper_gaps/preregistration.md` §4 estimates, from the recorded traces, that M0 at τ 0.7 reaches about 3.03 tokens per pass, against 3.08 for M2 at τ 0.9 [hypothesis there, one-step counterfactual, calibrated at τ 0.9]. The estimate is 3.45 at τ 0.6. If M0 at a lower threshold reaches M2's tokens per pass at similar accuracy, the "remedy" is a threshold choice.
- **D2 points the same way.** M1 with its logits scaled by 1.3 reaches 3.16, at −1.0 [−6.0, +4.0] points of accuracy from M2. A cheap change to the decoder reaches the same point.
- **The held-out loss did not improve.** The fixed-mask validation loss rose for both adapters: 1.0942 → 1.0996 (M1) and → 1.1062 (M2) (`results/ft-es/training/logs/s2s3-chain.txt`, both flagged `diverged=True`). Three epochs over the model's own greedy outputs may simply sharpen its confidence on in-domain text. A sharper confidence is exactly what a threshold decoder turns into more tokens per pass. The paper does not mention this.
- **The gain is mostly specific to the task.** The training prompts are 6,587 GSM8K-train problems in Spanish plus 5,000 Bactrian-X instructions. MGSM is drawn from the GSM8K test set, so it is in-domain. The paper argues "the gain is not specific to Spanish" from English MGSM. The more relevant boundary is the task. On FLORES+ en→es, tokens per pass rise only from 1.516 to 1.669, M2 − M0 = +0.153 [+0.140, +0.167] (`results/ft-es/checkpoint-2/RESULT.md`), about a fifth of the MGSM gain. The paper reports the chrF++ cost of this run but not its tokens per pass.
- **It does not remedy the problem the section found.** The section shows that the saving is smallest in Bengali (tokens per pass 1.51, pass ratio 0.70). The fine-tune was trained on Spanish, where NLD-3B's deficit against English is small (2.29 against 2.43). It raised English by almost as much (+0.72 against +0.81).

**Change.** Retitle the section "RQ4: Eleven Languages with the Same Weights". Drop "remedy" from the section title, the paragraph heading, the paper title ("Causes and Remedies"), the abstract ("gains tokens per pass from a small fine-tune") and the conclusion ("a small fine-tune recovers part of it"). Either (a) move the fine-tune to an appendix as "a pilot", or (b) keep it only once H3 exists, and only if M2's accuracy–tokens-per-pass curve lies above M0's. In both cases, report the FLORES+ tokens per pass next to its chrF++, and the held-out loss.

### W2. The registered verdicts of the fine-tune are not reported, and the headline contradicts them

Appendix A says "For the fine-tune we registered the comparison of M2 with M1 in tokens per pass and the English check against M0." The section reports neither outcome:
- **Q2 (M2 − M1, the registered main question).** Tokens per pass +0.34 [+0.28, +0.40]; accuracy 0.0 [−5.5, +5.0]. The registered rule (δ = 5 pp) gives `more_tpf_quality_loss_not_ruled_out` (`results/ft-es/checkpoint-1/RESULT.md`, Q2 table).
- **Q3 (English, M2 − M0).** −2.0 [−6.0, +2.0]. The registered rule gives `forgetting_not_ruled_out` (same file, Q3 table).

The heading "Tokens per pass rise at the same accuracy, in both languages" and the Table 6 caption "at unchanged accuracy" state the opposite of the rule the authors registered, and the English interval is not printed anywhere. In addition, `specs/ft_es_experiment/preregistration.md` is marked "draft, not frozen", and the two human prediction lines were never written. "Registered" therefore needs a qualifier.

**Change.**
- Add one sentence after line 70: "Our registered comparison, M2 against M1, gives +0.34 tokens per pass [+0.28, +0.40] at 0.0 accuracy points [−5.5, +5.0]. By our registered rule (a loss of at most 5 points), a quality loss is not ruled out. In English, M2 − M0 is −2.0 [−6.0, +2.0], and our rule does not rule out forgetting."
- Reword the heading to "Tokens per pass rise; accuracy changes by less than our intervals can resolve".
- Fix the caption the same way, and add an M2 − M1 row with intervals to Table 6.
- In Appendix A, write: "the analysis plan of the fine-tune was written before its evaluation (the file is marked draft; no human predictions)".

### W3. "The accuracy of the AR mode, in every language" reads a failure to detect a loss as equivalence

The registration for NLD-3B has "no decision labels" (Appendix A), and no equivalence margin is stated, so the heading is a decision label without a rule. With n = 200, the paired intervals admit losses of 5.5 to 6.0 points in English, Spanish, German, Russian and Chinese, and of 10.0 points in Bengali. Two of the eleven languages carry no information on decoding: Telugu, at 2.5% and 3.0%, and Swahili, with 61.5% of its AR outputs and 55.0% of its PARD outputs at the cap (`T4_length_cuts.csv`; the text gives only the PARD figure). Yet the abstract and the introduction say "matches its autoregressive mode in eleven languages". Line 26 says Bengali's pass ratio is "at the accuracy of AR", although its interval is [−10.0, +4.0].

What the data do support is a pooled statement. My recomputation from `results/nemo-a-mgsm/items.csv` and `results/nemo-b-mgsm11/items.csv` gives a mean PARD − AR over the ten languages without Telugu of +0.50 points [−1.20, +2.20]. It resamples the 200 problems jointly across languages, 10,000 resamples [exploratory, not reviewed by a human]. Without Japanese the mean is −0.11 [−1.83, +1.61].

**Change.**
- Heading: "No language shows a loss against the AR mode."
- After line 18, add: "The intervals exclude a loss larger than 6 points in every language but Bengali (10 points). Averaged over the ten languages, PARD − AR is +0.5 [−1.2, +2.2] (exploratory)."
- Give Swahili's AR truncation rate next to the PARD one.
- In the abstract, introduction and line 26, replace "eleven languages" and "at the accuracy of AR in both" with "in the nine languages where the model's outputs are usable" and "with no detectable accuracy difference".

### W4. The language dependence of the saving is confounded with competence and truncation, and Figure 4's caption is wrong

- **Swahili.** It has the highest tokens per pass of all languages (2.52, above English's 2.43), because its truncated outputs commit fast. On its 90 non-truncated PARD outputs, Swahili commits 1.88 [my recomputation, exploratory]. The caption's "English commits the most" is therefore false for the plotted panel. Line 24 silently leaves Swahili and Thai out of the ordered list.
- **Competence.** Across languages, AR accuracy tracks tokens per pass better than token cost does. Over the nine languages without Telugu and Swahili, r(AR accuracy, tokens per pass) = +0.96, against r(token cost, tokens per pass) = −0.65. Over the paper's own eight-language set, the two are +0.85 and −0.40 [my recomputation, exploratory, ecological, n ≤ 9]. Thai, which "breaks the trend", has high cost and high accuracy (73%). A threshold decoder commits more where the model is more confident, so a language the model handles poorly saves fewer passes whatever its tokenization.
- **What holds up.** Within each language, PARD and AR outputs have nearly the same length (PARD/AR token ratio 0.97 to 1.07), so the pass ratio is not an artefact of output length. The ordering of languages by tokens per pass also survives when only items both modes answer correctly are kept (en 2.47, es 2.32, fr 2.18, de 2.18, ru 2.12, zh 2.14, ja 1.97, th 2.23, bn 1.58 on 55 items). The paper could report both checks in one sentence.
- **Input-side cost.** The x-axis measures token cost on the questions. The mechanism of the paper concerns output words. Spanish answers are shorter in tokens than English ones (240 against 297 under AR), so input cost does not describe the outputs. On the space-delimited languages, output content tokens per letter-word correlates −0.80 with tokens per pass over en, es, fr, de, ru and −0.86 when Bengali and Swahili are added. This measure counts math tokens in the numerator, it is my recomputation, n is tiny, and it is exploratory. It is better motivated than input cost and less confounded with competence among the five European languages, whose AR accuracy runs from 76 to 90%.

**Change.**
- Caption (b): "Among languages with usable outputs, English commits the most and Bengali the fewest; Swahili's high value comes from outputs cut at the length cap."
- Report Swahili's tokens per pass on non-truncated outputs.
- Add the AR-accuracy correlation next to the token-cost one.
- Conclusion: replace "the saving in forward passes shrinks in languages that cost more tokens" with "the saving varies by language and is smallest in Bengali; with one model and one task we cannot tell token cost from how well the model knows the language".

### W5. The correlation paragraph is not yet honest in three places

1. **The subset was found by value, not by rule.** `analysis/numbers_nemotron.py` lines 73–74 say: "'eight' is the only 8-language subset of the 11 whose Pearson r rounds to −0.40 (checked over all 165 subsets)". The outline (`2026-12-09-paper-outline.md` §7 P3) gives "−0.40 with 8" without naming the eight languages, so the subset appears to have been reconstructed from the value. The text gives no reason for setting Bengali aside. Bengali's low tokens per pass survives removing its truncated outputs (1.49 on 154 items), so it is not an artefact.
2. **No intervals.** With 8 to 11 points, Fisher 95% intervals are −0.66 [−0.90, −0.09] (11), −0.44 [−0.84, +0.26] (10) and −0.40 [−0.86, +0.43] (8). "Weak" cannot be told from "strong" or from zero; "imprecise" is the honest word.
3. **The comparison with Fayyaz et al. is selective.** The reading log gives r = +0.65 between reference tokens per word and passes per 100 tokens, over the 20 languages written with spaces, for DiffusionGemma on translation. Here x is input token cost relative to English, y is tokens per pass, and the 11 languages include Chinese, Japanese and Thai. "A correlation of similar size" holds only for −0.66, the value that includes Telugu, which the section itself says carries no information. "No control for accuracy" applies equally to this correlation: accuracy across these languages runs from 3% to 90%, and the AR anchor controls accuracy within a language, not across languages.

**Change.**
- State one rule before any r, for example: "we set aside languages where more than 20% of outputs reach the cap in either mode (Swahili, Bengali) or where the extractor finds no answer in most outputs (Telugu)". Then report r with its interval under that rule and under no exclusion.
- Rewrite line 31: "Fayyaz et al. report r = +0.65 between tokens per word and passes per token over 20 space-delimited languages with another model and task. Our variables and languages differ, and our estimate is too imprecise to say whether the relation is weaker."
- Fix the related-work sentence (line 191–193 of the compiled text): "compare languages at matched accuracy" should read "compare each language's diffusion decoder with the AR mode of the same weights". Languages are not matched in accuracy.

### W6. The training data and the data-size curve are misdescribed

- "6.1 million tokens of Spanish text that the model wrote itself" is the number of tokens seen over three epochs, prompts included (`methods-factsheet.md` §9: "Training tokens (prompt + target): 6,135,703 over 676 steps"; 676 × 32 ≈ 3 × 7,206). The unique data is about 2.0 million tokens, and the model wrote only the targets.
- "A quarter of the data, 1.5 million tokens" is the checkpoint at 25% of the updates of the same run (step 169, about 0.75 epochs). It is not a run on a quarter of the data: by then the model has seen about three quarters of the unique examples, partway through a cosine schedule. The Appendix "Data size" paragraph has the same problem.

**Change.**
- Line 62: "on 7,206 Spanish examples, about 2.0 million tokens including prompts, whose answers the model wrote in AR mode, for three epochs".
- Line 73: "After a quarter of the training updates (0.75 epochs), M2 already has +0.68 of its +0.81".
- Rename the appendix paragraph "Training progress".

### W7. Prior work: the M2 loss is not credited, and the gain is not placed against the methods it resembles

- **The loss.** `src/dllm_planners/training/losses.py` says: "The PARD-branch loss is NVIDIA's self-speculation LoRA loss, unchanged except that CE and the first error j* use the saved target ... [sourced: 2607.05722 §3.3, Eq. 6–9]". The section cites only Mix-FT ("in the spirit of"). Mix-FT fine-tunes "with no teacher" (reading log), while M2 distills the AR mode's logits (KL and TV at temperature 3 on the top-200 union) on frontier states. The closest prior work is therefore Fu et al.'s own LoRA on the same model, and the reading log for Fu et al. did not cover §3.3.
- **M1 against M2.** M2 differs from M1 in two ways: the PARD-state masking and a soft-label teacher term that M1 lacks. Even with the curve, M2 against M1 cannot isolate "PARD alignment".
- **Magnitudes.** dParallel reports 256 → 30 steps on GSM8K (8.5×) and d3LLM "up to 10×", both on English math or code data, against fixed-step baselines; d3LLM uses LoRA rank 256. Here the gain is 1.36× in tokens per pass over an adaptive baseline (2.27 → 3.08). These reference points differ, and one sentence should say so, so that readers neither dismiss nor inflate the result.
- **The fair comparison.** What the paper calls "the fair comparison", the accuracy–parallelism curve from a threshold sweep, is d3LLM's AUP construction (reading log: "By sweeping this threshold ... obtain multiple parallelism-accuracy pairs"). Cite it there.

**Change.**
- Line 64: "M2 adds, on half of the blocks, the self-speculation loss of Fu et al. (2026, §3.3) on states revealed up to a frontier and masked to its right; that loss also matches the AR mode's output distribution."
- Read Fu et al. §3.3 and their LoRA result on the 3B into the reading log before citing it.
- Add one sentence placing the gain against dParallel and d3LLM, as above.
- Cite `qian2026d3llm` for the threshold-sweep curve.

### W8. Does the fine-tune belong in this paper?

As written, no. The title promises remedies for broken Spanish words, and PARD already removed those (Section 5). The fine-tune does not change word breaks (Spanish MGSM 0.220 → 0.229 per 100, `ft-es/checkpoint-1/RESULT.md`). It is not shown to target anything Spanish-specific, and it uses about 0.6 page plus Table 6 of an 8-page paper whose eleven-language part lacks the controls in W3 to W5.

One analysis in the files would connect it to the thesis: the Spanish–English gap before and after tuning, paired by problem. My recomputation from `results/ft-es-c1-mgsm-{es,en}/items.csv` [exploratory, not reviewed by a human]:
- forward passes per word, Spanish/English ratio: 1.270 [1.238, 1.303] for M0 against 1.165 [1.129, 1.202] for M2, a change of −0.105 [−0.141, −0.069];
- Spanish − English tokens per pass: −0.136 [−0.184, −0.084] against −0.051 [−0.132, +0.031], a change of +0.085 [+0.009, +0.161].

This is the only sense in which the tuning helps Spanish more than English, and the paper does not report it. It is still subject to W1: a lower threshold on M0 might narrow the gap too.

**Change.** Either move the whole fine-tune to an appendix ("A pilot: training for the decoder") and use the space for W3 to W5, or keep it with the Spanish–English gap as the reported result, labelled exploratory and conditional on H3.

### W9. The wall-clock numbers need three qualifiers

The 0.86 ratio comes from a `merged-bf16` variant (`results/ft-es/speed/phase2-b32/`):
- Its outputs are identical to those of the evaluated M2 on only 123 of 200 items, and its accuracy is 85.5% against 84.0%.
- Its peak memory is 15.9 GiB against 10.0 GiB for M0, because merging keeps a second copy of the adapted weights so that causal passes stay on the base weights (`nemotron_lora.py`).
- The ratio is the mean of two passes, with no interval.

For scale, decoding only the active rows makes M0 itself take 0.49 of its time (same file), a larger effect than the fine-tune.

**Change.** Add a footnote to line 74 and Table 6 that gives all three facts. Use a fine-tune-specific registry key for the batch size; line 74 now cites `nld.design.batch`, which is the Nemotron experiment's config.

### W10. Section 7 never mentions the extractor, although it fails in one of the eleven languages

The final-answer extractor was written for the LaTeX endings of Spanish and English. In Telugu it finds no final answer for 109 of 200 AR outputs and 120 of 200 PARD outputs, and in Bengali for 11 and 12 [my count from `items.csv`, column `mgsm_final_answer`]. Telugu's outputs are also very short, about 50 content tokens. The 2.5% and 3.0% therefore describe extraction and degenerate outputs, not arithmetic.

**Change.** Line 20: "In Telugu the extractor finds no answer in more than half of the outputs, which average about 50 tokens; the comparison says nothing about decoding."

## Smaller points

- "Saves fewer forward passes outside English" (abstract, introduction) is too broad. Swahili's ratio equals English's (0.42), and Spanish's is 0.45. Say "a smaller share in most languages, least in Bengali (0.70)".
- In absolute terms Spanish answers need fewer passes than English ones (108 against 125 under PARD), because they are shorter. Say once that the pass ratio, not the count, is the comparison.
- Line 66: "96 of 96 AR outputs" counts 48 prompts twice, once per adapter, and identity holds by construction, since the adapter is disabled in causal forwards (0 LoRA calls). Write: "By construction the adapters act only in diffusion mode; a test confirmed identical AR outputs for both adapters (48 of 48 each)."
- FLORES+ −0.59 chrF++ falls under the 1-point relevance threshold that Section 6 applies to L2R against PARD. Use the same yardstick: "a small cost, below the threshold we used in Section 6".
- Japanese +6.0: 5 of the 19 items that only PARD answers correctly have an AR output cut at the cap (AR truncation 9.0% against 6.0%). One clause.
- The English and Spanish cells come from the Nemotron experiment's checkpoint 1, where Spanish and English were batched together. The nine other languages come from checkpoint 2. Outputs depend on batch composition (Appendix D), so say this once.
- Figure 4(a) separates English (open circle) from the rest, but in grayscale Spanish (filled blue) looks like the gray points. Use a distinct marker.

## Questions for the author response

1. What equivalence margin would justify "matches the AR mode"? Will you report the pooled PARD − AR over languages, with problems resampled jointly?
2. What rule sets Bengali and Swahili aside, and was it fixed before r was computed? The registry note says the subset was identified by its r value.
3. Is tokens per pass explained better by AR accuracy, or by the model's mean confidence, than by token cost? What is Swahili's value on non-truncated outputs?
4. Why are the outcomes of the registered Q2 (M2 vs M1) and Q3 (English) not reported? Both automatic verdicts say a loss is not ruled out.
5. What does M0 reach at τ 0.7, 0.6 and 0.55 (H3)? If M0 at a lower threshold matches M2's tokens per pass within 2 accuracy points, what claim about the fine-tune remains?
6. The fixed-mask validation loss rose for both adapters. How do you tell learned parallelism from sharper confidence on in-domain text?
7. Tokens per pass on FLORES+ rise by +0.15 against +0.81 on MGSM. Is the gain a property of math answers rather than of Spanish?
8. Is the 1.5-million-token point a separate run on a quarter of the data, or the 25% checkpoint of one three-epoch run?
9. M2's frontier-state loss is the self-speculation LoRA loss of Fu et al. §3.3. How does your gain compare with theirs on the same model, and why is Mix-FT the cited precedent?
10. The timed merged M2 differs from the evaluated M2 on 77 of 200 outputs and uses 59% more peak memory. Which accuracy goes with the 0.86 time ratio?

## Number spot-checks (all OK against the source files)

`nld.dacc.*` (T6), `nld.tpf.pard.*` and `nld.nfe.*` (T2), and `nld.cut.pard.sw` (T4) match the CSVs cited in `registry-used.md`, and my per-item recomputation reproduces every accuracy, tokens-per-pass and pass value of the appendix table. Likewise `ft.tpf.*`, `ft.dtpf.*`, `ft.dacc.*`, `ft.dchrf.*`, `ft.tpf.m1cs13.es`, `ft.clock.*` and `ft.curve.*` match `results/ft-es/checkpoint-{1,2}/RESULT.md` and `results/ft-es/speed/phase2-b32/speed.csv`. The problems are in what the sentences around these numbers say (W1 to W10), not in the numbers. The Fisher intervals, pooled differences, non-truncated values, competence correlations and Spanish–English gap changes above are my recomputations, made with `C:\Users\cirov\AppData\Local\Temp\claude\s\256818131664\scratchpad\s7_checks.py` and short inline scripts. They are exploratory, and no human has reviewed them.
