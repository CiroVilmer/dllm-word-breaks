# ARR review R1: masked and block diffusion decoding

Reviewer profile: masked and block diffusion LMs and their decoding (samplers, unmasking order, parallel decoding, KV caching, few-step distillation and fine-tuning for speed).

## 1. Paper Summary

The paper asks whether the planner of a diffusion LM damages word form more in Spanish than in English, and why. The main model is Fast-dLLM v2 7B, with its AR source Qwen2.5-7B-Instruct as control; NLD-3B and LLaDA-8B are secondary. A rule-based detector (dictionaries, Zipf frequency, splice rules) counts malformed words, reported next to MGSM, FLORES+ and IFEval scores. Under confidence order, Spanish breaks 2.36 words per 100 at one token per step against 0.14 in English. A fixed k = 4 multiplies both rates by about 4.4, so the pre-specified absolute contrast is +7.75; under the deployed Threshold rule it is +0.16. A rule that keeps the pieces of a predicted word in separate steps lowers Spanish breaks against a placebo, 61% of k = 1 Spanish breaks fall on words committed out of order, and frontier planners (L2R, PARD) bring breaks close to the AR level. Fast-dLLM v2's Spanish MGSM gap is already 10 to 15 points wider than Qwen's under L2R; NLD-3B shows no such widening. An 11-language NLD-3B comparison and a LoRA fine-tuning pilot close the paper.

## 2. Summary of Strengths

1. **Good controls.** The AR control shares the tokenizer and the starting weights, and NLD-3B compares two modes of one set of weights. The grouping rules have a count-matched control and a placebo at matched pace (1.805 vs 1.810 tokens per pass, Table 10).
2. **A language axis on the order-by-parallelism design.** The paper adds languages to the 2x2 design of Makarov et al.; the k = 1 result (Spanish breaks with no parallel commit) is useful to anyone designing samplers.
3. **Candid reporting.** The paper reports the k = 8 reversal, the failed PARD-vs-L2R FLORES+ test, which machine ran each cell, relative and absolute contrasts, and the detector's false-alarm floor on AR text. The authors' number checker reports PASS.
4. **Relevant side results.** Under Threshold, Spanish gets fewer tokens per pass than English (1.71 vs 2.44 on MGSM). At batch size 16, Fast-dLLM v2 runs at 0.69 of the AR model's speed in Spanish (App. D).

## 3. Summary of Weaknesses

**W1. The title and abstract credit parallel decoding with what the data attribute mostly to commit order.**
- At k = 1, with no parallel commits, confidence order gives 2.36 Spanish breaks against 0.21 for L2R (Table 9: −2.14 [−2.51, −1.82]).
- Threshold adds only +0.17 [−0.18, +0.50] over k = 1, and its Spanish-minus-English rise is +0.16.
- At k = 4 the rise multiplies both languages alike (ratio 1.05 [0.64, 1.67]), and at k = 8 the sign reverses.

Only the fixed-k probe, which the authors call "not a deployed decoder" (Limitation 2), supports the title. An absolute contrast grows with the base rate when both languages are multiplied by the same factor, so +7.75 measures Spanish's higher k = 1 rate times the dose, not a Spanish-specific sensitivity to parallelism.
*Fix:* retitle around confidence-ordered commits, lead the abstract with the k = 1 and order results, report the relative contrast as co-primary, and present k = 4 as a stress test.

**W2. The word-break detector is unvalidated and behaves differently in the two languages.**
- No word has a human label, although the preregistration required precision and recall of at least 0.80 before reading the contrast. The sheets drawn on 11 November were never labelled.
- Coverage differs: 88.0% of Spanish and 55.5% of English multi-token words are checked.
- On Qwen text, the false-alarm floor per multi-token word is about 8 times higher in English (3.91 vs 0.48). This matters for every ratio and every comparison near the floor (PARD vs L2R, frontier vs AR, M0 vs M2).
- The closest prior work (Xu and Cai) human-verified its positives.

*Fix:* label the 300 words already drawn and report precision per language at k = 1 and k = 4; for recall, add a random sample of checked words.

**W3. The confidence-order cells may be depressed, and key contrasts cross machines.**
- The English Threshold MGSM cell is 73.0, against 84.8 that Makarov et al. report for the same model and window. On the frontier the gap is 3 points (83.5 vs 86.7); on confidence order it is 12, which prompt or item differences do not explain.
- The decoder was matched to the official code only for Threshold at batch size 1. The main runs use batch size 16, and only 4/48 Spanish and 14/48 English Threshold outputs stay identical between batch sizes 1 and 16.
- The order steps and the interaction (−8.5 [−16.0, −1.0]) compare cells run on VM1 and VM2. If the Threshold cell is about 10 points low, "parallelism costs accuracy only under confidence order" falls.

*Fix:* rerun Top-k at k = 1 and Threshold on MGSM on VM2, and at batch size 1.

**W4. The order mechanism is under-tested, and its definition misses the case in Figure 1.**
- In Figure 1, "con" on the right is committed at pass 5 and leaves two slots for a three-token word. That break comes from right context fixing the slot count, not from the same-step independence described in lines 37-42.
- Because "out of order" is defined within a word (line 379), a word written left to right after its right neighbour counts as in order, so the 60.8% may understate order.
- The split is confounded with confidence.

*Fix:* (a) From the existing traces, count breaks in words whose right neighbour was committed before the word was complete, and compare out-of-order and in-order words at matched confidence. (b) Intervene: run confidence order at k = 1 with a within-word left-to-right constraint.

**W5. A matched τ is not matched parallelism.** At τ = 0.9, Spanish commits 1.71 tokens per pass and English 2.44 (MGSM), so the Threshold null compares the languages at different parallelism. The deployable question is whether Spanish breaks more at matched tokens per pass.
*Fix:* sweep τ for Threshold and PARD in both languages on Fast-dLLM v2 and plot breaks and accuracy against tokens per pass, as Table 14 does for NLD-3B. This, not k = 4, should be the headline evidence.

**W6. RQ3 rests on unvalidated extractors and one benchmark.**
- The extra gap is +10.0 or +15.0 depending on the extractor, and the extractors disagree on 27/200 English outputs.
- Spanish number formats are unchecked: a last-number extractor reads "1.500" as 1.5.
- The FLORES+ extra gap disappears once preambles are handled. On IFEval, Table 7 implies an extra gap of about +5 that is not reported.
- The NLD-3B L2R-vs-AR change (−1.5 [−7.0, +4.5]) speaks against the third hypothesis for that model; the paper should say so.

*Fix:* count number formats per model, hand-check about 50 Spanish disagreements, and report IFEval with its caveat.

**W7. The fine-tuning pilot does not support a speed contribution.**
- The protocol was never frozen, both registered checks fail, and the gain appears in English too.
- M0 at τ = 0.7 nearly matches M2's tokens per pass, with accuracy we cannot distinguish.
- On the Table 14 frontier, M1 and M2 coincide (3.15/83.5 vs 3.08/84.0; 3.54/81.0 vs 3.55/80.0), so the PARD-shaped loss adds nothing detectable at matched tokens per pass.
- Sharpening M1 by s = 1.3 reproduces M2's tokens per pass, consistent with self-distillation that sharpens confidence.
- The adapter as evaluated runs 1.24 times slower than M0, and the merged copy matches it on only 123/200 items.

*Fix:* report the frontiers with intervals, add a temperature-sharpened M0 as a training-free baseline, or move the pilot to the appendix.

## 4. Comments, Suggestions and Typos

- **Cut first, to make room for W2, W3 and W5:**
  1. the fine-tuning pilot (keep two sentences plus Appendix G);
  2. the NLD-3B data census in Section 6;
  3. the LLaDA rows of Table 2 (non-standard setting, a quarter of the items);
  4. Figure 4b and the Spearman paragraph, down to one sentence.

  Keep "Relation to earlier work": it discloses the gap behind W3.
- **Loops are damage too.** 28.3% vs 16.7% of samples loop at k = 4, and 80.3% of Spanish samples at k = 8. Report the loop rate per language, and cite Mask-Predict (Ghazvininejad et al., 2019) on repetitions under parallel prediction.
- **Tokens per pass is defined two ways:** a ratio of sums without the prefill and block-closing passes (Fast-dLLM v2), and a mean of item ratios (NLD-3B). State the definition in every caption.
- **Clarity:**
  - Section 4 gives 1.59 tokens per pass for Threshold in Spanish and Table 3 gives 1.71; say which is pooled.
  - "similar factor": with a ratio interval of [0.64, 1.67], write "indistinguishable".
  - The Section 5 heading "parallelism costs accuracy only under confidence order" is too strong: the English interaction is [−8.0, +0.0], and the cells ran on different machines.
- **Related work:**
  - Missing: CoDiLA (Hersche et al., 2026) on multi-token words; LSP (Li et al., 2026), a stable-prefix remedy close to PARD; Peng et al. (2025) and Kim et al. (2025) on AR throughput overtaking dLLMs as the batch grows.
  - For the fine-tune: d3LLM, trajectory self-distillation, COPSD.
  - Note that Hou and Kwok already report PARD near leftmost unmasking on Fast-dLLM v2 in English.
- **Figures and tables:** Figure 4b axis says "commited". Figure 2 lacks intervals for the k = 2 points. Table 8's right block is missing "+" signs.
- **References:** protect capitals ("Lora", "dparallel", "Fast-dllm", "Parallelbench", "Dapd", "Nvidia nemotron"); write "NLLB Team et al." for "Team et al.".
- **Abstract:** it holds about 15 numbers, and it calls the contrast "fixed before the main runs" without saying it is read as exploratory.

## 5. Scores

| Score | Value | What would raise it by one point |
|---|---|---|
| Soundness | 3 | detector precision from the drawn sheets, a machine-matched rerun of the confidence-order cells, and the τ sweep |
| Excitement | 3 | reframe around order and show the mechanism (W4) |
| Overall Assessment | 3 (Findings) | the above plus a corrected title and abstract |
| Reproducibility | 3.5 | |
| Reviewer Confidence | 4 | |

Reasons:
- **Soundness:** careful paired design, but the cross-language headline rests on an unvalidated, asymmetric detector, and the confidence-order cells are unexplained against prior work.
- **Excitement:** this is the first multilingual evidence on word form under dLLM planners, diluted by the fixed-k framing and a weak RQ4.
- **Reproducibility:** the settings are given in detail, but outputs depend on batch composition and no release is stated.

## 6. Limitations and Societal Impact

The section is adequate and unusually candid. It should add:
- the 8-fold higher English false-alarm floor;
- what a depressed confidence-order cell would change;
- greedy decoding only;
- one main dLLM with one window.

Speed-oriented decoders can quietly degrade non-English output while English benchmarks look fine. The wall-clock pilot (Spanish slower than AR at batch size 16) deserves a sentence.

## 7. Ethical Concerns

None serious.
- **AI assistance:** the PDF discloses that an AI assistant drafted the plans and an agent ran the jobs. The checklist should also cover AI help with the text and code.
- **Licences:** none is stated for the benchmarks, Bactrian-X, GSM8K or the models.
- **Data and release:** say who translated the GSM8K training problems, and whether code, outputs, the detector and the adapters will be released.

## 8. Questions for the Authors

(* = the answer could change my score)

1. \* Does a batch-size-1 Threshold run on the English MGSM items approach 84.8? How do Table 9's order and interaction rows change?
2. \* What is the detector's precision per language on the drawn sheets, at k = 1 and k = 4?
3. \* How many Spanish outputs per model use a decimal comma or a dot thousands separator, and how are they scored?
4. What share of breaks falls in words whose right neighbour was committed first (the Figure 1 case)?
5. Fast-dLLM v2 keeps the AR token shift, so a token whose left neighbour is masked is predicted from a mask state. Does LLaDA-8B (no shift, as far as I know) show the same out-of-order excess?
6. Given Table 14, what does M2 add over M1? Did you sharpen M0?
7. Is Wu et al.'s next-token control (Qwen2.5-7B-Nemo-FT) public? It would separate your first two hypotheses for the wider gap.
