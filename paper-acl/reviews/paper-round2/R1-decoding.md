# Review R1 (decoding): "Parallel Decoding in Diffusion Language Models Breaks More Words in Spanish than in English: Causes and Remedies"

Reviewer profile: masked and block diffusion LMs and their decoding (samplers, unmasking order,
parallel decoding, KV caching, few-step distillation).

The draft has about 14 pages of main content, well over the 8-page limit; I review the content and
list cuts in Section 4.

## 1. Paper Summary

The paper asks whether dLLM decoding rules ("planners") damage word form more in Spanish than in
English, since Spanish words split into more tokens. With Fast-dLLM v2 7B and its AR source
Qwen2.5-7B-Instruct as control, an unvalidated dictionary-plus-frequency detector counts malformed
words per 100 on MGSM, FLORES+ and IFEval. Under confidence-ordered Top-k, Spanish already breaks
2.36 words per 100 at k = 1 (English 0.14, AR about 0.2); at k = 4 the Spanish rate rises +7.75 more
than the English one, but both rates scale by a similar factor, and under Threshold (τ = 0.9) the
contrast disappears. An order × tokens-per-step square, after Makarov et al. (2026), puts the
frontier decoders (L2R, PARD) near the AR level. At k = 2, forbidding same-word co-commits lowers
Spanish breaks by 4.73 against a placebo, and a descriptive count proposes within-word commit order
as a second mechanism. Later sections show a 10–15 point wider Spanish MGSM gap after conversion
even under L2R, compare NLD-3B's PARD with its own AR mode in eleven languages, and report a LoRA
pilot that raises tokens per pass.

## 2. Summary of Strengths

1. It fills a real gap: word damage from dLLM decoding had been measured only in English (Xu and
   Cai; Lee and Choi). Same items in two languages, with an AR control that shares tokenizer and
   initial weights, is the right design.
2. Separating tokens per step from commit order, and testing the same-word mechanism with a
   shifted-boundary placebo and a count-matched random control, is more careful than most planner
   papers. The monotone link between co-committed share and break rate across arms (Table 24) is
   convincing.
3. The k = 1 result is the most interesting one for the decoding community: at one token per step,
   confidence order inside an 8-token sub-block breaks about ten times as many Spanish words as L2R
   with the same weights (2.36 vs 0.21), a cost of order freedom that accuracy does not show.
4. Reporting is unusually candid: deviations, sensitivities, adverse registered results,
   false-alarm floor.
5. Useful side findings: Threshold self-throttles in Spanish on MGSM (1.71 vs 2.44 tokens per pass),
   and Spanish reaches wall-clock parity with AR at a smaller batch than English (Table 23).

## 3. Summary of Weaknesses

**W1. The order effect crosses machines, and the confidence-order cells disagree with published
numbers.** Every order step of Table 4 compares VM 1 (Top-k, Threshold) with VM 2 (L2R, PARD,
Qwen2.5-7B). At the same window of 8, Makarov et al. report 84.8 (Threshold) and 86.7 (PARD); here
English is 73.0 and 83.5. Your PARD − Threshold English step, +10.5 [+5.0, +16.0], excludes their
+1.9 at that window; Section 5 instead compares signs with their window-128 effects, which is not the
matched comparison. PARD is near their number and Threshold about 12 points below, which points at
something specific to the VM 1 cells (code revision, batching, cache, numerics; the released check
report suggests the two groups also come from different checkpoints). These decoders are fragile:
only 4 of 48 Spanish Threshold outputs survive a change from batch 1 to 16 (Table 22). The
word-break order effect (−2.13) and the paper's causal story rest on the same comparison, and the
planned rerun excludes Threshold and k = 1. *Fix:* rerun Top-k k = 1 and Threshold on the second
machine with the frontier cells' code revision, and run Threshold at batch 1 on English MGSM, where
your loop matches the official generate. Their tokens per pass are also higher (2.85 and 2.78
against 2.44 and 2.25); reconcile prompt and cap too.

**W2. The title says "parallel decoding"; the evidence says confidence order.** Your decomposition
shows k = 4 multiplies both rates by a similar factor (ratio 1.05 [0.64, 1.67]), Threshold leaves the
contrast inside the margin (+0.16), and the language-specific excess exists at one token per step.
Redefining "parallel decoding" to include k = 1 (abstract; lines 050–053) departs from standard use
and hides the best result. "Remedies" overstates: frontier decoding is the proposal of Hou and Kwok
and of Makarov et al., ONE-PER-WORD shows no detected accuracy gain, and the fine-tune does not
target word form. *Fix:* retitle around commit order, lead with k = 1, present fixed k as a stress
test.

**W3. Beyond same-word co-commits, the mechanism is untested, and your counts point elsewhere.**
From Appendix E, per 100 Spanish multi-token words, out-of-order words break at 28.5 (k = 1) and
32.4 (ONE-PER-WORD, k = 2), in-order words at 4.0 and 10.2. By my arithmetic about 70% of the extra
breaks that ONE-PER-WORD leaves over k = 1 fall on in-order words with no co-committed pieces. The
within-word definition cannot see the Figure 1 failure (right context committed first, too few
slots), so "order is a second mechanism" is not what the counts show. *Fix, mostly from existing
traces:* (a) count breaks whose right neighbour was committed before the word's last piece, against
unbroken words; (b) report which piece is committed first in out-of-order words (an inflectional
suffix such as -ción or -ada would tie the effect to Spanish morphology, not only token count);
(c) use sub-block size as a dose of order freedom at k = 1 (sub-block 1 equals L2R; Xu and Cai find
Fast-dLLM v2 conflicts rising with sub-block size); (d) run the two k = 1 arms Appendix E describes.

**W4. The metric is unvalidated, and on FLORES+ it reads the wrong text for some decoders.** The
sheets exist but are unlabelled; precision is a few hours' work and belongs in the paper. The
detector reads FLORES+ from the first line only (App. B), and Table 19 shows that line is a preamble
in 7.8% (k = 1), 15.9% (L2R) and 31.2% (k = 4) of Spanish outputs, so on the largest benchmark (962
of 1,625 pairs) cells mix translations and boilerplate at decoder-dependent rates. Recompute breaks
(and Table 13's chrF++) on the extracted translation. Cheap checks: run the detector on Xu and Cai's
human-verified Fast-dLLM v2 outputs if available (my rough conversion of their 8.08% of short ASSET
outputs gives at least 0.4 breaks per 100 words, against your English 0.15 under Threshold, a hint
of low English recall); and add a detector-free complement, such as the share of word-internal
tokens outside Qwen2.5-7B's top-k, which would also cover Chinese, Japanese and Thai.

**W5. One operating point per decoder, hence no planner frontier.** One τ, one window and one batch
size per model; the registered matched-cost frontiers were not run. Planner claims need breaks and
accuracy against cost: a τ sweep for Threshold and PARD per language. Cost accounting changes across
experiments (ratio of sums without prefill and block-commit forwards, then mean of ratios), and the
excluded forwards are real compute against AR. Intervals omit numerical run variance (the NLD-3B
rerun moved 2.0 points); rerunning a few cells with permuted batches would bound it for few-point
contrasts such as the −8.5 interaction.

**W6. Sections 6–7 are not about planners and are weaker.** The conversion gap's causes are
untested. NLD-3B is trained to align its diffusion predictions with its AR mode, so PARD matching AR
accuracy is close to its training target and says little about diffusion decoding in general. In
the fine-tune, rescaled M1 logits reach M2's tokens per pass and the M0 τ sweep is missing: the
pilot shows confidence sharpening (as in dParallel), not a remedy.

## 4. Comments, Suggestions and Typos

- **To reach 8 pages (priority order):** (1) fine-tune pilot and Table 6 to the appendix or cut;
  (2) eleven languages to one paragraph plus Appendix F; (3) Section 6 to the decomposition and
  Table 5, with conversion hypotheses, preamble rescoring and extractors in Appendix C; (4) the
  registration narrative of Sections 3–6 to one sentence plus Table 8; (5) the exposure/coverage
  paragraph to two sentences; (6) Table 2 into text.
- The abstract carries about fifteen numbers and several hedges per sentence; three numbers and one
  caveat would read better. Same for the findings list of the introduction.
- Missing related work: Longest Stable Prefix (Li et al., 2026), which snaps prefix commits to
  delimiters to avoid mid-word commits, the closest word-aware frontier decoder; CoDiLA (Hersche et
  al., 2026), which names multi-token words as the failing structure; Zhong et al. (2026) on realized
  parallelism and order; mask-predict (Ghazvininejad et al., 2019) for repetitions under parallel
  prediction (the k = 4 and k = 8 loops); remasking and revocable decoders as candidate remedies.
- State: whether the approximate sub-block cache was on in the main runs; padding and block
  alignment across rows in batches; that L2R as "PARD with τ = 1.0" uses a strict inequality (bf16
  confidences can round to 1.0); why LLaDA-8B decodes one cap-long block, not semi-AR blocks.
- Figure 1 shows NLD-3B at k = 4; a main-model example at k = 1 would illustrate the headline.
  Figure 2a lacks intervals at k = 2. Table 4 mixes MGSM-only tokens per pass with pooled breaks.

## 5. Scores

- Soundness: 2.5
- Excitement: 3
- Overall Assessment: 2.5
- Reproducibility: 3
- Reviewer Confidence: 4

Soundness +1: within-machine rerun of k = 1 and Threshold (W1) and detector precision (W4).
Excitement +1: reframe around commit order with the sub-block dose (W2, W3c). Overall +1: both,
plus the cuts to 8 pages.

## 6. Limitations and Societal Impact

The section is candid. Missing: single τ, window and batch size per model; numerical run variance
outside the intervals; FLORES+ breaks read from the first line; NLD-3B's mode-aligning objective;
and that an AI agent launched the jobs (only in Appendix H). No societal risk beyond the usual.

## 7. Ethical Concerns

None about harm. The PDF discloses that an AI assistant drafted the plans and an AI agent ran the
jobs, but says nothing on AI help with writing, which the ARR checklist asks for. It states no
licences for MGSM, FLORES+, IFEval, IFEval_es or the four models, and no release plan for code,
outputs, traces or annotation sheets. The registration files sit in a private repository; an
anonymized snapshot with commit hashes would make the dates checkable. The released number-check
report (which passes) labels the machines with personal first names, which breaks anonymity.

## 8. Questions for the Authors

1. (*could change score*) Were the Top-k and Threshold cells run with the same code revision,
   prompt rendering, cache setting and batching as the L2R, PARD and Qwen2.5-7B cells?
2. (*could change score*) What does Threshold score on English MGSM at batch 1? Can you rerun
   Top-k k = 1 and Threshold on the second machine?
3. (*could change score*) What precision does the detector reach on the drawn sheets?
4. Does the k = 1 Spanish excess grow with sub-block size and vanish at sub-block 1?
5. In out-of-order Spanish words, which piece is committed first, and how often was the right
   neighbour committed before the word's last piece?
6. Do FLORES+ break rates change on the extracted translation, and does the k = 1 excess persist
   with the sub-block cache off?
