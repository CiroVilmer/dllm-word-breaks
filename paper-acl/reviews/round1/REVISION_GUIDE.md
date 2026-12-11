# Revision guide after round 1 (author decisions)

Written by the lead (Claude Code) after reading `SYNTHESIS.md`. It fixes the framing for every
section so the revisions agree with each other. Where a reviewer request touches something the
human author decided (title, central claims, the fine-tune in the main text), the decision
stays and the wording is brought down to what the evidence supports; the request goes to the
final report as an open objection. No human has reviewed this guide.

## Decisions that stay (do not change)

- Title. Section structure (eight sections, RQ1 to RQ4). The fine-tune stays in Section 7.
- Extractor policy: experiment 1 uses the standard extractor, NLD-3B the final-answer one;
  never claim that Fast-dLLM v2 beats or trails Qwen in English.
- Do not cut content to reach 8 pages; the lead reports the overflow. Do not add length either
  unless a reviewer item requires it: prefer replacing sentences over adding them.

## Framing, section by section

1. **Registration (X1).** One term: "registered". The account, used everywhere:
   - The frozen preregistration (2026-11-02) registered, per model and benchmark, a score
     contrast (k = 4 vs k = 1, Spanish minus English) and a word-break contrast, as a family of
     five (Fast-dLLM v2 on three benchmarks, LLaDA on two) with a corrected p-value, an
     all-subtype metric and a human-validation precondition; and grouping-rule contrasts at k = 4.
   - Before the main runs, on a held-out pilot, the checkpoint plan narrowed the decision to one
     contrast pooled over the three benchmarks with an interval rule (No if the 90% interval lies
     within the margin of 1; Yes if the 95% interval lies above zero) and changed the metric to
     non-words plus splices.
   - The pooled contrast meets the Yes rule. Because the detector has no human validation, the
     registration itself makes that label exploratory.
   - Never write "survives its test", "passes a registered test", "registered in advance" without
     these qualifiers. Short form for abstract and intro: "a contrast fixed before the main runs".
2. **RQ1 is two facts, not one.** (a) Spanish already breaks more words at one token per step
   under confidence order (2.36 vs 0.14 per 100 words). (b) Committing more tokens per step
   multiplies both rates by a similar factor (about 4.5 and 4.3; ratio of ratios near 1), so the
   absolute rise is larger in Spanish (+7.75) and the relative rise is not. Say both. The fixed-k
   setting is a probe: at the operating point (Threshold) the rise over k = 1 is small and inside
   the margin (`t37thr.*`). Report the FLORES+ score contrast (`c1.flores.*`) beside MGSM and
   IFEval; the score contrasts were registered (Q3a.1), so never write "not preregistered" for them.
3. **"Removes" (X3).** Frontier decoding reduces Spanish word breaks to near the level of the AR
   model; it does not remove them. Give the numbers (PARD 0.42, L2R 0.21, Qwen 0.17 per 100 words)
   and the remaining Spanish excess with its interval. The registered FLORES+ test finds that
   PARD breaks more words than L2R (`q1wb.flores.*`).
4. **Order as a mechanism (X9).** The human author decided that the second mechanism is
   presented in Section 5 as a finding. Present the measurements as the finding: breaks remain
   at one token per step and under one-per-word; nearly all breaks that remain under
   one-per-word fall on words with no pieces committed together (`mech.*`); frontier decoding
   brings the rate near the AR level. Present "pieces committed out of order" as the reading of
   those measurements, in those words, in every section (abstract, intro, S5, conclusion).
5. **"In the model" (X8).** Write "what remains relative to L2R". The supported statement: the
   gap is there with one token per pass (L2R), so most of it is not a cost of parallel commits;
   what frontier parallelism adds is small and uncertain (give the interaction and the share).
   "The planner" in Section 6 means PARD versus L2R only. Do not write "the planner is ruled out"
   or "lies in the model".
6. **"Joint training" (X4).** NLD-3B is compared with its own weights in AR mode; its source
   model was not run; it also starts from an AR model. Supported statement: with the weights
   fixed, diffusion decoding leaves the gap of NLD-3B unchanged within the interval. The
   converted-versus-jointly-trained reading is a hypothesis, stated once in Section 6, with the
   confounds. Remove it from abstract, table captions and conclusion as a finding.
7. **Equality language (X2).** Replace "same/unchanged accuracy", "matches", "does not move",
   "do not differ", "no more fragile", "costs nothing" with the estimate, its interval and, where
   useful, the largest loss the interval allows. Report the two registered fine-tune verdicts.
8. **Swahili (X5).** "Saves fewer forward passes outside English" is false for Swahili. Use
   "in nine of the ten other languages", name Swahili with its length-cap caveat, fix the
   Figure 4 caption.
9. **Machines (X6).** State once in Section 3 that the cells of the first experiment ran on two
   virtual machines of the same GPU type and that outputs were not compared token by token across
   them; list which cells. Repeat in one clause at the start of Section 5. Lead Section 5 with
   the same-machine contrasts (one-per-word minus placebo, minus random-paced, minus
   no-adjacent-pair), then give the contrasts against plain Top-k with the machine caveat.
10. **Fine-tune (X7 and Section 7).** Section heading without "remedy": "RQ4: Eleven Languages
    and a Fine-Tuning Pilot". Describe the data correctly (7,206 Spanish prompts with the
    model's own AR answers; unique tokens from `ft.data.tokens*`; three epochs). The "quarter"
    point is a checkpoint after a quarter of the updates. Report the registered checks and their
    verdicts, the missing threshold sweep (H3), the held-out loss, and that English gains as much.
    Credit the M2 loss to Fu et al. (the model's own paper) and Mix-FT.
11. **Two definitions of tokens per pass (X11).** Section 3 defines both: the pooled ratio (sum
    of tokens over sum of passes; experiment 1) and the mean over items of the per-item ratio
    (NLD-3B and the fine-tune, as their protocols fixed it). Section 7 names its definition and
    gives the pooled value once.
12. **Correlation.** Drop the eight-language correlation. Report the eleven- and ten-language
    Pearson values with intervals and the Spearman value (the registered statistic).
13. **Prior work (X14).** Section 5 says which parts repeat Makarov et al. and Hou and Kwok in
    English (order versus parallelism on accuracy; the frontier keeps the speed) and which are
    new (Spanish, word form, the grouping intervention). Note the size difference with Makarov
    et al. at the same setting (they report 84.8 vs 86.7 on GSM8K; we find a larger order effect
    on MGSM English, whose problems come from GSM8K) and that the rerun H2 will tell whether our
    confidence cells are low for another reason.
14. **k = 8** goes to the appendix as the registered secondary, with its loop rates.
15. **Extractors (X13).** Every table and figure that shows MGSM accuracy names its extractor.

## Mechanics for whoever edits a section

- Edit only your section file(s) under `sections/`. Do not edit `analysis/*`, `generated/*`,
  other sections, `main.tex`, `macros.tex`, `custom.bib`.
- Every number is `\N{key}` with a key that exists in `generated/registry.json` (rebuilt by the
  lead; `generated/keys_all.md` lists key, value and source). Never type a result as a literal.
  Design constants are `design.*` keys. A made-up illustrative number goes in `\ex{...}`.
  If you need a number with no key, do not invent one: write the sentence with
  `\N{TODO.short-description}` and list it in your report.
- Intervals are written `\N{x.ci}` (it prints with brackets); write "95\% interval" once per
  paragraph at most.
- Tables and figures are generated by `analysis/tables.py` and `analysis/figures.py`: do not edit
  them. Put the caption text or layout you want in your report under "Table/figure requests".
- Style: plain declarative sentences, active voice with "we" where a human acts, no em dashes,
  no rhetorical questions outside the "Question" paragraphs, no "not X but Y" flourishes, no
  intensifiers. One sentence per line in the `.tex` source. American spelling.
- Each paragraph that reports a result states: the question, what would count against the
  expected answer, the result with its interval, and the reading, marking any hypothesis as one.
- Citations: only keys in `custom.bib`; say about a paper only what `bib/*-reading.md` supports.
