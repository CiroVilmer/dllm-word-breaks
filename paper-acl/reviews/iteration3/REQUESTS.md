# Iteration 3: the author's requests and the decisions closed with him (2026-12-10)

Written by Claude Code at the end of the session that produced the 8-page version. The requests
are Ciro's, translated; "Closed" items were discussed and agreed with him. No human has reviewed
the paper's numbers or analyses. State before this iteration: `_backup/2026-12-10-v4-after-second-iteration/`.

## Closed decisions

1. **"Exploratory" labels.** Ciro finds the repeated "(exploratory)" heavy and asked what it
   means (answered: an analysis decided after seeing the data, against one fixed before the runs).
   Proposal, not yet confirmed by him: state it once in Section 3 ("every analysis is exploratory
   except those we mark as registered") and mark only the registered ones in the text, removing
   the other tags. Apply it, and tell him it was applied as proposed.
2. **Fine-tune framing (more focus, Section 7 and Conclusion).** Headline: a small fine-tune
   (2.0 million tokens, about 4 L4-hours per adapter) raises tokens per pass in Spanish from 2.27
   to 3.08 (+0.81 [+0.74, +0.88], 36%) with no detectable accuracy change (+0.5 [-4.0, +4.5]).
   Do NOT say "specialise to a language": English, unseen in training, gains +0.72 [+0.66, +0.79]
   (2.40 to 3.13). "Recovering the gap" means the difference in tokens per pass between Spanish
   and English in the untuned model (2.27 vs 2.40), English being more confident: after tuning,
   Spanish (3.08) is above untuned English (2.40); the Spanish-English difference goes from 0.13
   to 0.05. Mechanism to state: tuning raises confidence, and PARD commits more when confident.
   Ciro does not want the "no M0 at a lower threshold" caveat in the main text: the threshold
   sweep exists now (gap run H3) in the main checkout, `reports/paper_gaps/` (PDF, README,
   `data/raw_results.csv`) and `results/paper-gaps/`, `results/ft-es/checkpoint-3/`,
   `results/ft-es-c3-tau/`, `results/gap-h3-ftes-rep/`. Read it, register its numbers, report it
   in Appendix G with one pointer from Section 7, and let its result decide what Section 7 says
   (if M0 at a lower threshold matches M2, say so plainly). Keep in the main text: MGSM is
   in-domain for the training prompts; the two registered checks and their verdicts.
3. **Did NLD-3B's training see other languages?** Ciro is confident it did, and says we have
   access to one of the training datasets named in the Nemotron paper and saw other languages in
   it. Our reading log (`bib/group1-reading.md`, note 6) says the paper does not describe
   training languages. Find evidence (the paper's dataset references 21, 22, 24; dataset cards;
   any note in `vault/` or `literature/` of the main checkout; a language-ID sample like the one
   in Appendix C for the Fast-dLLM v2 data). If found, state it with its source; if not, state it
   as a hypothesis. For Fast-dLLM v2 we have direct evidence: 0 of 1,600 sampled records of its
   public source dataset are Spanish.
4. **FLORES+ and the fine-tune.** Say that the gain transfers little to translation, a task
   absent from the training data (tokens per pass +0.15, chrF++ -0.59 on the extracted
   translation). The -16.0 chrF++ of PARD against AR for NLD-3B is measured with the first-line
   scorer on outputs that mostly open with a line announcing the translation: do not read it as
   worse translation. Support "speed depends on the task" with a citation: check
   `fayyaz2026diffusion` in the reading logs first ("Diffusion Language Models Change Speed
   Across Tasks and Languages").
5. **NLD-3B under fixed k (new, two sentences in Section 7 plus an appendix table).** MGSM
   accuracy es/en: AR 86.0/90.5, L2R 86.5/89.5, PARD 85.5/89.5, k = 2 82.5/85.5, k = 4 71.0/80.0;
   gap en-es 4.5, 3.0, 4.0, 3.0, 9.0 (intervals at k = 4 overlap); Spanish word breaks per 100
   words 0.08, 0.16, 0.21, 1.06, 2.78. Keys `nld.acc.<dec>.<lang>`, `nld.wb.mgsm.<dec>.<lang>`.
   It degrades less than Fast-dLLM v2, but k = 4 in a block of 32 is a lighter dose than in a
   sub-block of 8 and the extractors differ: say "degrades less", with that caveat.
6. **Where the space comes from.** The second paragraph of related work in Section 2 and the
   simplification of Section 6. The paper must stay at 8 pages.
7. **Figure 2** stays where it is. Float placement is tuned last, when the text is stable: no
   float before its first mention, and each within one page of it.

## Requests to apply (no discussion needed)

- **RQ2, "What remains: commit order"**: not well explained. Rewrite so a reader follows: what
  remains after one-per-word, what "out of order" means, what we counted, what we conclude (a
  hypothesis).
- **RQ2, "Committing from the left"**: drop "; the tokens that PARD commits together lack it".
  Continue instead with: the written left context keeps word form, so a left-to-right planner
  that allows parallelism, like PARD, commits several tokens per pass and keeps word breaks low;
  add a short pointer that Section 7 shows PARD staying level with its AR mode across languages.
  Keep the hypothesis wording and that PARD breaks more words than L2R on FLORES+.
- **RQ3, "The gap is there with one token per pass"**: hard to follow, too many numbers. Keep the
  decomposition (3.5 already in Qwen, +15.0 with L2R, +1.5 more with PARD) and what it means.
- **RQ3, the NLD-3B paragraph**: first say it was trained for diffusion on far more data; then
  that it also keeps an AR mode trained on those data, which gives a clean comparison between
  its modes; then the language evidence of decision 3. Drop "keeps the AR objective beside the
  diffusion one" from the first sentence.
- **RQ3, three hypotheses**: state the first one directly: the conversion most likely saw little
  or no data in other languages (0 of 1,600), and contrast with NLD-3B if decision 3 finds
  evidence (here or in the NLD-3B paragraph, whichever reads better).
- **RQ4, M1 and M2**: introduce them as two models trained to separate the effect: one on
  Spanish text with the standard loss, one that also trains on the states PARD sees.
- **RQ4, "Forward passes"**: explain it better.
- **RQ4, second fine-tune paragraph**: too many numbers and intervals; lead with the gain
  (decision 2) and keep few numbers.
- **Conclusion**: one or two sentences on the fine-tune result.
- **Figures and tables**: review the position of every float against its first mention.

## Mechanism (same as this session)

Back up first (`_backup/<date>-v5-...`). Edit by hand; after each section run
`python analysis/keys_used.py sections/<file> --values`, then `latexmk` and
`python analysis/layout_report.py`: the Conclusion must end on page 8, and every added sentence
is paid with a cut in the same pass. Then reviewers on the changed text (a loss audit against the
backup, an evidence and consistency check, a final check of main text against appendix; the
briefs used this session are quoted in `reviews/cut8/*.md` headers and in the session log), fix
what they mark as must-fix, and finish with three fresh whole-paper judges in ARR form
(`reviews/PAPER_REVIEWER_BRIEF.md`): no judge has scored the 8-page version yet.
