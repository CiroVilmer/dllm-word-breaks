# Response, Section 7 (RQ4)

File revised: `sections/07-rq4.tex`. Words (`keys_used.py`): 748 before, 1310 after (+75%). The ten percent budget could not hold, because the items below (registered verdicts, intervals, the Swahili and Telugu diagnostics, the pooled definitions, the correlation intervals, the data description, the control that is missing) were each asked for and have no shorter form. The fine-tune part is about 42% of the section (it was about half), but it is not shorter in absolute terms. Where the lead needs to cut, the candidates are listed at the end under "If the section must shrink".

Check: `analysis/keys_used.py` reports one missing key (`TODO.nld.corr.acc.nine`). Nothing else is missing.

## A.0 recurring fixes that touch this section

| Fix | Status |
|---|---|
| X1 registration | Done. "registered" is used for: the paired AR-anchor differences (registered, no decision rule); the M2-vs-M1 check and the English check (registered, with the qualifier "protocol written before the evaluation and never frozen", Appendix A). The correlation is "predicted, with Spearman as its statistic, treated as exploratory". |
| X2 equality language | Done. Headings and sentences say "no detectable loss", "a quality loss is not ruled out", with intervals and the widest lower ends. |
| X5 Swahili | Done in text and caption (see item 3). |
| X7 fine-tune data | Done (item 2). |
| X11 two definitions | Done (item 4). |
| X13 extractor | Caption names it; text says it has no human validation, also on native scripts. |
| X14 credit | Fu et al. credited for the M2 loss; Mix-FT described as "no teacher". Fu §3.3 is NOT in `bib/group1-reading.md` (only the `losses.py` docstring backs it, `[sourced: 2607.05722 §3.3, Eq. 6-9]`). I wrote only what the docstring says: self-speculation LoRA loss, distillation toward the AR mode of the same weights. Someone must read §3.3 into the log. dParallel and d3LLM are not cited in the section (item 27). |

## A.7 items

BLOCKER and MAJOR items:

1. **B (X2, heading, English interval, Table 6 caption): done in the text.** Heading "Tokens per pass rise; a quality loss is not ruled out". The text gives the M2-vs-M1 result `ft.dtpf.m2-m1.es.*`, `ft.dacc.m2-m1.es.*`, the rule (lower end above −`ft.q.delta`, it is `ft.dacc.m2-m1.es.lo`), and the English result with its interval and the M1/M2 verdicts. The table caption and an M2 − M1 row are requested below (the generated caption still says "at unchanged accuracy").
2. **B (X7): done.** 11,587 prompts from two Spanish datasets, 7,206 training examples, `ft.data.tokens` (2.0 M) of which `ft.data.tokens.answer` (1.5 M) model-written, three epochs; "after a quarter of the updates (0.75 epochs)". The appendix still has the old "Data size" paragraph (requested below).
3. **B (X5): done.** "A smaller saving in nine of the ten other languages"; Swahili named as the exception with its ratio, its point estimate above English's (intervals overlap, so the text says "point estimate"), and the cap evidence: 55.0% PARD and 61.5% AR at the cap, 3.04 vs 1.88 tokens per pass, 13.0 vs 0.3 duplicates per 100 words (all `nld.*.sw.*`, exploratory). Caption (b) rewritten: "Swahili's high value is carried by outputs cut at the length cap". Thai is not named (the per-language list was cut to English, Spanish, Bengali; the figure shows the rest). Not done: Swahili in Table 8 flag (appendix author).
4. **B (X11): done.** The section says its tokens per pass is the mean over answers of each answer's ratio. Pooled values once: `nld.tpf.pooled.pard.{en,es,bn}` (2.33, 2.25, 1.52) and `ft.tpf.pooled.{m0,m2}.es` with `ft.dtpf.pooled.m2.es.*` (+0.68 [+0.60, +0.75]). It refers to Section 3 for the pooled definition, which the S3 author must have (check that `sec:setup` defines both).
5. **M ("remedy"): done.** Title "RQ4: Eleven Languages and a Fine-Tuning Pilot"; heading "A fine-tuning pilot"; no "remedy", "price", "slogan" wording. `\label{sec:rq4}` kept.
6. **M (what this does not show): done.** Held-out loss (`ft.val.*`, flagged hypothesis for "sharper confidence on in-domain text"), the logit-scale control, M0 at a lower threshold missing and pending, not run in Bengali, English gains as much. The estimate of ≈3.03 at τ 0.7 is not printed. The trainer's `diverged` flag is not mentioned (the rise in loss is stated; the flag is an internal rule). The registered sweep is called "that sweep is pending", without H3.
7. **M (FLORES+ tokens per pass and in-domain prompts): done.** `ft.dtpf.flores.m2.est` (+0.15); the in-domain remark ("the math prompts translate GSM8K training problems, so MGSM is in-domain"). Not done: "a fifth of the MGSM gain" (no key).
8. **M (−0.59 chrF++): done.** Both scorings, `ft.dchrf.m2.*` and `ft.dchrf.first.m2.*`, opposite signs, "we do not read its sign", and the reason (`ft.flores.labelline.m0` of `ft.n.flores` M0 outputs open with a label line). Not done in the text: M1 − M0 (`ft.dchrf.m1.*`, −0.82; first-line +1.83), the 256-token cap, the unvalidated extraction heuristic. These go to the appendix (below).
9. **M (wall clock): done.** Merged 0.86 at `ft.clock.batch`, two timed passes, identical outputs `ft.clock.merged.identical.b32` of `.n`, memory 15.9 vs 10.0 GiB; no "only once merged". Not done in the text: the fused-unmerged 0.96 (`ft.clock.fused.b32`), the 1.24 unmerged (it is only in the appendix paragraph), the active-rows effect (`ft.clock.m0active.b32`). No interval exists (two passes); the text says so.
10. **M (X14, Fu et al., "states shaped like PARD's"): done.** "masks from a random frontier to the end of the block, as PARD does"; M2 differs from M1 in masks and teacher, so M2 vs M1 cannot isolate the PARD alignment.
11. **M (X2 at the accuracy heading): done.** `nld.dacc.lo.min.nobn` (−6.0 among nine) and `nld.dacc.lo.min` (−10.0, Bengali), pooled over ten `nld.dacc.pooled10.*`, extractor unvalidated.
12. **M (Bengali "at the accuracy of AR"): done.** Removed; Bengali's interval is printed. Not done: Bengali PARD answers are longer than AR answers (323 vs 303 content tokens in the review): no key. I did not use the number.
13. **M (Telugu): partly done.** Scores and no-answer counts (`nld.noans.{ar,pard}.te`, 109 and 120 of 200). Not stated: outputs of about 50 tokens, and "extractor built for es/en": no key, and the second is not verified.
14. **M (correlations): done.** Eight-language value dropped. `nld.corr.all` and `nld.corr.ten` with `.ci`, Spearman `nld.corr.all.spearman`, `nld.corr.ten.spearman`. Reading: sign negative in both, only the eleven-language interval excludes zero and it includes Telugu. Marked exploratory in the Question paragraph and with the status of the keys. No rule for a subset is needed any more.
15. **M (Fayyaz): done.** `lit.fayyaz.r`, `lit.fayyaz.spaced`; the sign flip is explained; "too imprecise to say whether the relation is weaker". The "no control for accuracy" remark is covered by the competence sentence.
16. **M (competence confound): partly done.** One sentence with `\N{TODO.nld.corr.acc.nine}` (r of AR accuracy and tokens per pass over nine languages, reviewers: +0.96, exploratory). Not done: within-language length ratio 0.97–1.07, the 55-item check, the output-side cost correlation. No keys.
17. **M (Question paragraph): done.** Hypothesis (saving shrinks as cost grows), what would count against "no loss", and the registration status.
18. **M (M0 vs the NLD-PARD Spanish cell): partly done.** One clause: "two runs of M0 differ by −2.0 points of accuracy" (`ft.m0repro.dacc.es`). The cause is not stated (the registry note says the two runs differ in code revision and spec; the review says batch composition). Not given: `ft.m0repro.flips` (8 of 200). Needs a human to name the cause (or say it is unknown) in the table footnote.
19. **M (fewer passes are not less time): done**, with a pointer to the batch-size appendix (`app:batch`). That appendix is about Fast-dLLM v2 versus Qwen, so the sentence says "of Fast-dLLM v2". For NLD there is no timing against the AR mode.
20. **M ("recovers part of it"): not done.** No `ft.gap.*` keys exist (B31). The section no longer says anything that supports "recovers part of it": it says English gains as much as Spanish. Table 6 shows es and en before and after (2.27 / 2.40 and 3.08 / 3.13). If S8 keeps the claim, the lead needs `ft.gap.fpw.*` and `ft.gap.tpf.*`.
21. **M (Table 6): requests below.**

MINOR items:

22. Done: `ft.dwb.m2.es.*` (non-words plus splices, −0.05 [−0.14, +0.04]), the definition used by the Nemotron tables. The review's +0.01 is `ft.dwb.all.m2.es.*`, which counts all break kinds.
23. Done: AR mode, token cost, direction of the ratio, the 512 cap, the masked-diffusion loss, τ, M0 first. Not done: "merged" is not glossed (the table caption should do it).
24. Done: "AR passes are about the answer length ... so we compare the ratio". The per-language list was cut.
25. Partly: "eleven comparisons and no correction, one such interval is unremarkable" (no number: no key for 43%). Not done: Japanese cap rates (9.0 vs 6.0, 5 of 19), and the origin of the en/es cells (checkpoint 1) versus the others (checkpoint 2). Appendix.
26. Done in text for the logit scale ("constant scale on its logits, which leaves its predictions unchanged"; the number 1.3 would be a literal, there is no key). The AR identity test was removed from the main text (appendix).
27. Partly: hypothesis sentence (a more confident model should commit more). Not done: passes 109 → 85 (it is in the table), dParallel and d3LLM magnitudes, d3LLM's AUP, why PARD and not self-speculation. No keys for dParallel (256 → 30 steps), and `lit.d3llm.rank` exists but the comparison needs a human decision on how to phrase it.
28. Requests below.
29. Done.

## Table and figure requests

**Figure 4 (`figures.py`, `fig_languages`)**
- Plot Swahili as a hollow marker (or an x) and add to the legend or caption nothing else: the caption in the section already says its value is carried by cut outputs.
- Panel (b) title: "Tokens per pass" (not "Parallelism"); x label: "Tokens of the MGSM question, relative to English"; note the AR mode is 1.0 by construction.
- Panel (a): order the languages by token cost as in (b) (it already does; say it in the sidecar), add a direction cue ("AR better | PARD better"), and put the AR accuracy in the tick label (for example "Swahili (AR 10.5%)": `nld.acc.ar.<lang>`).
- Give Spanish a marker that survives grayscale (a square), and light grey for the other languages. Define the colour in the legend: Spanish and English are the pair of Sections 4 to 6.
- The caption is in `07-rq4.tex`; no change is needed in the sidecar except the marker.

**Table 6 (`tab-finetune`)**
- Caption (replace the last sentence): "Tokens per pass rise in both languages; accuracy changes by `ft.dacc.m2.es.est` `.ci` (es) and `ft.dacc.m2.en.est` `.ci` (en), and the registered check cannot rule out a loss of 5 points for M2 in English or against M1."
- Caption must define: M0 (nld without adapter), M1 (masked-diffusion loss), M2 (half of the blocks on states shaped like PARD's, with the self-speculation loss of Fu et al.); n = `nld.design.items`, τ = 0.9, batch `ft.clock.batch`; tokens per pass is the mean over items; passes and time are Spanish only; "Time" is the mean of two passes with the adapter merged, relative to M0 (one L4); "--" means M1 was not timed; the merged model matches the evaluated M2 on `ft.clock.merged.identical.b32` of `ft.clock.merged.identical.b32.n` outputs and peaks at `ft.clock.mem.merged.b32` GiB against `ft.clock.mem.m0.b32`.
- Add a row "M2 − M1" with `ft.dtpf.m2-m1.es.est/.ci` (es tokens per pass) and `ft.dacc.m2-m1.es.est/.ci` (es accuracy), and intervals in the "M2 − M0" row (`ft.dtpf.m2.es.ci`, `ft.dtpf.m2.en.ci`, `ft.dacc.m2.es.ci`, `ft.dacc.m2.en.ci`, `ft.dnfe.m2.es.ci`).
- Optional: a footnote with the pooled values (`ft.tpf.pooled.*`).
- The M0 row differs from the NLD-PARD Spanish cell (85.5%, 2.29): footnote with `ft.m0repro.acc.ft`, `ft.m0repro.acc.nemo`, `ft.m0repro.dacc.es`, `ft.m0repro.flips`.

## For the appendix (Appendix G, "Fine-Tuning Details", and others)

- Rename "Data size" to "Training progress": the four points are checkpoints of one run after 25, 50, 75 and 100% of the updates (`ft.curve.p*.epochs`), not runs on subsets. The appendix text "6.1 million training tokens" must become: 2.0 M unique tokens (`ft.data.tokens`, prompt `ft.data.tokens.prompt` and answer `ft.data.tokens.answer`), processed three times (`ft.train.tokens` = 6.1 M counts tokens processed). `ft.data.tokens.manifest` (2.16 M) also holds the validation examples.
- Data: sources (`gsm8k-es` 6,587 and Bactrian-X 5,000, from the factsheet §9 and `prompts-v1.counts.json`), the filter breakdown (capped 2,191, of which 2,079 from Bactrian-X; not Spanish 1,266; wrong math 527), kept 7,603 = 7,206 + 397.
- Training: learning rate (`ft.train.lr`), warmup (`ft.train.warmup`), max length (`ft.train.maxlen`), AdamW, `ft.train.alpha` (alpha 64), seed 0, bf16 base and fp32 adapters.
- M2 loss: LK-hybrid toward the AR-mode logits (temperature 3, top-200 union) plus cross-entropy on the saved answer (source: `losses.py` docstring, Fu et al. §3.3, Eqs. 6 to 9, once read into the log); frontier f uniform in {1, ..., 31}; states are teacher-forced; half the blocks per branch (ρ = 0.5).
- AR identity test: by construction the adapters act only in diffusion forwards (`ft.gate.ar.loracalls` = 0); the test found `ft.gate.ar.b32.identical` of `.n` identical at B = 32 and `ft.gate.ar.b1.identical` of `.n` at B = 1, for each adapter (the "96" counts 48 prompts twice).
- Training cost: the logs give 4.13 and 4.16 hours (`ft.cost.l4h.m1.loop`, `ft.cost.l4h.m2.loop`); the appendix prints the vault note's 4.17 and 4.21.
- Wall clock: add the fused-unmerged 0.96 (`ft.clock.fused.b32`), memory, the merged-versus-evaluated output differences (`ft.clock.merged.diffitems.*`), and that M0 with only the active rows decoded takes `ft.clock.m0active.b32` of the time.
- FLORES+: M1 − M0 under both scorings (`ft.dchrf.m1.*`, `ft.dchrf.first.m1.*`), the 256-token cap, the unvalidated `flores_extract.py`, M0 label-line counts (`ft.flores.labelline.*`).
- The D2 controls: `ft.tpf.m1cs115.es` (2.99) and the argmax disagreement between M1 and M2 in PARD states (22.5%, no key).
- NLD part: Table 8 should flag Swahili; add a note that the en and es cells come from Nemotron checkpoint 1 and the other nine from checkpoint 2; Japanese: 5 of the 19 PARD-only correct items have an AR output at the cap (`nld.cut.ar.ja` 9.0 against `nld.cut.pard.ja` 6.0).
- Appendix A: say the fine-tune protocol was written before the evaluation, is marked draft and was never frozen, that the human predictions were never written, and that Q4 was registered as steps (not data size).

## TODO keys

- `TODO.nld.corr.acc.nine`: Pearson r between AR accuracy and tokens per pass (`nld.tpf.pard.<lang>`) over en, es, de, fr, ru, zh, ja, th, bn (reviewer value +0.96, exploratory; `nld.corr.*` module `numbers_nemotron.py`). It is used in the correlation paragraph.
- Wanted, no TODO written (no sentence depends on them): `nld.len.{ar,pard}.bn` (323 vs 303), `ft.gap.{tpf,fpw}.*` (item 20), `ft.cs.scale` (the logit scale, 1.3).

## Open for the human author

1. **The fine-tune stays in the main text (guide), but its claims are now small.** Reviewers 7a and 8a asked for an appendix until the threshold sweep exists. I kept it and wrote it as a pilot; the missing control is stated. If the sweep shows that M0 at a lower τ reaches M2's tokens per pass at similar accuracy, the section's second half has no result left.
2. **Which M0-versus-Figure-4 cause to print.** The registry says code revision and spec; the reviewers say batch composition. The section prints only the difference.
3. **Fu et al. §3.3** has to be read into `bib/group1-reading.md`. Until then the sentence on the M2 loss rests on the code docstring.
4. **"Registered" for the fine-tune checks.** I wrote "registered check" and then "a protocol written before the evaluation and never frozen". If the lead decides on "draft protocol" (E10), change those two sentences.
5. **Spearman.** The nemotron registration named it for the cost relation; I say the relation "was predicted, with Spearman's coefficient as its statistic" and call it exploratory. Appendix C.2 row 22 says Pearson replaced Spearman; both are reported, so the deviation is not hidden, but the wording must agree with Appendix A.
6. **Page budget.** The section grew by about 560 words (counter), mostly the registered verdicts, interval reporting and the Swahili caveat. See below.

## If the section must shrink

In order of least loss: (a) the Spearman values and the Fayyaz sentence (about 55 words); (b) the Telugu sentence, keeping only "we drop Telugu from the figure" with a pointer to the eleven-language appendix (35 words); (c) the wall-clock sentence (45 words, the table caption can carry it); (d) the FLORES+ sentence (60 words, move to the appendix and keep one clause); (e) the two runs of M0 (12 words, to a table footnote); (f) the pooled values for the three languages (25 words, to a footnote).
