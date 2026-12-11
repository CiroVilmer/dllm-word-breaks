# Response, round 2, Section 2 (Background and Related Work)

Word count (`keys_used.py`): 1172 before, 1171 after. Keys: 16 before, 16 after, none missing. Added keys: `lit.nld.stage1`, `design.fd.subblock`. No longer used here: `lit.pard.vsconf`, `lit.pard.l2rgap` (Section 5 still uses them), `lit.fdv2.tokens` is kept.

## ARR reviewer

- N1 (MAJOR, NLD training): done. Last paragraph: AR stage `lit.nld.stage1` billion, then joint stage `lit.nld.stage2` billion, "stated for its family" (the log says the figures are family-level). The opening paragraph now says "AR training and then ... AR and diffusion objectives jointly". The 45B SFT figure (`lit.nld.sft`) is not added: see Open.
- N2 (credit Xu and Cai in Section 4, own English count in Limitation 1): not done here. It is Section 4's and Section 8's text. The 3.7% and 8.7% counts are the reviewer's own computation and have no registry key.
- N3 (Table 1 axis names): done. Rows "One" and "Several ($\tau = 0.9$)" under "Tokens per step"; columns "Confidence order" and "Frontier order"; $k = 2, 4$ moved to the caption; "L2R (one)" removed. The worked example uses the reviewer's confidences (0.95, 0.93, 0.60, 0.97), so the four planners commit four different sets.
- N4 (citation wording): Kim et al. done as "on Sudoku and on code and math with LLaDA", then cut (see Cut). Ni et al. done: "restricting LLaDA-Instruct to left-to-right order tends to raise Pass@k on math and code". d3LLM: "use English data only" (the log supports English training data, not its evaluation data). Vu et al.: "often generates text in the wrong language". Xu et al.: Dream-7B-Instruct and ASSET named.
- N5 (self-speculation): done in Section 2 (the opening paragraph names the three modes). Why Section 7 uses PARD: not mine.
- N6: CoDiLA is no longer called a position filter (the grouping-rule sentence says "those decoders", the three that avoid dependent positions; the CoDiLA clause itself was cut). Fertility definition replaced by the share of words split into two or more tokens (Rust et al. measure fertility). cobbe2021gsm8k cited at the Makarov numbers. kocabay2026diffutron not added: it is a Turkish MDLM and the log shows no relation to our claims; no free place for it. Fayyaz wording: Section 2 says "does not hold quality fixed"; Section 7's "without an AR control" is Section 7's to align.
- W12 (entries "not read"): not done, it concerns the round-1 response file.
- Cut suggestions (l.41, l.62, l.69): l.41 reduced to a clause; l.62 definition replaced; l.69 kept in short form (Section 7 owns the detail).

## Evidence reviewer

- M1: done, as N1. Not added: the 45B SFT figure (not clear which checkpoint is ours).
- M2 (Ni et al.): done, using only what `group2-reading.md` supports (Pass@k, math and code). The "competitive at k = 1" statement is from the PDF and not in the logs, so it is not used; see Open.
- R31 and m2 ("repeat their square"): done: "We run the same two choices on MGSM in English and Spanish and add word form as an outcome". Their window 8 has only two of the four cells and their data is GSM8K, so "same square" is gone.
- m1 (Kim): done, then cut. m3 (Su): "retains substantial multilingual ability". m4 ("only at the frontier"): now "only from the frontier". m5: done. m6: "We know of two studies"; Lee's count described as "a proxy rather than a verified label"; the caption's "parallel decoder of Fast-dLLM v2" removed with the caption sentence (see Cut).
- m7 (error in `round1-additions.md`) and the d3LLM and Su-multilingual-table log entries: logs are not mine; the lead should fix them.

## Newcomer reviewer

- N1 (MAJOR, "keeps the speed"): done: "keeps most of the tokens per forward pass" (Makarov report tokens per pass).
- N2 (MAJOR, tokenization confound in Limitations): not done here, Section 8's text. Section 2 keeps "in our design tokenization stays tied to the language".
- N3: done (vocabulary: "tokens per step: one or several" and "order: confidence or frontier", as in the first columns of Section 5's square table). The Makarov effects are defined in parentheses (frontier minus confidence order; several minus one token per step). The "averaged over the other choice" clause was cut. L53 "adaptive order" became "choosing the order during decoding", then cut with the Kim sentence.
- N4: done (worked example, as above).
- N5: done: "when the frontier itself fails".
- N6: done: window defined as "the current window of masked positions (for Fast-dLLM v2, a sub-block of 8 tokens)", and at the Makarov numbers "the default window of 8 tokens".
- N7: done in part: grouping rules defined in the Planners paragraph ("forbid some positions from sharing a step"); "placebo that moves word starts one token to the right" and "count-matched control that commits as many tokens at random" (guide item 4; no "pace control"). "Position filters" no longer used.
- N8: done: Makarov first in the Order paragraph, the long sentence split, "repeat their square" removed.
- N9: done: "Our two converted dLLMs"; NLD-3B expanded at first use. "A decoding rule" at l.6 kept (planner is defined next paragraph). Share of multi-token words: done, no table reference (no label known for it).
- Proposed opening: tried (about 60 words) and then removed to stay within the word budget; its content is in the Planners paragraph. See Cut.
- #1 to #14 of round 1 not named above: no change needed.

## Cut (words removed to pay for the fixes)

1. Opening lead paragraph (Earlier work finds ... is open), about 60 words: the Planners paragraph and Section 5 carry it.
2. "The predictions of one step are independent of each other ..." (Sahoo et al.): the Failures paragraph still says "independent predictions".
3. The history of non-autoregressive translation reduced to one clause; Ghazvininejad et al. (repeated tokens) dropped.
4. CoDiLA's clause ("name multi-token words among the structures that break") and the CoDiLA sentence tail: Hersche et al. cut from this paragraph. The citation remains in the bibliography.
5. Li et al. (longest stable prefix) sentence cut.
6. Hou and Kwok's 4.4 and 0.5 sentence cut here (Section 5 states it with the same keys).
7. Kim et al. sentence (adaptive order helps).
8. "which they call a double multilingual tax".
9. Table 1 caption sentences: "\thr is the parallel decoder of \fdv; \ltr and \pard commit only from the leftmost masked position", and the explanation of the two columns.
10. Fertility definition.

## Open for the human author

- Whether to restore the opening lead paragraph (result of earlier work first, newcomer proposal) by paying with other cuts: the section is at its word ceiling.
- NLD training: the 45B-token joint SFT is stated for the instruct models; whether our checkpoint is the instruct one has to be checked (vault note `2026-12-01-training-data-nemotron-fastdllm.md`) before adding `lit.nld.sft` anywhere. The 1,000B and 300B figures are stated for the model family, not for the 3B alone.
- Ni et al.: the PDF (Fig. 3) says arbitrary order is competitive in single-shot (k = 1) settings, which the logs do not hold; the paper cites them only for Pass@k. Add the sentence to `group2-reading.md` if the author wants it said.
- Hou and Kwok and Li et al. are cited less often now; check that every key of `custom.bib` still used elsewhere (`li2026lsp`, `hersche2026codila`, `ghazvininejad2019maskpredict` are no longer cited anywhere).
- Section 4 (credit Xu and Cai for the English expectation), Section 7 (one wording for Fayyaz, why PARD is the comparison mode) and Section 8 (Limitation on tokenization; cite Makarov and Hou and Kwok in practice 3) need their own edits.
- Table and figure requests: none (Table 1 is hand-written in this file). TODO keys: none. For the appendix: none.
