# Response, Section 3 (Experimental Setup), round 2

Word count (`keys_used.py`): before 1071, after 1113 (+3.9%). The guide says not longer; the
required additions (pilot, registered-metric value, IFEval parallelism, determinism, two
definitions of tokens per pass, passes per answer, item/pair/cell, NLD training stages) needed
about 150 words, and I cut about 110 (see "Cut"). The remaining 42 are for the human author to
accept or to cut (candidates at the end). No human has reviewed this response.
All `\N{}` keys resolve (`keys_used.py --values`: 37 keys, none missing).

## ARR review

| Item | Status |
|---|---|
| N1 BLOCKER "frozen" | Done. Registration paragraph says "the preregistration approved on 2 November, whose header still reads draft". The same phrase is still in S4 l.24 and 68 and in the `tab:contrast` caption (not my files). |
| N2 BLOCKER `tab:k28` caption | Not my section (appendix table). Request below. |
| N3 MAJOR k = 8 hypothesis, non-repeated-word row | Not my section (appendix `tab:sens`). Nothing in S3 states it. |
| N4 MAJOR metric change without its result | Done. Registration gives the contrast on the kept metric (`t37.pooled.*`) and on the all-subtype metric of the preregistration (`t37all.pooled.*`, +13.92 [+9.24, +18.53]). |
| N5 MAJOR IFEval not parallel | Done in S3: "IFEval\_es instruction lists differ ... in 64 of 541 prompts, so IFEval pairs are not parallel" (`ifeval.es.difflists`, `ifeval.es.prompts`; Appendix C). The unreported IFEval sensitivity without language and length instructions is not S3's. |
| N6 MAJOR recall-bias direction | Not in S3 (RQ1 and appendix). Not done here. |
| W1 tipping-point bound | Not done: needs a computation and is not an S3 sentence. |
| W6 cost: "passes per answer" | Done: defined in Cost (mean over items of all passes, including the pass that encodes the prompt; checked against the `nld.nfe.*` note, `nfe_total`). Passes per word is no longer defined in S3 (see Cut). |
| MINOR Statistics density, "family of five" | Done: split into Statistics and Registration; decision rule first, history second. "Family of five" and the Holm detail are dropped (Appendix A has them). |
| MINOR "so IFEval weighs most" | Done: "a ratio of sums, so IFEval, with the longest outputs, weighs most in pooled rates". |
| MINOR l.59 rationale | Done: "because a split word needs at least two pieces". |
| MINOR add Spanish counts 6 and 17 | Not done: I cut the extractor-disagreement sentence from S3 (Cut). Limitations 4 and S6 carry the counts. |
| MINOR l.9 "not specific to one model" | Done: "shows on subsets whether the Spanish excess of Section 4 appears in another model family". |
| MINOR App items (truncation both registered and exploratory; "relevance threshold"; LLaDA interval in App C; Limitations 1 Zipf 2.0; Limitations 5) | Not my files. |
| Would move: batch-identity counts to Appendix D | Done: counts removed from S3, one clause points to Appendix D (the table is `tab:batchid`). |

## Evidence review

| Item | Status |
|---|---|
| N1 BLOCKER pilot sentence | Done. "A pilot of 50 pairs per benchmark, held out of every reported number, gave the variance for the power calculation; we fixed the caps before it and the batch size by a memory check, and changed the metric after it." Checked against preregistration sec. 5.8 and 7 (pilot held out; variance for the SDE) and the reviewer's file references. I did not re-open `deviation-log.md` or `checkpoint-0/RESULT.md`. I did not repeat the reviewer's "audited the detector on the pilot outputs", which I could not verify. |
| N2 BLOCKER "frozen" | Done, same as ARR N1. Not written as "unchanged since then" (the guide's wording is "approved on 2 November ... headed draft"). |
| N3 MAJOR tokens-per-pass definition | Done. `numbers_nemotron.py` and `items.py` show that every `nld.tpf.*` T2 key, including Top-k `nld.tpf.k2/k4.*`, is the mean over items of `n_content / nfe_to_last_content` (forwards up to and including the one that revealed the last content token). S3 now states this for NLD-3B and the fine-tune, and notes that for Top-k it also counts passes that commit no answer token. The pooled ratio of sums (`nld.tpf.pooled.pard.*`) is not used in S3. I did not recompute the reviewer's 1.85/3.43 figures. The first-experiment definition ("passes that committed those tokens") is unchanged and unverified by me. |
| N4 MAJOR label exploratory | Done: "The checkpoint plan labels it Yes with an unvalidated metric, the preregistration makes it exploratory without a passed validation, and we follow the preregistration." Appendix A ("Both documents ... make the contrast exploratory"; "The code applies the plan") still contradicts this and needs the same fix. |
| N5 MAJOR batch composition | Done: determinism paragraph gives the two NLD-3B runs (`ft.m0repro.flips`, `.n`, `.dacc.es`), "made under different code revisions and batch composition" (guide item 12; the registry note says they differ in git_sha and spec). Sign: second run minus first, as the key prints (-2.0). |
| N6 first experiment / fine-tune undefined | Done: Models names the three experiments. |
| N7 "each as a family of five", "change" for the score contrast, IFEval exclusion | Partly: the exclusion stays in Word breaks; the family detail is cut with the Holm clause (Appendix A holds it). |
| N8 truncation set | Done by cut: the 45.8/30.0 sentence is removed from S3. S4 l.34 prints them without naming the set (1,625 word-break pairs; 46.6/31.1 on all 1,653). |
| N9 "48 MGSM pilot items" | Done ("on MGSM pilot items" was replaced by the Appendix D pointer; the counts left S3). |
| N10 "by default" | Done. |
| Cost: swap passes per word for passes per answer | Done. |
| Biderman citation partly closed | Unchanged. The text only says "the standard extractor of the evaluation harness ... use it by default". |

## Newcomer review

| Item | Status |
|---|---|
| N1 BLOCKER "frozen" | Done. |
| N2 MAJOR Statistics buries the rule | Done, with the accurate label rule instead of the proposed "none exists, so exploratory" (the checkpoint plan does not say that). Terms removed: family of five, corrected p, all-subtype (now named with its value), Yes rule (defined first), margin (defined: 1 break per 100 words). "Dated files of our repository, not a public registry" appears as "a dated file of our repository"; the proposal's "not a public registry" is not stated (Open). |
| N3 MAJOR determinism one-sided | Done: the replicate, one clause on what it shows ("one machine repeats itself" was dropped to save words; the sentence reads "gave 400 of 400 identical outputs, and the batch size also changes outputs"), and the NLD-3B run difference. |
| Item / pair / cell | Done in Benchmarks. |
| l.62 | Done. |
| Cost swap, "prefill" | Done ("the pass that encodes the prompt"). |
| "dose" | Done ("the same k is a different share of the masked positions a step can choose from"). |
| l.9 | Done. |
| l.48 batch size account | Done (one account: a memory check). |
| l.41 truncation duplicates S4 | Done (cut). |
| Zipf gloss | Not done: costs words. Candidate if the author accepts +8 words. |
| Proposed opening paragraph | Not done: about 70 words. |
| Table 3 tokens-per-pass column mixes definitions | Not S3's; request below. |

## Cut (from S3)

- Truncation shares at k = 4 (45.8/30.0); S4 carries them.
- Qwen extractor disagreement sentence (27 of 200, 79.0 to 89.5); Limitations 4 and S6 carry it, Appendix C has the table.
- "As a reference level, Qwen has 0.17 ... 0.24" sentence; S4, the abstract and Appendix repeat it.
- Passes per word definition (appendix-only measure; its caption defines it).
- Batch-identity counts (to Appendix D).
- "pilot ... set the token caps and the batch size" (wrong).
- The description of what the extractor takes ("the boxed number or else ..."), "with step-by-step reasoning and no examples", "NVIDIA", the Holm / per-benchmark preregistration detail.

## Table and figure requests

- `tab:k28` caption (appendix, ARR N2): "The pooled and IFEval contrasts are negative at k = 8; MGSM and FLORES+ stay positive."
- `tab:contrast` caption and S4 l.24, l.68: replace "frozen preregistration" with "the preregistration approved on 2 November".
- Table 3 (tokens per pass): add a note that the NLD-3B values are means over items of per-item ratios, with the passes up to the last answer token as denominator.
- `tab:models` caption already matches S3.

## For the appendix

- Appendix A: remove "Both documents ... make the contrast exploratory" and "The code applies the plan" (evidence N4); fix "frozen" lines.
- Appendix C or `tab:sens`: the non-repeated-word row (ARR N3), the IFEval sensitivity without language and length instructions (ARR N5), the tipping-point bound (ARR W1).
- Appendix D: keep the batch-identity table; S3 now only points to it.

## TODO keys

None.

## Open for the human author

1. Length: S3 is 42 words over. Cheapest cuts: the "(\nld with \pard on Spanish MGSM)" parenthetical, the footnote host, "never wall-clock time (Appendix D)".
2. Whether S3 should say that the plans are dated files of our repository and not a public registry (newcomer N2 asks; the checkpoint plan sentence says "a dated file of our repository" only).
3. The first-experiment tokens-per-pass denominator ("passes that committed those tokens") is as in the old text; I did not verify it against the first-experiment loop.
4. Table 2 lists \nld under RQ1 (Section 4) while S3 now says the first experiment is \fdv, \qwen and \llada. Confirm the grouping against Appendix A's naming of the experiments.
5. The "No was out of reach" sentence rests on the evidence reviewer's arithmetic (90% interval wider than 2); S3 does not print the interval width.
