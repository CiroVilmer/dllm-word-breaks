# Iteration 3: what was taken from the three reviewers, and what was not

One pass, filtered (Ciro, 2026-12-10: no review loops; no reviewer may reopen a decision or add
bulk). Reports: `loss-audit.md`, `evidence.md`, `final-check.md`. Rule: accept real errors
(contradictions, wrong scope or number, broken pointers, undefined terms) and what a closed decision
in `REQUESTS.md` requires; reject what reopens a decision or adds content the claim does not need.
Written by Claude Code; not reviewed by a human.

## Applied

Main text (each paid by a cut in the same pass; the Conclusion ends on the last line of page 8):
- Conclusion and introduction: say plainly that a lower threshold on the untuned model comes close
  in tokens per pass with no detectable accuracy difference (decision 2); "MGSM" scope added.
- Section 7: M0 defined ("M0, no adapter"); "speed" replaced by "tokens per pass"; the sweep marked
  as registered (decision 1); "absent from the fine-tuning data" (English was in pretraining) and
  "nearly absent" for translation (5 training prompts ask for one); "We trained two adapters to
  separate ..." (Ciro's wording, states intent).
- Section 5: "level in accuracy" became "no detectable accuracy loss"; the k = 1 rate scoped to MGSM
  and IFEval; the confound worded as a hypothesis ("may also break more often").
- Section 6: "under that extractor" (two different PARD gaps in one section); "multilingual part in
  fifteen languages" (English is outside that list); "the data it adopts" (what NLD-3B sampled is
  not stated); "belongs to the decoding mode" instead of "isolates the decoding".
- Section 4: a mention of Table 3 where its Qwen2.5-7B rates are first given (decision 7: the table
  no longer floats before its first mention).
- Section 3: "exploratory (decided after seeing the data)", the definition Ciro asked for.
- Limitations: "one tau and one window for Fast-dLLM v2" (the sweep ran NLD-3B at six); "similar
  tokens per pass"; M0 at a lower threshold against M2 added to the near-floor comparisons.

Cuts that paid for them: the sentence "Table 3 crosses ..." (repeats its heading); the first
statement of the fine-tune mechanism (it appeared twice); "on 200 problems" in the Makarov
comparison; shorter wording of the fixed-k caveat (same content), of the forward-pass explanation
and of the Conclusion's fine-tune sentence; "This compares two systems, not two training recipes"
(Limitations keeps it); ", a newer dLLM," (the heading says it).

Appendix only: the -16.0 chrF++ and its reading (marked as a hypothesis) in Appendix G; pointers to
Table 6 for loops and the length cap; the registered MGSM estimate of L2R minus PARD; "translation
line" and "extracted translation" named where used; the interpolated sweep point reachable only
through the two added thresholds; the k = 4 gap and "overlap is not a test"; credit to
najafgholizadeh2026mixft for training on the decoder's own states; the sweep excluded from the
compute table; Table 4 rows updated; ragged-right columns in Tables 4 and 5.

## Not applied (decisions or bulk), for Ciro

- "Unvalidated" in the abstract (two reviewers). Decision 1 removed the tags as proposed; the abstract
  now says "a contrast fixed before the main runs" without saying that it is read as exploratory.
  One word ("an unvalidated dictionary-based detector") would restore the caveat. Your call.
- "The dose is lighter" reworded as a likely mechanism plus "tokenizers differ": the wording is the
  one decided in decision 5. The tokenizer confound is real (Spanish multi-token words 20.0% with the
  NLD-3B tokenizer against 33.4% with Qwen2.5); worth a word if you want it.
- Fast-dLLM v2's k = 1 accuracy next to its k = 4 value in the fixed-k sentence (adds numbers).
- Dropping the M2-minus-M0 interval and the M2-over-M1 gain from Section 7 (decided headline and
  registered checks).
- "First checkpoint" instead of "first evaluation stage" (iteration 2 chose the latter on purpose).
- Swahili's tie with English at two decimals, the nine-language list, the 2.0 million tokens in
  Appendix G, a second citation of fu2026nemotron in Section 6.
- Older format nits outside this round: signs in Table 8, the Table 3 header, Figure 3 labels,
  "Fast-dllm" casing in one reference, "Fu et al." as plain text in the Table 13 caption.
