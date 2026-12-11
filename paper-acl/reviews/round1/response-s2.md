# Response to round 1, Section 2 (Background and Related Work)

Reviews: `s2-background-arr.md` (2a), `s2-background-evidence.md` (2e), `s2-background-newcomer.md` (2n).
Section rewritten by the lead; item numbers refer to `SYNTHESIS.md` A.2 and A.0.

## Changed

- **Makarov et al. (2a W1, W2; 2e).** The section now says that they ran the same four planners on
  Fast-dLLM v2 and NLD-3B and states their conclusions (accuracy is lost by committing ahead of the
  frontier, not by committing several tokens; the frontier keeps the speed). It gives the condition
  of the +5.3 / -1.9 effects (128-token window) and their numbers at our setting (84.8 Threshold,
  86.7 PARD), which the lead verified in the PDF (`bib/round1-additions.md`). Table 1 credits the
  two-by-two design to them, and "frontier" is defined with a citation.
- **Xu and Cai (2a W3; 2n).** 25.63% is now a share of outputs, with the judge and the human check,
  and their Fast-dLLM v2 result at our Threshold setting (8.08% of 359 outputs) is reported.
- **Tokenization versus order (A.2 #1, blocker).** The sentence that claimed Sections 4 and 5
  separate tokenization from decoding order is gone: "in our design tokenization stays tied to the
  language".
- **Order paragraph (A.2 #2).** The claim "score best close to left to right" is split by what each
  paper supports; PARD's reported gains are given (+4.4 over confidence-parallel, 0.5 behind L2R).
- **Planners paragraph (2n #1, #2; 2e #3).** Top-k and Threshold are named and defined, with the
  Threshold fallback; the frontier is the leftmost masked position; L2R is described as AR order
  with the dLLM's weights; a worked one-step example with four positions shows what each planner
  commits; "every planner in this paper" became "the four planners of our main comparison", with a
  pointer to the grouping rules of Section 5.
- **Failures paragraph (2n #3; 2e #5).** The "New City" example of Kang et al. replaces
  "incompatible continuations"; CoDiLA is described as handing local decoding to a small AR model.
  The grouping rules are placed in the family of position filters, with what is new stated.
- **Languages (2a W9; 2e #4; A.2 #9).** "Compare languages at matched accuracy" is gone; Fayyaz et
  al.'s term is credited; Rivera et al.'s attribution to confidence-ordered commits is stated.
- **Conversion paragraph (2a W5, W6; A.2 #8).** NLD-3B is listed among the models that start from
  an AR model, with the token counts of both conversions; Su et al.'s multilingual retention result
  is reported next to their warning; Vu et al. is scoped to a sequence-to-sequence model.
- **Block caching citation (A.2 #3).** Now cites Arriola et al. only.

## Not changed, and why

- **A larger worked example inside Table 1 (2n, A.2 #22).** A four-position example is in the text;
  an eight-position table row would cost space the paper does not have.
- **Uncited bibliography entries (A.2 #20), the Makarov section-7 family, Zheng et al.** Not read;
  citing them would break the read-before-citing rule. Listed for the human author.
- **LLaDA and Dream rates of Xu and Cai (A.2 #10).** Verified in the PDF for the abstract only; not
  needed by the current text.
- **Bib years of arXiv entries (A.2 #14).** The BibTeX is kept as served by arXiv (latest version
  year); changing it by hand would break the "BibTeX only as served" rule. Open for the author.

## Open for the human author

- Whether the paper's Section 5 should be framed as an extension of Makarov et al. even more
  strongly (2a asks that headings say what we extend). Handled in the Section 5 revision.
