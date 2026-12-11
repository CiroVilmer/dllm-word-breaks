# Brief for whole-paper reviewers (ARR form)

You review a complete draft of a long paper submitted to ACL Rolling Review, as an external
reviewer would: from the paper alone. You do not edit anything. The only file you create is your
review (path in your task). No git commands that change state.

## What to read

Paper folder: `C:\Users\cirov\OneDrive\Documentos\GitHub\dllm-planners\.claude\worktrees\docs-paper-acl\paper-acl\`

- `reviews/material/paper.txt`: the text of the compiled PDF (`main.pdf`), page by page.
- `reviews/material/page-NN.png`: the pages as images (look at every page that holds a figure or a
  table, and at pages 1 and 2). `reviews/material/fig*.png`: the figures at higher resolution.
- For the related work only: `bib/group1-reading.md`, `bib/group2-reading.md`,
  `bib/group3-reading.md`, `bib/round1-additions.md` hold verbatim passages of the cited papers.
  Use them to judge whether the paper positions itself fairly against prior work.

Do NOT read `reviews/round1/`, `reviews/round2/`, any `response-*.md`, `SYNTHESIS.md` or revision
guide: you are a fresh reviewer and must form your own view. Do not read the analysis code or the
data either; judge what a reader of the PDF can judge. (You may open `generated/check_report.md`
to see what the authors' own number checker reports, as a reviewer might look at released
material.)

## Known and not to be re-litigated

The draft is known to exceed the eight-page limit for content (the authors were asked to write
the complete paper first and decide later what moves to the appendix). Say so in one line, then
review the content. In your comments, list what you would move to the appendix or cut to reach
eight pages, in priority order: this is useful to the authors.

## Form of the review (ARR review form)

1. **Paper Summary** (what the paper does and claims, in your own words; 5 to 8 sentences).
2. **Summary of Strengths** (numbered).
3. **Summary of Weaknesses** (numbered, most serious first; for each: what the problem is, where
   it is in the paper, why it matters for the claims, and what the authors could do about it:
   a rewording, an analysis of existing data, a new experiment, or dropping a claim).
4. **Comments, Suggestions and Typos** (clarity, figures and tables, missing references, what to
   move to the appendix).
5. **Scores**: Soundness (1 to 5, half points allowed: 5 excellent, 4 strong, 3 acceptable,
   2 poor, 1 major issues); Excitement (1 to 5); Overall Assessment (1 to 5: 5 consider for
   award, 4 conference, 3 Findings, 2 resubmit next cycle, 1.5 resubmit after next cycle,
   1 do not resubmit); Reproducibility (1 to 5); Reviewer Confidence (1 to 5).
6. **Limitations and Societal Impact**: is the Limitations section adequate; anything missing.
7. **Ethical Concerns**: any; and whether the paper's handling of AI assistance, licences of the
   benchmarks and models, and release of data is adequate as far as the PDF shows.
8. **Questions for the authors** (what you would ask in the author response period; mark the
   ones whose answer could change your score).

Be specific and fair: quote the sentence or cite the table you object to; separate what is wrong
from what is merely not to your taste; say what you would need to see to raise each score by one
point. Length: about 1,200 to 1,800 words.

Your final answer to the lead, under 200 words: the five scores, the three most serious
weaknesses in one line each, and the single change that would most improve the paper.
