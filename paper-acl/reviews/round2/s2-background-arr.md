# Round 2 review: Section 2 (Background and Related Work), ARR reviewer

**Summary (five lines)**
1. The rewrite fixes the round-1 positioning problems: Makarov et al.'s design and conclusions, Xu and Cai's unit and human check, the tokenization confound, Su et al.'s retention result and the wrong citations.
2. Of my round-1 items rated BLOCKER or MAJOR (W1-W11): 8 closed, 3 partly closed, 0 not closed.
3. One new MAJOR: l.10 and l.71 leave out the 1T-token AR stage of NLD that Section 6 states.
4. The rest is MINOR: citation wording, Table 1's axis names, an undefined "self-speculation", and prior work that Sections 4 and 8 repeat without credit.
5. Scores: soundness 4.0, contribution 3.5, design 3.5, limitations 4.0 (round 1: 3.0, 2.5, 3.0, 2.5).

## Closure of round-1 items

| Item | Status | Sentence that shows it |
|---|---|---|
| W1 Makarov's square and conclusions | closed | l.57 "accuracy is lost by committing tokens ahead of the frontier and not by committing several per step"; l.14 and the Table 1 caption credit the design. |
| W2 window of the quoted numbers | closed | l.58 "at a window of 128 tokens; with the default sub-block ... 84.8% ... 86.7%"; S5 l.108-110 "we do not call it a replication". |
| W3 Xu and Cai | partly | l.44-45 give the unit, the human check and 8.08% at our setting. Our English rate is still not set beside theirs (N2). |
| W4 tokenization vs order | closed | l.48 "tokenization stays tied to the language". |
| W5 converted vs joint | partly | l.70 lists NLD among AR starts; S6 and Lim 10 say the comparison tests decoding mode. But N1. |
| W6 Su et al. | closed | l.72. |
| W7 "best close to L2R" | closed | l.53-54 split the claim by source (residual wording: N4). |
| W8 family of remedies | partly | l.42 and l.49 place the grouping rules and say what is new; S5 l.9 credits DUS. Lee and Choi's anchoring rule is still described only as a count (l.46). |
| W9 Fayyaz, Rivera | closed | l.64-66. |
| W10 Planners paragraph | closed | l.14-21 and l.55 (residual: N3). |
| W11 source of M2's loss | closed | S7 l.81 and the Table 6 caption credit Fu et al. |

W12 (minor) is partly closed. The response says these entries were "not read", but six are in the reading logs, among them kocabay, whalen, zhong and cobbe.

## New problems

**N1 (MAJOR): Section 2 understates NLD's training after its AR start, and Section 6 contradicts it.**
l.71 reads "differ in how much they train after that start: ... Nemotron-Labs-Diffusion 300 billion". Fu et al. §5.1 (registry `lit.nld.stage1`) report 1T pure-AR tokens before the 300B joint tokens, and S6 l.71 gives both. l.10 and S3 l.8 also omit Stage 1. So NLD's AR reference is not Ministral 3 itself: it is Ministral 3 after 1T more tokens of AR training. Fixes:
- l.71: "The two converted models we study differ in what follows that start: \fdv sees about 1.31 billion tokens with a diffusion objective alone; Nemotron-Labs-Diffusion sees 1,000 [[lit.nld.stage1]] billion with the AR objective, then 300 billion with both."
- l.10: "continues an AR model with AR training, then with AR and diffusion objectives jointly".

**N2 (MINOR): Section 4 repeats Xu and Cai's English result without credit.**
S4 l.6 states the expectation and S4 l.20 the English rise, with no citation. Add "(in English: Xu and Cai, 2026)" at S4 l.6. Limitation 1 could also hold one indirect comparison. I computed these values myself from `results/cp1-main-*/items.csv`; they are not registered:
- Under Threshold, 3.7% of the 962 English FLORES+ outputs contain a non-word or splice, and 8.7% contain a break of any kind.
- Xu and Cai report 8.08% of ASSET outputs, checked by hand, at the same setting.
- The tasks and definitions differ. The gap is consistent with the recall concern in S4 l.28.

**N3 (MINOR): Table 1's axis names differ from Table 4's.**
Table 1's rows are "Fixed / Adaptive" and its Top-k cell holds k = 1, 2, 4. Table 4 and Makarov use "one / several". Yet S5 l.97 says Table 4 "crosses the two choices of Table 1". Name the rows "One per step" and "Several (τ = 0.9)", and move k = 2, 4 to the caption.

The worked example (l.21) has PARD commit what L2R commits. With confidences 0.95, 0.93, 0.60, 0.97 the four planners differ:

| Planner | Commits |
|---|---|
| Top-k, k = 2 | {1, 4} |
| Threshold | {1, 2, 4} |
| L2R | {1} |
| PARD | {1, 2} |

**N4 (MINOR): citation wording.**
- l.53 Kim et al.: the log supports "puzzles such as Sudoku", not "planning".
- l.54 Ni et al.: say "pass@k".
- l.69: the log does not show d3LLM's evaluation data.
- l.73 Vu et al.: write "in the wrong language", as S6 l.78 and the log have it.
- l.45: name Dream-7B-Instruct and ASSET.

**N5 (MINOR): "self-speculation" is never defined.**
S7 l.81 uses the term, but l.10 gives NLD "either mode", while Fu et al. describe three modes and evaluate in self-speculation by default. Name the third mode at l.10, and say in Section 7 why the comparison uses PARD.

**N6 (MINOR): crediting elsewhere.**
- S7 l.9 says Fayyaz et al. ran "without an AR control"; S1 and S2 say "without holding quality fixed". Use one wording.
- S8 practice 3 (frontier planner) should cite Makarov et al. and Hou and Kwok.
- l.49: CoDiLA is not a "position filter".
- l.62 defines fertility, which the paper never reports. Define the share of multi-token words instead (Rust et al.).
- Cite kocabay2026diffutron (a non-English dLLM) and cobbe2021gsm8k (l.58).

## Consistency

Every `lit.*` value matches across S2, S5, S6 and S7 and agrees with the registry: +5.3, -1.9, 128, 84.8, 86.7, 4.4, 0.5, +0.65 over 20, 1.31, 300. Makarov's conclusions read the same in S1 item 2, S2 l.57 and S5 l.111. Three statements are inconsistent: NLD's training (N1), the Fayyaz caveat (N6) and Vu et al. (N4).

The section is now sound and honest without becoming hard to read; split l.57, which runs to about 60 words.

What I would cut:
- l.41: reduce the history of non-autoregressive translation to a clause.
- l.62: drop the definition of fertility.
- l.69: move it to Section 7.

## Scores

| Criterion | Score |
|---|---|
| Soundness | 4.0 |
| Contribution relative to related work | 3.5 |
| Experimental design (as motivated here) | 3.5 |
| Handling of limitations | 4.0 |

No human has reviewed these checks, and the N2 counts are my own computation.
