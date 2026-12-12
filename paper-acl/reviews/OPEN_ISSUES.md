# Open issues after round 2

> Simulated reviews by LLM judges, not peer review (see `README.md` in this folder). Snapshot of
> 2026-12-09: the third and fourth iterations revised the paper after it and this list was not
> updated, so some items may be resolved.

Synthesis for the human author, written 2026-12-09 by a read-only pass. Nothing in the paper was edited.
**No human has reviewed any finding below.** Every "verified" means checked by an agent against the
current `sections/*.tex`, `generated/tables/*.tex`, `generated/keys_all.md` and `reviews/material/paper.txt`
(compiled 20:22, after the last section edit at 20:20). Paths are relative to `paper-acl/`.

Open-item categories used below:
- **NEW-RUN**: needs a new decoding run (GPU).
- **CPU**: computable from stored items, no GPU; a new registry key.
- **HUMAN-LABELS**: needs human annotation.
- **HUMAN-READ**: needs a person to read a source passage.
- **HUMAN-DECISION**: the author must choose.
- **NO-KEY**: a number the reviewers want is not registered (CPU or arithmetic unless marked otherwise).
- **TEXT-ONLY**: fixable by rewriting; no new number.
- **CUT**: would need words that the guide does not allow.
- **REVIEWER-DISAGREEMENT**: reviewers disagree.

---

## At a glance

| Part | Count |
|---|---|
| 1. Open round-2 BLOCKER and MAJOR objections, carried items and found problems | 63 table rows, of which 4 round-2 BLOCKER items are still open or partly open (S3 pilot sentence, S5 rerun sentence, S6 NLD analogue, S6 +15.0 registration mark) |
| 2a. Attributions the reading logs do not support | 13 (3 serious) |
| 2b. Reviewer-computed numbers not registered | 25 |
| 2c. Exploratory headline entries | 8 chosen |
| 2d. Pending entries | 116 used (H2 46, H4 5, H5 65) |
| 2e. "Least sure" passages | 1 explicit section, about 10 more by wording |
| 3. Decisions for the author | 14 (D1 to D14) |
| 4. Page count | about 13.8 pages of main text against 8 (the brief said 13.4) |

**The three most serious open objections:**
1. **Page budget.** The main text is about 13.8 pages against 8. Nothing has been cut. Every reviewer who addressed it asks for a shorter paper.
2. **Errors still in the text.** Section 5 (`05-rq2.tex` l.77) describes the planned rerun wrongly (it says PARD on a third machine; the plan reruns only plain Top-k at k = 2 on the other machine). Section 3 (`03-setup.tex` l.27) says the pilot is "held out of every reported number", but Appendix D reports pilot results (`10-appendix.tex` l.519, l.179, l.731 to 736, l.767 to 789, l.813 to 816).
3. **Fine-tune loss credited to an unread passage.** `07-rq4.tex` l.53 and `10-appendix.tex` l.936 credit the loss to Fu et al. (`fu2026nemotron`) section 3.3. The reading log (`bib/group1-reading.md`) has no §3.3. Two round-2 reviewers say they read it in the PDF, but that is not in the log.

---

## 1. Open objections after round 2, per section

Each table: the item (review file and id), the objection, who raised it, why it is open, and what closes it.
"Response" is what the response file says; "Text" is what the current text shows.

### Abstract and Section 1 (`sections/00-abstract.tex`, `01-introduction.tex`)

| Item | Objection | Raised by | Status | Open because | What closes it |
|---|---|---|---|---|---|
| `round2/s1-intro-arr.md` M2 (MAJOR) | Order is inferred from 98.8%, which the rule guarantees | ARR | Partly. Abstract fine (17.8% and 60.8%, "we hypothesize"). The clause "in-order words break more under the rule than at k = 1 (10.2 against 4.0)" is only in App l.865 | TEXT-ONLY | Add the clause to intro l.25 (keys `order.opw.es.rate.in`, `order.k1.es.rate.in` exist). Also put 21.6% (`order.opw.es.out.share`) beside 46.6% |
| `round2/s1-intro-evidence.md` N1 (MAJOR) | Remaining breaks read as an order effect | Evidence | Partly. Intro l.25 gives 46.6% but not the 21.6% base rate | TEXT-ONLY | Same sentence as above |
| `round2/s1-intro-newcomer.md` N3 (MAJOR) | +0.16 has no reading; abstract has no caveat | Newcomer | Partly. Intro l.22 has the stress-test reading; abstract l.4 does not. The response claims the abstract "has it too", which is false | TEXT-ONLY | Add "against 3.53 at k = 4, inside our margin" to the abstract. Note the abstract is over length (see below) |
| Round-1 Evidence #5, ARR W2 (carried) | The +7.75 label: abstract says "a contrast fixed before the main runs" with no "exploratory" | ARR, Evidence | Open. The round-2 guide decided the wording; response Open 5 asks again | HUMAN-DECISION (confirm the guide's ruling) | Add "exploratory" to abstract l.4 |
| Round-1 ARR W5, Evidence #6 and N3 (carried) | Machine caveat for PARD 0.42 against Qwen 0.17 | ARR, Evidence | Partly. Intro l.24 says "on one machine" for the same-machine contrast; no note on the cross-machine rates | TEXT-ONLY (was cut for length) | One clause in intro l.24 |
| Round-1 Evidence #13 | What is released | Evidence | Release sentence removed; `items.csv` is gitignored | HUMAN-DECISION (D9) | One sentence after the decision |
| Round-1 newcomer | Step mechanics: "never revised" not stated | Newcomer | Partly. Intro l.6 "which keep their positions" | TEXT-ONLY | Say that a committed token is never changed |
| Round-1 newcomer | Terms undefined (placebo boundary, predicted word, threshold rule, confidence order, the two extractors) | Newcomer | Open | CUT (length) | Define in one line each, or accept |
| Round-1 newcomer (Figure 1) | Why NLD-3B in a Fast-dLLM v2 finding; masked state and crop unexplained | Newcomer | Open. Figure 1 shows NLD-3B | HUMAN-DECISION (D12) | Redraw from Fast-dLLM v2 (CPU if traces exist), or one sentence of reason |
| Round-1 newcomer (intervals) | l.32 "neither planned check passes" with no numbers | Newcomer | Partly. Keys `ft.dtpf.m2-m1.es.*` and `ft.dacc.m2-m1.es.*` exist | TEXT-ONLY | Print them |
| Round-2 ARR m8 | "Qwen2.5-7B" still in intro l.26 and l.29 (response says done) | ARR | Open (macro `macros.tex` l.7) | TEXT-ONLY | Use the short name |

**Abstract length.** The abstract measures 216 words (`keys_used.py`). The response says 199, the checker says 216. The cap in the guide is 200. Fix with D1.

### Section 2, Background (`02-background.tex`)

| Item | Objection | Raised by | Status | Open because | What closes it |
|---|---|---|---|---|---|
| `round2/s2-background-arr.md` N1; `round2/s2-background-evidence.md` M1 (MAJOR) | NLD-3B's 1,000B AR stage and the 45B joint SFT are missing | ARR, Evidence | 1,000B and 300B now stated (l.68). The 45B SFT is absent | HUMAN-DECISION: confirm the checkpoint is the instruct one, then add `lit.nld.sft` | Confirm, then add one clause |
| Round-1 ARR W3 (carried) | Our English rate not set beside Xu and Cai's 8.08% | ARR | Not done; no Xu credit in S4 or Limitations | NO-KEY (reviewer's 3.7% and 8.7% counts, from items) | Register, add one clause in S4 l.6 and Limitation 1 |
| Round-1 ARR W8 (carried) | Lee and Choi's anchoring rule given only as a count | ARR | Not addressed (l.44) | TEXT-ONLY | One clause on their remedy |
| `round2/s2-background-newcomer.md` N1 (text) | S5 l.78 says PARD "keeps the tokens per forward pass" (dropped "most") | Newcomer | Neighbour inconsistency | TEXT-ONLY | Restore "most" in S5 |

### Section 3, Setup (`03-setup.tex`)

| Item | Objection | Raised by | Status | Open because | What closes it |
|---|---|---|---|---|---|
| `round2/s3-setup-evidence.md` N1 (BLOCKER) | Pilot "held out of every reported number" | Evidence | Caps and batch size fixed (done). The new sentence at l.27 is **false**: Appendix D reports pilot results | TEXT-ONLY | Write "every main-text result" |
| `round2/s3-setup-arr.md` N3 (MAJOR) | The k = 8 fall is called a hypothesis; the per-item files settle it | ARR | App l.292 says "a hypothesis, which we did not test by dividing by the words that are not repeats" | NO-KEY (CPU). The reviewer computed k = 2, 4, 8: +6.52, +12.15, +9.01; per benchmark at k = 8: +8.63, +9.90, +8.88 | Compute the non-repeated-word denominator, register, add to `tab:sens` |
| `round2/s3-setup-arr.md` N5 (MAJOR) | IFEval pairs are not parallel; the IFEval sensitivity without language and length instructions is unreported | ARR | Partly. l.26 says IFEval pairs are not parallel (64 of 541 prompts). The sensitivity is not printed | NO-KEY (CPU; reviewer +3.2 on 434 pairs) | Register and print |
| `round2/s3-setup-arr.md` N6 (MAJOR) | Recall bias given two opposite directions | ARR | App l.576 two-sided; RQ1 l.27 one-sided | TEXT-ONLY | Make RQ1 l.27 two-sided |
| `round2/s3-setup-evidence.md` N3 (MAJOR) | Tokens-per-pass definition misdescribes NLD Top-k | Evidence | Closed in text (l.47). Still unverified against the loop (l.46). The `tab-contrast` caption does not say its column mixes two definitions | TEXT-ONLY (caption) and CPU check of l.46 | Note in caption; check against the loop |
| `round2/s3-setup-newcomer.md` N2 (MAJOR) | "non-words plus splices" undefined; "not a public registry" absent | Newcomer | Partly | TEXT-ONLY (or HUMAN-DECISION for the registry phrase) | Define it once in Word breaks |
| Round-1 ARR W1 (carried) | No precision bound for the tipping point | ARR | Not done | NO-KEY (arithmetic); a real precision needs HUMAN-LABELS (H1) | Give the bound p > 0.18 (worst p > 0.38, CPU) and label for a measured value |
| Round-1 ARR W4 (carried) | chrF++ signature not printed | ARR | Not addressed | NO-KEY | Export the signature string from `items.csv` |

### Section 4, RQ1 (`04-rq1.tex`)

| Item | Objection | Raised by | Status | Open because | What closes it |
|---|---|---|---|---|---|
| `round2/s4-rq1-evidence.md` N2 (MAJOR) | The k = 1 per-checked excess has an interval reaching one; no interval given | Evidence | Claim deleted; l.51 still gives 1.42 "(no registered interval)". Reviewer reproduced [1.07, 1.94] | NO-KEY (CPU; per-word rows exist) | Register the per-checked intervals (k = 4: 1.42 [1.07, 1.94]; k = 1: 1.33 [0.99, 1.92]; Threshold: 1.32 [0.97, 1.90]) |
| `round2/s4-rq1-newcomer.md` N2 (MAJOR); arr N4, evidence N6 | "Fragility" ratio mixes exposure and detector coverage; factors not multiplied out; "fragility" undefined at l.53 | Newcomer, ARR, Evidence | Partly | NO-KEY + TEXT-ONLY | Register the exposure ratio (23.1 / 3.0) and coverage (88.0 / 55.5); write "17.4 ≈ 7.7 × 1.6 × 1.42"; redefine or drop "fragility" |

### Section 5, RQ2 (`05-rq2.tex`)

| Item | Objection | Raised by | Status | Open because | What closes it |
|---|---|---|---|---|---|
| `round2/s5-rq2-arr.md` N1 (BLOCKER); `round2/s5-rq2-evidence.md` N4 (MAJOR) | The planned rerun is described wrongly | ARR, Evidence | Response says done; **still wrong**. l.77: "plain Top-k at k = 2 and of PARD on a third machine". The plan (`specs/paper_gaps/preregistration.md` §2, H2) reruns only plain Top-k k = 2 on `fs-l4`, the other existing machine. App l.57 and l.220 match the plan | TEXT-ONLY | Rewrite l.77: "A planned rerun of the plain Top-k k = 2 cell on the arms' other machine will show whether the two machines compute the same tokens for that cell; it does not rerun Threshold or PARD." |
| `round2/s5-rq2-evidence.md` N3 (MAJOR) | "Everything exploratory" contradicts the registered FLORES+ margin | Evidence | Exception at l.20; "beyond its registered margin" at l.60; the number 0.25 not printed | TEXT-ONLY | Print `\N{q.delta.wb}` (0.25; its source note points to `negative_control.csv`, so a human should confirm it is the FLORES+ margin) |
| `round2/s5-rq2-arr.md` N3 and `round2/s5-rq2-newcomer.md` N4 (MAJOR) | Order wording in the abstract: ARR wants 46.6%; the newcomer's version gives only the k = 1 share | ARR, Newcomer | Closed in S5, intro, conclusion. Abstract keeps 60.8% | REVIEWER-DISAGREEMENT | One choice by the author |

### Section 6, RQ3 (`06-rq3.tex`)

| Item | Objection | Raised by | Status | Open because | What closes it |
|---|---|---|---|---|---|
| `round2/s6-rq3-arr.md` N1 (BLOCKER); `round2/s6-rq3-evidence.md` N3 (MAJOR); `round2/s6-rq3-newcomer.md` N9 | The NLD analogue of "L2R to PARD" changes decoding mode too; the NLD L2R to PARD difference is not printed | ARR, Evidence, Newcomer | Mostly closed (l.38). The paired value +1.0 [−1.0, +3.0] is not printed; "we report no difference" can read as "there is no difference" | NO-KEY (CPU, from items) + TEXT-ONLY | Register and print at l.38 |
| `round2/s6-rq3-newcomer.md` N1 (BLOCKER); `round2/s6-rq3-evidence.md` N2 (MINOR) | +15.0 is called registered in the text but Table 5 puts † on +16.5 only | Newcomer, Evidence | Table now marks both standard-extractor extra gaps †. Still open: `decomp.mgsm.gl2r` (measured) and `gap.fdl2r.std.extra` (exploratory) carry different statuses for the same number; the timing of the L2R cell against the registration is unconfirmed | HUMAN-DECISION (run timing) + TEXT-ONLY (align statuses) | Author confirms run timing; lead aligns the registry statuses |
| Round-1 ARR W6 (carried); `round2/s6-rq3-evidence.md` N11 | Extra gap not recomputed without the capped pairs (5.0% vs 1.5% truncated) | ARR, Evidence | Disclosed (l.30), not recomputed | CPU (178 pairs below the cap: std +14.6 [+6.2, +23.6] for L2R, +15.2 for PARD; final +9.0 [0.0, +18.0], +11.2). Register, then one sentence | |
| `round2/s6-rq3-arr.md` (limitations consistency) | Limitation 4 says "sign, not size"; §6 sums sizes | ARR | Tension at l.12 and l.28 vs L4 l.18 | TEXT-ONLY | Reword L4 to "size depends on the extractor" |
| `round2/s6-rq3-arr.md` N7 | GSM8K 84.1 against 83.7 for Fast-dLLM v2 is not in the reading log | ARR | Open | HUMAN-READ (Fast-dLLM v2 Table 1) | Read and log it |
| `round2/s6-rq3-*` (FLORES+ share 0.05) | Table `tab:decomp` (App l.350) still shows the FLORES+ share without its first-line caveat | Evidence | Gone from §6; still in the appendix | TEXT-ONLY | Caption caveat, or drop the row |
| Table 5 / Table 6 captions | Sign conventions in the standard-extractor Gap column (`gap.qwen.std.gap` prints 3.5; the final-answer block prints +8.5); the NLD like-for-like note is missing | Response requests | Open | TEXT-ONLY (`tables.py`) | Change the generator |

### Section 7, RQ4 (`07-rq4.tex`)

| Item | Objection | Raised by | Status | Open because | What closes it |
|---|---|---|---|---|---|
| `round2/s7-rq4-arr.md` N1; `round2/s7-rq4-evidence.md` N1 (MAJOR) | The competence alternative is missing; the nine-language correlation is used | ARR, Evidence | Partly. l.43 uses `nld.corr.acc.nine` = +0.96, registered with status "measured" while its note says exploratory. Not printed: r with token cost over nine languages (−0.65 [−0.92, +0.03]) and the uncut-Swahili value (−0.66 [−0.91, −0.06]) | NO-KEY (arithmetic on registered per-language keys) + TEXT-ONLY (label "exploratory") | Register both, print, label |
| `round2/s7-rq4-arr.md` N3 (MAJOR) | Registered predictions cited selectively: P4 cited, its rule not registered | ARR | Partly. l.26 gives P4 with `nld.p4.tier0/tier2` (registered). Appendix l.269 says the scoring rule was "a proposal that no human reviewed" | HUMAN-DECISION | Accept the proposed rule, or reword l.26 as "the point estimates do not support it" (as App l.436 does) |
| `round2/s7-rq4-newcomer.md` N2 (MAJOR) | Wall-clock sentence hides that the timed copy differs from the evaluated M2 (85.5%, 3.07 tokens per pass not printed) | Newcomer | Partly. "77 of 200" printed; the rest in App G | CUT (length) | Restore if words free up |
| `round2/s7-rq4-arr.md` N2 (MAJOR) and `round2/s7-rq4-evidence.md` N8 | Time given is the merged copy's (0.86), not the evaluated model's (1.24) | ARR, Evidence | Text closed (l.65–66). Table 6 shows only the merged time | TEXT-ONLY | Add `ft.clock.unmerged.b32` to `tab-finetune` in `tables.py` |
| Round-1 ARR W7 (partly) | Fu et al. §3.3 missing from the reading log (see Part 2a, item 1) | ARR | Open | HUMAN-READ | Read §3.3 and log it, or reword the credit |
| Round-1 ARR W8 (partly) | Spanish–English gap before and after tuning not reported | ARR | Not in §7, though the keys `ft.acc.*.es/en` exist | TEXT-ONLY | State the gap |
| Minor | +0.15 on FLORES+ has no interval (`ft.dtpf.flores.m2.ci` exists); 1.52 to 1.67 has no base; "label line" undefined | Various | Open | CUT | Print or define |
| `analysis/figures.py` l.239 | Figure 4: English markers still hollow (`markerfacecolor="white"`) | Reviewer | Open | TEXT-ONLY (figure) | Change marker style |

### Section 8, Conclusion (`08-conclusion.tex`)

| Item | Objection | Raised by | Status | Open because | What closes it |
|---|---|---|---|---|---|
| `round2/s8-conclusion-arr.md` N4 (MAJOR) | One-τ limit; "+0.16" is a contrast, not "the rise" | ARR | Conclusion fixed; Limitation 2 l.11 still says "At τ = 0.9 **the rise is** +0.16" | TEXT-ONLY | "the same Spanish-minus-English contrast is +0.16" |
| `round2/s8-conclusion-newcomer.md` M1 (MAJOR) | The point is buried: 32 number keys in 292 words; no sentence says what the numbers add up to | Newcomer | Partly. Opener adopted (l.4); "what this adds up to" missing; Limitations opener "Two limits bear on the headline" missing | CUT (length; the guide forbids adding words) | Replace part of paragraph 1's numbers with one sentence; drop keys repeated from S4 and S5 |

### Limitations (`09-limitations.tex`) and other items

| Item | Objection | Raised by | Status | Open because | What closes it |
|---|---|---|---|---|---|
| `round2/s8-conclusion-*` / `s8-appendix-evidence.md` m1 | −4.73 has no interval in the text | Evidence | Open | CUT | Add [−5.98, −3.55] |
| `round2/s8-conclusion-arr.md` N7 | Abstract l.3 lacks "exploratory" on the 2 pooled-effect entries | ARR | Open | TEXT-ONLY | One word |
| Limitation 2 and Limitation 4 (cross-reference) | See Section 6 and Section 8 items above | ARR | Open | TEXT-ONLY | As above |
| `s5-rq2-evidence.md` C6 (minor) | Limitation 6 omits k = 1 against the arms | Evidence | Partly ("the arms against plain Top-k") | TEXT-ONLY | Add k = 1 |
| Limitations and App ARR-rule residue | L2's 12.0% and L4's "27 of 200" appear only in generated App C, with no pointer | Response claim | Open | TEXT-ONLY | Add "(Appendix C)" |

### Appendix (`10-appendix.tex`)

| Item | Objection | Raised by | Status | Open because | What closes it |
|---|---|---|---|---|---|
| `round2/s8-conclusion-newcomer.md` (round-1 carried) | Appendices F and H are cited by no main-text section; `tab:nldflores` and `tab:nldpred` are cited nowhere | Newcomer, others | Partly. Each opens with "supports Section X" | TEXT-ONLY | Cite `app:langs` (Section 7 Figure 4), `app:compute` (Section 3 Machines), new tables (Sections 6 and 7) |
| `round2/response-appendix.md` (citations claim) | Says `app:batch` is cited by Section 7; it is not (only S3 and L9); `app:finetune` cited at "line 74" (it is l.66) | Response error | Open | TEXT-ONLY | Correct the citation in the response; add the cite if wanted |
| `round2/s8-appendix-evidence.md` m10; `round2/response-appendix.md` m10 | Fu et al. §3.3 (see Part 2a) | Evidence | Open | HUMAN-READ | As above |
| `round2/s8-conclusion-arr.md` E1 (ARR checklist) | AI-assistance disclosure | ARR | Open | HUMAN-DECISION (D2) | Fill the checklist |
| Registry notes | Notes name people ("Ciro's VM", "Franco's VM") | Ethics / anonymity | Open | HUMAN-DECISION (D9) | Remove from anything anonymous |

### Found in this pass, not raised by a round-2 reviewer

| Where | Problem | Category |
|---|---|---|
| `05-rq2.tex` l.77 | Planned rerun misdescribed (see Section 5 above) | TEXT-ONLY |
| `03-setup.tex` l.27 | Pilot "held out of every reported number" is false | TEXT-ONLY |
| `02-background.tex` l.51 | Makarov et al. "not by committing several per step" is in tension with the log's own parallelism figure (−1.9 ± 0.9). Round-2 ARR W1 marked this closed without discussing the figure | HUMAN-READ + TEXT-ONLY |
| `06-rq3.tex` l.38 | "We report no difference" can read as no difference (see Section 6) | TEXT-ONLY |
| `02-background.tex` l.9, l.68, `03-setup.tex` l.8, `06-rq3.tex` l.41–42 | Ministral 3 family-level figures stated for the 3B model; only l.68 says "stated for its family" | TEXT-ONLY |
| `05-rq2.tex` l.82 and `02-background.tex` l.8, Section 7 | The 45B SFT and family caveats (see Part 2a, item 4) | HUMAN-DECISION |
| `macros.tex` l.7 | Qwen naming in intro l.26 and l.29 | TEXT-ONLY |
| `generated/registry.json` | `nld.corr.acc.nine` and `nld.p4.*` are "measured" in the registry while their notes say exploratory | TEXT-ONLY (registry status) |
| `response-s4.md`, `response-s5.md`, `response-s6.md`, `response-s8.md` | Several response claims contradict the text (see Part 1 notes per section). These are the response files' errors, not the paper's | Note for the author |

**Not verified in this pass:** the stored `.jsonl` labels behind the "sancada" and "semra" examples (Appendix B); the first-experiment tokens-per-pass denominator against the decode loop (`s3-setup-evidence.md`, l.46); whether Makarov's four planners all ran on NLD-3B (`02-background.tex` l.50).

---

## 2. Claims and numbers that could not be verified

### 2a. Attributions the reading logs do not support

The logs are `bib/group1-reading.md`, `group2-reading.md`, `group3-reading.md` and `round1-additions.md`.
Classes: (i) passage missing from the log; (ii) the log has the paper but not this section; (iii) the claim contradicts the log.

| # | Where in the paper | Cite key | What the log holds | Flagged by | Class |
|---|---|---|---|---|---|
| 1 | `07-rq4.tex` l.53; `10-appendix.tex` l.936: fine-tune loss credited to Fu et al. §3.3 | `fu2026nemotron` | Sections read: abstract, 2.1, 2.3, 3.1–3.2, 5.1–5.2, 6.1–6.2. No §3.3, no loss quote. Two round-2 reviewers say they read §3.3 (Eqs. 6–9, pp. 6–7) in the PDF; not in the log | `round1/response-s7.md` X14; `round1/s7-rq4-evidence.md` F4, P8; `round2/s7-rq4-evidence.md` item 11, N7; `round2/s7-rq4-arr.md` W7; `round1/SYNTHESIS.md` l.650 | (ii) |
| 2 | `07-rq4.tex` l.53: "training on the decoder's own states follows" Mix-FT | `najafgholizadeh2026mixft` | Log says: importance-weighted bound on its own sampler's likelihood; nothing on states | `round2/s8-appendix-evidence.md` m10 (appendix says "shares the idea of"; §7 still says "follows") | (ii), overclaim |
| 3 | `02-background.tex` l.68: Fast-dLLM v2 "with a diffusion objective alone" | `wu2025fastdllmv2` | Sections 1, 2.2, 3.2–4.3, Table 1, A.1; no training objective. A reviewer quotes A.3 "masked-token-only cross-entropy" (not in log) | `round1/s3-setup-evidence.md` #2, item 6; `round2/s2-background-evidence.md` l.41 | (i). Phrase removed from §3 but still in §2 |
| 4 | `02-background.tex` l.9, l.67; `03-setup.tex` l.8; `06-rq3.tex` l.41–42: NLD-3B continues Ministral 3 with the 1,000B and 300B stages | `fu2026nemotron`, `liu2026ministral3` | Figures are family-level; the 3B is not named individually | `round1/s3-setup-evidence.md` #5; `round2/s2-background-evidence.md` l.50. Only `02-background.tex` l.68 says "stated for its family" | (ii) |
| 5 | `02-background.tex` l.67: starting a dLLM from an AR model saves pretraining | `tian2026nextblock`, `fu2026nemotron` | NBDiff's quote is about adaptation, states no cost; no Nemotron passage on saving pretraining | `round1/s2-background-evidence.md` #41; `round2/s2-background-evidence.md` l.82 quotes Nemotron "To speed up pretraining" (not in log) | (i) and (ii) |
| 6 | `02-background.tex` l.53; `05-rq2.tex` l.75: Makarov window-8 numbers (84.8% for Threshold, 86.7% for PARD) | `makarov2026frontier` | Table row present (84.8, 86.7); the mapping VANILLA = Threshold (τ 0.9) and FRONTIER-ONLY = PARD was never re-read by Claude Code. The τ is not in the log. The "12" column is "Ahead", not the number the log implies | `round1/s2-background-arr.md` l.49; `round2/s2-background-evidence.md` m7; `round1/SYNTHESIS.md` D22 | (ii) |
| 7 | `02-background.tex` l.51: Makarov "conclude that accuracy is lost by committing tokens ahead of the frontier and not by committing several per step" | `makarov2026frontier` | No conclusion quote; the log's own parallelism effect is −1.9 ± 0.9, an interval excluding zero | `round2/s2-background-arr.md` W1 marked closed | (iii), possibly |
| 8 | `02-background.tex` l.43: Xu and Cai's 8.08% "at the setting we call Threshold" | `xu2026subword` | Table 13 gives block 32, sub-block 8; no threshold. The quoted "block size 32 and confidence threshold 0.9" (§4.7, App D.2) is not in the log | `round1/s2-background-arr.md` l.66 (not flagged in the log) | (ii) |
| 9 | `02-background.tex` l.66: dParallel, d3LLM and Mix-FT use English data only | `chen2025dparallel`, `qian2026d3llm` | dParallel read for abstract and intro only; d3LLM datasets listed without section or quote | `round1/s2-background-evidence.md` #40; `round1/SYNTHESIS.md` l.258; `round2/s2-background-arr.md` l.56 (response narrowed to "data") | (i) |
| 10 | `03-setup.tex` l.32: the harness extractor "takes the last number-like string" | `biderman2026lessons` | Log marks it "no": only the lm-eval README was read; the README does not mention Biderman and recommends a Zenodo citation | `round1/s3-setup-evidence.md` item 7; `round1/response-s3.md` l.38, l.153; `round2/s3-setup-evidence.md` | (i) |
| 11 | `03-setup.tex` l.31: chrF++ cited to sacreBLEU | `post2018sacrebleu` | Log says the chrF++ support in sacreBLEU is not in the paper | `round1/s3-setup-evidence.md` #27 judged it fine | (ii) |
| 12 | `07-rq4.tex` l.51: LoRA | `hu2021lora` | Not read (arXiv bib); method citation only | none | (i), low risk |
| 13 | `03-setup.tex` l.31, with `zhou2023ifeval` at l.24: prompt-level strict IFEval | `zhou2023ifeval` | "prompt-level vs instruction-level not re-quoted" | none | (ii), low risk |

Items 1, 3, 5, 6 and 8 close by adding the passages the reviewers quoted to the logs. The others need a change of wording or citation.

### 2b. Reviewer-computed numbers NOT registered (and so not in the paper)

Checked against `generated/keys_all.md` (4,021 entries) and the paper's `\N{}` use.

| # | Review file and item | Number | What it measures | What the paper would gain | Needs |
|---|---|---|---|---|---|
| 1 | `round1/s3-setup-arr.md` #4; `round2/s3-setup-arr.md` N3; `round1/s4-rq1-evidence.md` | k = 2 / 4 / 8: +6.52 / +12.15 / +9.01; per benchmark at k = 8: +8.63 / +9.90 / +8.88 | Registered contrast with non-repeated words as denominator | Tests the App l.292 hypothesis; shows +7.75 is conservative. Most important | CPU |
| 2 | `round1/s3-setup-arr.md` W1 | Spanish precision p > 0.18 (worst case p > 0.38) | Tipping-point precision | Bound for Limitation 1 | Arithmetic |
| 3 | `round2/s4-rq1-evidence.md` N2 | 1.42 [1.07, 1.94] (k = 4); 1.33 [0.99, 1.92] (k = 1); 1.32 [0.97, 1.90] (Threshold) | Intervals of the per-checked-word ratios (points registered: `c2.pooled.{k4,k1,thr}.ratio.perchecked`) | k = 4 excess detectable, k = 1 not | CPU |
| 4 | `round2/s5-rq2-evidence.md` N6 | Qwen English 7.87 [4.00, 12.29] per 100 checked words | AR anchor per checked word | Explains why the per-checked ratios (0.32, 0.44) are not readable | CPU |
| 5 | `round2/s4-rq1-arr.md` N1 | ≈ 2.7 | Per-multi-token ratio after AR subtraction | Nuances the 2.2 and "similar excess" | Arithmetic |
| 6 | `round2/s2-background-arr.md` N2 | 3.7% / 8.7% of 962 English FLORES+ Threshold outputs (non-word or splice / any break) | Direct comparison with Xu and Cai's 8.08% | Detector recall in Limitation 1 | CPU |
| 7 | `round2/s5-rq2-evidence.md` N10 | k = 1: 31.5 vs 3.9, 24.3 vs 4.8, 15.7 vs 1.7; opw: 32.3 vs 9.9, 31.5 vs 10.6, 35.1 vs 16.7 | Out-of-order vs in-order break rates per piece count | Rules out word length as the cause of the order effect | CPU |
| 8 | `round1/s4-rq1-arr.md` #4 (B46) | NLD k = 4 co-revealed 24.2 vs 19.1 per 100; not co-revealed 4.6 vs 4.4; k = 2 co-revealed 10.1 vs 12.8 | Co-reveal split of NLD word breaks | Second model equally fragile per exposed word; supports exposure over fragility | CPU |
| 9 | `round1/s4-rq1-arr.md` #2 | 58% of Spanish vs 16% of English NLD FLORES+ outputs open with a preamble; 27–40% under 5 words | Preambles and short outputs | Would qualify the NLD FLORES+ row (+1.05) | New heuristic key, needs validation |
| 10 | `round1/s4-rq1-evidence.md` #6 | IFEval share of pooled Spanish words: 73% (k = 1), 80% (k = 4) | Weight of IFEval in the pooled rate | Gives a number to "IFEval weighs most" | CPU (`t37.wordshare.*`) |
| 11 | `round1/s4-rq1-arr.md` #2 | 9.3 → 31.1 (es), 7.0 → 21.4 (en) | Rate in the no-co-reveal bin, k = 1 → 4 | Whether joint commits explain the rise | Register from `mechanism.csv` |
| 12 | `round2/s6-rq3-evidence.md` N3; `round2/s6-rq3-arr.md` N1; `round2/s6-rq3-newcomer.md` N9 | NLD L2R → PARD: +1.0 [−1.0, +3.0] | Like-for-like analogue of FD's +3.0 | The response says the text gives this; it does not | CPU |
| 13 | `round2/s6-rq3-evidence.md` N5 | 0.23 [−0.08, 0.73] | Planner share of the gap, final-answer extractor | Bounds "small and uncertain" | CPU |
| 14 | `round2/s6-rq3-evidence.md` N11 | Extra gap on the 178 pairs below the cap: std +14.6 [+6.2, +23.6] (L2R), +15.2 (PARD); final +9.0 [0.0, +18.0], +11.2 | Truncation check | Answers the cap caveat | CPU |
| 15 | `round1/s6-rq3-newcomer.md` | −12.0, −16.0, +4.5, −3.0; "about a quarter" | Spanish and English changes, planner share | Mostly covered by `gap.*` keys | Arithmetic |
| 16 | `round1/s6-rq3-arr.md` W2, W3 | Log-odds gaps; minimum extractor disagreement counts | Robustness to scale | Gap robustness | Arithmetic |
| 17 | `round1/s3-setup-evidence.md` N3; `round2/s3-setup-evidence.md` | NLD Top-k 1.85 / 3.43 (es), 1.86 / 3.45 (en) vs printed 1.77 / 3.32 | Tokens per pass under the stated definition | Needed only if one definition is used everywhere (partly done by redefinition) | CPU |
| 18 | `round1/s7-rq4-arr.md` W8 | Passes-per-word es/en ratio 1.270 → 1.165 (change −0.105 [−0.141, −0.069]); es−en tokens per pass −0.136 → −0.051 (change +0.085 [+0.009, +0.161]) | Spanish–English cost gap before and after the fine-tune | Only sense in which the fine-tune helps Spanish more; links §7 to the thesis (conditional on H3) | CPU (`ft-es` items) |
| 19 | `round1/s7-rq4-arr.md` | −0.11 [−1.83, +1.61] | Pooled PARD−AR without Japanese (with Japanese: `nld.dacc.pooled10`, registered) | Shows the pooled result depends on Japanese | CPU |
| 20 | `round1/s7-rq4-arr.md`; `round2/s7-rq4-arr.md` N1 | r = −0.65 [−0.92, +0.03] (token cost vs tokens per pass, nine languages) | Completes the competence sentence | Arithmetic on registered keys |
| 21 | `round1/s7-rq4-arr.md` | −0.80 / −0.86 | Output-side cost vs tokens per pass | Better cost axis for Figure 4; tiny n | CPU |
| 22 | `round1/response-s7.md` #12, #16, #25 | Bengali 323 vs 303 tokens; length ratio 0.97–1.07; 43%; Japanese cap 9.0 vs 6.0 | Output length, cap rates | Caveats in §7 and App F | CPU or arithmetic |
| 23 | `round2/s7-rq4-arr.md` N2 | "22% fewer passes" | Pass saving behind the 1.24× time | Sharpens the wall-clock sentence | Arithmetic |
| 24 | `round2/s3-setup-arr.md` N5 | IFEval sensitivity: +3.2 on 434 pairs vs +2.4 on 491 | The registered IFEval sensitivity without language and length instructions | Closes "the paper reports neither" | CPU |
| 25 | `round1/s8-conclusion-arr.md` | 19 of 200 gold answers ≥ 1,000, written with English separators | Number-format artefact check | One sentence ruling out an extractor confound in Spanish MGSM | Count from items |

Registered later (so not a gap): `rel.pooled.k4k1.*`, `c2.share.k4.*`, `c2.checked.share.*`, `armnap.opw.wb.pooled.es`, `armsb.opw.wb.pooled.es`, `armsb.opw.score.mgsm.es`, `c1.flores.diff`, `c2.pooled.qwen.*.permulti`, `nld.tpf.pard.sw.nocut`, `gap.qwen.std.gap`, `nld.corr.acc.nine`, `nld.p4.tier0/tier2`. Registered but in no section: `gap.fdvsnld.*`, `pvt.wb.pooled3.es`, `sq.orderone.es`, `sq.wb.par.diff`, `c2.pooled.{l2r,pard}.en.perchecked`. Excluded because quoted from result files, not computed: gate statistic (−1.0 / 0.0), pilot 13.2 / 9.6, argmax disagreement 22.5%.

### 2c. Exploratory entries behind headline claims

Source: `generated/check_report.md`, section "Computed here with no published counterpart" (1144 entries). The five to ten below are the ones the abstract, introduction and conclusion depend on, in the order they matter.

| # | Key and value | Where used | Why it matters | Flagged by |
|---|---|---|---|---|
| 1 | `t37thr.pooled.est` +0.16, `.ci` [−0.20, +0.49] | Abstract l.4; intro item 1; conclusion; Limitation 1 | Limits the registered +7.75 to forced parallelism; the most important headline | `round2/s4-rq1-evidence.md` N4: driven by IFEval; MGSM +0.20 [+0.02, +0.38], FLORES+ +0.43 [+0.33, +0.54]. Response marks "not done (cut)" |
| 2 | `rel.pooled.k4k1.ratio` 1.05, `.ratio.ci` [0.64, 1.67] (and `.es` 4.48, `.en` 4.28) | Intro item 1; conclusion. The abstract's "similar factor" rests on it without printing it | How the paper reads +7.75 as a shared multiplicative factor; the interval is wide | `round2/s4-rq1-evidence.md`; `round2/s8-conclusion-arr.md` N3 (interval added to conclusion only) |
| 3 | `order.k1.es.out.share` 17.8, `order.k1.es.breaks.out.share` 60.8 | Abstract l.6; intro item 2; conclusion | Only evidence for the "second mechanism" hypothesis | `round1/s5-rq2-arr.md` ("an inference, not a finding"); `round2/s1-intro-evidence.md` |
| 4 | `order.opw.es.breaks.out.share` 46.6 | Intro item 2; conclusion | The conclusion's order claim; its complement (53.4% in-order) has no key | `round2/s5-rq2-newcomer.md` N4 (MAJOR) |
| 5 | `wb.pooled.l2r.es` 0.21, `wb.pooled.pard.es` 0.42, `wb.pooled.qwen.es` 0.17 (and `wb.pooled.qwen.en` 0.24) | Abstract; intro item 2; conclusion | The paper's main practical message (decoding at the frontier) | `round1/s1-intro-evidence.md`, `round1/s8-appendix-evidence.md`: the old "removes both mechanisms" was an OVERCLAIM; `s3-setup-arr.md`, `s5-rq2-arr.md`: near the false-alarm floor; the Qwen rate bounds false alarms only if Qwen's outputs contain no real breaks |
| 6 | `wb.pooled.l2r.vsqwen.es` +0.05 [−0.03, +0.13], `wb.pooled.pard.vsqwen.es` +0.25 [+0.18, +0.33] | Intro item 2; conclusion; underlie "at the level" and "above it" | "At the AR level" here means an interval that includes zero, not shown equivalence | Added after round 1 (`round1/response-s5.md` item 4) |
| 7 | `gap.fdl2r.extra` +10.0, `.ci` [+1.5, +18.5] (also pending H5) | Abstract l.8; intro item 3; §6; conclusion; Limitation (unvalidated extractors) | Lower end of the "+10.0 to +15.0" headline | `round1/s1-intro-newcomer.md` S10 (pending H5); `round2/s8-conclusion-arr.md` (abstract lacks "exploratory"); `round2/response-s8.md` item 4 |
| 8 | `gap.nldpard.extra` −0.5, `.ci` [−6.0, +5.5] (also pending H5) | Intro item 3; conclusion; Limitation "small samples"; basis of the abstract's "does not detectably change" | The NLD-3B claim | `round1/s8-appendix-evidence.md` (OVERCLAIM, reworded); `round1/s6-rq3-evidence.md` (name the final-answer extractor) |

The abstract never uses the word "exploratory". It says the detector and extractors "lack human validation", which round-2 reviewers flagged as not enough.

### 2d. Pending entries (gap runs H2, H4, H5), by paragraph

Counts from `reviews/material/registry-used.md`, matching `generated/registry.json`: 116 pending entries used (46 H2, 5 H4, 65 H5).

**H2: one cell, plain Top-k at k = 2 on Fast-dLLM v2 (MGSM es and en), rerun on `fs-l4` (about 0.35 L4-h). Approved, not launched.**
- Changes nothing numeric by itself. Preregistration (`specs/paper_gaps/preregistration.md` §2): if all 400 items match, "nothing numeric" changes; if fewer, the cross-machine contrasts get a stated limitation. Rerunning Threshold would be "a new decision for Ciro".
- The abstract does not depend on H2.
- Paragraphs: `04-rq1.tex`, "Task scores fall further in Spanish on MGSM and FLORES+" (`sq.parconf.diff`, `.ci`: 2 keys); `05-rq2.tex`, "Order crossed with parallelism" (8 keys); "Relation to earlier work" (2 keys); `generated/tables/tab-square.tex` in §5 (38 keys).
- **Problems:** §5 l.77 misdescribes H2 (see Part 1). H2 is tagged on every `sq.*` key, including within-machine steps (`parconf` ran on one VM; `parfront` on another). The cross-machine contrasts that H2 actually bears on carry no tag: the `arm.*` contrasts (+4.5 [−2.5, +11.5], used by the conclusion) and the conclusion's PARD 0.21 against Threshold 0.87.

**H4: NLD-3B and Fast-dLLM v2 at k = 1 and k = 4 in es, en, de, fr, ru (about 3.5 L4-h). Approved, not launched.**
- Changes the numbers only by a rerun: NLD has no k = 1 cell today, so its Table 3 row is a k = 2 to 4 rise. H4 would add k = 1.
- The abstract does not depend on H4.
- Paragraphs: `generated/tables/tab-contrast.tex` (Table 3, §4), NLD MGSM row: `nld.rise.mgsm.es/en/diff/diff.ci/pairs` (5 keys). The paragraph "Two other models, not replications" says "Spanish rises more than English in every row of Table 3" but prints none of these keys.

**H5: a blind human labelling round of the final-answer MGSM extractor (no GPU, not yet started). 53 exploratory keys plus 12 measured accuracy cells.**
- Labels alone change no value; they give the extractor's error rate. Values change only if the extractor is fixed and the stored outputs rescored.
- The abstract depends on H5: `gap.fdl2r.extra` is printed there, and `gap.nldpard.extra` underlies a sentence.
- Paragraphs: abstract (`gap.fdl2r.extra`, 1 key); intro item 3 (4 keys); `06-rq3.tex` "Under both extractors the extra gap is a Spanish loss" (8 keys); "With the weights fixed, diffusion decoding leaves no detectable change" (11 keys); "Why the converted model has a wider gap: three hypotheses" (2 keys); `tab-gap.tex` (34 keys); `07-rq4.tex` "Accuracy: no detectable loss" (4 keys); `08-conclusion.tex` (3 keys); `09-limitations.tex` items "Unvalidated MGSM extractors" and "Small samples" (3 keys); `10-appendix.tex` "The two MGSM extractors", `tab:extr` (20 `extr.disagree.*` keys); languages table (`nld.noans.*.te`).
- **Problem:** the +15.0 end of the abstract's range comes from the standard extractor, which is also unvalidated but untagged. H5 covers only the final-answer extractor.

### 2e. Passages the responses flag as "least sure", or doubt in other words

- **`round1/response-s6.md`, "Least sure sentences"** (the only explicit section):
  - "Both intervals contain zero … because MGSM alone has little power at two points": the reason has no key (the registration says 8–10% power).
  - "If the data cause the widening, they act on the reasoning and not on the language of the answer": rests on 97.0 vs 97.5% from an unvalidated language check, with no Qwen baseline.
  - "A conversion with causal attention … would refute it": no source shows such a conversion is feasible.
  - Open item 8: the fastText identifier's validation was not read; the text says only "a language check".
- **`round1/response-appendix.md`:** item 16 / C.2 (could not confirm in the code whether the per-item-mean and IFEval sensitivities were computed); the 4,000-resample exception and the Q3a.3 gate outcome were left out; item 11 (the splice example is constructed because metric rows are gitignored).
- **`round1/response-s3.md`, Open:** could not verify the "detector needs dictionaries" reason for using only Spanish and English; the second machine's path, the pooling date, the "main model" reason and the pilot's role need confirmation.
- **`round1/response-s4.md`:** the NLD-3B FLORES+ preamble heuristic is "not verified; no key".
- **`round1/response-s7.md` #13:** "extractor built for es/en" for Telugu not verified.
- **`round1/response-s8.md`:** the licences are the reviewer's reading of `benchmarks.py`, not verified; the sheet sizes (50 unflagged words vs 400–800 planned, `spec.md:665`) not verified.
- **`round2/response-s3.md`:** N1 (did not repeat "audited the detector on pilot outputs", unverifiable); N3 (did not recompute 1.85 / 3.43); Open 3 (first-experiment denominator not checked against the loop); Open 5 ("No was out of reach" rests on the reviewer's interval-width arithmetic).
- **`round2/response-s4.md`:** the Figure 2 caption's "x below k" explanation needs a human check against the decode loop; the Threshold +0.16 reading rests on an unmatched dose; "most of the factor is exposure" has no exposure-ratio key.
- **`round2/response-s7.md`:** N3 / Open: P4 "not borne out" rests on the reviewer's recomputation, now checkable through `nld.p4.tier0/tier2`; a human must confirm them. The reviewers' recomputations (+0.96, −0.65, 1.5 vs 1.8) are exploratory.
- **`round2/response-appendix.md` m11:** IFEval_es counts come from an agent-reported line that was never verified, yet the registry marks them measured.

---

## 3. Decisions for the human author

Merged from round-1 SYNTHESIS Part E, both revision guides, and the "open for the human author" sections of all response files. Items the round-2 revisions made moot are at the end.

| ID | Decision | Raised by | Options and cost |
|---|---|---|---|
| **D1** | **Page budget.** Main text about 13.5 to 13.8 pages against 8 | SYNTHESIS E9; 8a (desk-reject risk); length items in every response | (a) Move blocks to the appendices, following the response cut orders (see Part 4). Cost: rewriting Sections 2–7 and the pointers in the introduction and conclusion; no GPU. (b) Submit over length (ARR does not accept). |
| **D2** | **AI-assistance disclosure (ARR checklist E1)** | SYNTHESIS E13; response-s8 "E1"; response-appendix | Checked: App A l.25 says an AI assistant drafted the plans; App H l.1057 says an AI agent launched the jobs and "a human approved each checkpoint". The paper text's AI drafting and the AI review rounds are not disclosed; there is no checklist file in `paper-acl/`. (a) Full disclosure as response-s8 drafts it (specs, code, GPU launches, drafting, AI reviewers, which numbers a human re-checked; today none is recorded). Cost: writing the answer, plus a human re-check if you claim one. (b) Minimal wording (understates what the files record). Either way, confirm "a human approved each checkpoint" and the worker's model name. |
| **D3** | **Fine-tune: main text or appendix** | E6, D13; 7a and 8a (appendix until H3); 7n (keep); response-s7 #1 | Section 7 is now "RQ4: Eleven Languages and a Fine-Tuning Pilot"; the abstract and conclusion do not mention it; the round-2 7a review closed the "remedy" item. (a) Keep it as a pilot: no cost; risk that H3 shows M0 at a lower τ matches M2, leaving the second half of §7 without a result. (b) Run H3 first (part of D4), then decide. (c) Move to App G: rewrite about half of §7, intro item 3 and Limitation 11; saves about 0.7 page, which helps D1. |
| **D4** | **GPU runs before submission** | E11; 5a, 6a, 8a, 8n; response-s5 #2, s6 #7; response-appendix #1 | H2 to H4 approved and prepared (`specs/paper_gaps/preregistration.md`); App A says "None is in this paper". (a) Run them: H2 about 0.35 L4-h, all three about 5.3–5.5 L4-h (8a's figure, unverified). Integrating means rewriting the machine caveats (§3, §5) and fine-tune (§7). (b) Don't run them: delete the "Gap runs" row of App A's table and the "planned rerun" and "pending" sentences. (c) Extra runs: the AR model NLD-3B started from (Ministral 3 3B) on the 400 MGSM items (6a, 8a), the only test of the joint-training reading; wall clock against AR at the main batch size (8a Q8); Threshold or k = 1 reruns (the H2 plan calls these "a new decision for Ciro"); FLORES+ grouping arms (5a). Fix the §5 l.77 misdescription either way. |
| **D5** | **Human labelling** | E12; 3a, 8e (H1); 6a, 7e (H5); 6a, 8e, 8n (preamble heuristic); response-s6 #4, #6; response-appendix #6 | (a) H1: detector sheets already drawn (100 flagged and 50 unflagged words per language, plus an agreement sheet): precision with Wilson intervals and κ, no recall. (b) H5: extractor disagreements (Qwen 23 and 27 of 200; L2R 7 and 9; NLD AR English 163 of 200): settles which extractor leads §6 and the range. (c) Precision of the preamble heuristic and its language. (d) Human-corrected Q2 verdict of the fine-tune plan. (e) None; keep "lack human validation". Any labelling makes checklist section D apply. Do (a) and (b) first. |
| **D6** | **Ratify the lead's framing decisions** | Both revision guides; E2, E3, E5, E14, E15 | The text now calls commit order a hypothesis (abstract l.6; §5 l.52). That reverses the round-1 guide's recorded decision to present the second mechanism as a finding (outline §5 P4, 2026-12-09). Others: the stricter "exploratory" label for the pooled contrast against the checkpoint plan's "Yes"; "most of it is not a cost of parallel commits"; one widening range (+10.0 to +15.0); the per-checked-word fragility denominator; the new nine-language accuracy correlation (§7 l.43, no "exploratory" label). Ratifying costs nothing; reverting means rewriting the abstract, introduction, §5 and conclusion. Eight round-1 reviewers asked for hypothesis wording, and round 2 accepted it. |
| **D7** | **Title: "Remedies"** | E1; 1a, 1e, 7a, 7n, 8n | `main.tex` l.22 still says "Causes and Remedies". "Remedy" appears nowhere in the sections; the fine-tune checks do not pass; one of the "causes" (order) is a hypothesis. Options (title line only): keep; "…: Causes"; 1a's "…: Word Boundaries, Decoding Order and the Model"; 1e's "…: Mechanisms and a Fine-Tune". Every reviewer who addressed it drops "Remedies". |
| **D8** | **Registration framing** | E10; 4a Q1; response-s1 #3, s7 #4, appendix; response-s3 #2, appendix #3, s6 #1 | Mostly moot: "the preregistration approved on 2 November" and "the checkpoint plan" are used throughout; App A says the plans are dated files "not entries of a public registry". Still open: (a) the fine-tune wording is inconsistent (intro l.32 "planned check"; §7 l.61 "registered check … never frozen"; Table 6 caption "two registered checks"); pick one. (b) Ship anonymized, timestamped copies of the plans (cost: scrubbing names and VM labels). (c) Confirm App A's "no human other than its approver reviewed it" and "four of six headed draft". (d) Confirm the L2R MGSM cell ran after the checkpoint-4 plan (§6 l.15 calls its extra gap a registered estimate). |
| **D9** | **Release, licences, anonymity** | E13; response-s1 #2, s8 #6; response-s1 #4, appendix #7 | The paper has no release statement or licence text. Decide: whether to release `items.csv`, traces and code (all gitignored today); the FLORES+ gate, since outputs contain its translations; the licences 8a read from the code, unverified (MGSM and FLORES+ CC-BY-SA-4.0, IFEval Apache-2.0, IFEval_es CC-BY-4.0). Scrub "Ciro's VM" and "Franco's VM" from any supplement. Cost: one sentence plus scrubbing. |
| **D10** | **Citations needing a human choice** | Several | **lm-evaluation-harness:** §3 l.32 cites `biderman2026lessons` for the extractor; the log marks it "no"; the harness README asks for the Zenodo record (Gao et al., v0.4.3, doi 10.5281/zenodo.12608602; we ran 0.4.13); the bib year 2026 is wrong for a 2024 arXiv paper. Options: keep, add a Zenodo @software entry, or both (3e defers to you). **wordfreq:** App B l.484 and App H name "wordfreq 3.1.1" with no citation; the README's citation is Speer 2022, Zenodo v3.0.2 (doi 10.5281/zenodo.7199437), a different version. Options: an @software entry, a footnote, or nothing; the Hunspell dictionaries and langdetect are also uncited. **IFEval_es:** no paper; §3 l.24 gives the Hub ID in a footnote plus `zhou2023ifeval`; optional credit to the curator (BSC-CNS, ILENIA); `grandury2025laleaderboard` is in the bib but is not the source, so delete it. **Related:** `joulin2017bag` and `joulin2016fasttextzip` are read and in the bib but uncited (§6 l.48 says only "a language check"); the Bactrian-X and GSM8K-es datasets (App G) are uncited (my observation, no reviewer raised it). |
| **D11** | **Unread papers the bibliography could cite** | 2a W11, W12; 7a W7; 7e; response-s2; response-appendix #4 | See the table below. |
| **D12** | **Figure 1 model** | E8; 1a Q7; response-s1 (both rounds) | Figure 1 shows NLD-3B; finding 1 is about Fast-dLLM v2. Redraw from Fast-dLLM v2 with the same selection rule (CPU, if stored traces exist), or keep and give the reason in one sentence. |
| **D13** | **CPU analyses to run and register before submission** | r1 s4 #7, s5 #3, s6 #5; r2 s4, s5 #3, s6 #3 and #4, appendix #2 and #6 | Order controlled for confidence and word length; intervals for per-checked-word ratios; Qwen language fidelity (§6 says "not scored"); a translation-line scorer for FLORES+ in §4 and §5 in place of the first-line cut; NLD's FLORES+ outputs rescored for preambles (−16.0 into Spanish); the 178-pair recompute below the length cap; the L2R gate statistic; pilot contrasts at batch sizes 1 and 16; non-repeated-word denominators; the IFEval sensitivity. Each adds text, which conflicts with D1. |
| **D14** | **Smaller wording choices** | Various | Abstract l.4 "a contrast fixed before the main runs" lacks "exploratory"; L2R "at the AR level" with interval [−0.03, +0.13] allows a small excess; NLD's FLORES+ drop is not in the introduction; the Fayyaz et al. credit was cut from §7 and the conclusion; the NLD FLORES+ row of Table 3 and the §5 title; no reason given for the margin of 1 break per 100 words or for testing word form in Spanish and English only; the P4 values are a reviewer's recomputation no human checked; practice 3 compares one benchmark across two machines; whether to restore §2's opening paragraph. |

**D11 detail, unread papers:**

| Paper | Suggested by | Read? |
|---|---|---|
| Fu et al. §3.3 (M2 loss) | 2a W11, 7a W7, 7e; response-s7 #3; response-appendix #4 | **No.** §7 l.53 and the Table 6 caption already rely on it. Read it first or reword. |
| Fork-dLLM (Frković 2026), RPD (He 2026), frontier gating (Yeom 2026, origin of "frontier"), CD4LM (Liang 2026), EB-sampler (Ben-Hamu 2025), APD (Israel 2025) | 2a W12 (from Makarov §7) | No; not in the bib |
| Zheng et al. 2025, "Broken tokens?" | 2a W12 | No; not in the bib |
| Ács 2019 | 2a, 2e #33 (optional) | No; not in the bib |
| Ni et al. Fig. 3 (k = 1 competitive) | 2e r2; response-s2 | Reviewer read the PDF; not in the log |
| NLD 45B SFT, and whether ours is the instruct checkpoint | response-s2 | Unverified |
| Already in bib, read at abstract or intro level, not cited: `zhong2026parallelism`, `zhang2026generationorder`, `sakurai2026unmaskingpolicy`, `whalen2026speculate` (2a W12); `kocabay2026diffutron` (declined in round 2) | | |
| Dropped in round-2 cuts: `li2026lsp`, `hersche2026codila`, `ghazvininejad2019maskpredict`, `kim2025trainworst`. Never suggested by a reviewer: `kim2025rainbowpadding`, `zhang2026fewstep`, `zhu2026copsd`, `ye2025dream` | | |

**Moot after round 2 (checked in the current text):**
- "Lies in the model" is gone.
- RQ1 is retitled; the Threshold contrast sits next to +7.75.
- k = 8 is reported (§4 l.34, App B).
- Validation bars are stated (App A l.68).
- One widening range is used everywhere.
- The cause of M0's two-point difference is named in §7 l.60.
- "Pace control" is gone; so is §4's stale pointer to §5.
- `nld.corr.acc.nine` and `nld.p4.*` are registered (their status label is the open part).
- The pilot's role and dates are settled (App A).
- `cost.total` is in the compute table.
- "Eight of the nine other languages" is applied.

---

## 4. Page budget

**Measured.** Word counts from `analysis/keys_used.py` (each `\N{key}` counts as one word; figure captions in the section files are included; tables from `generated/` are not).

| File | Words | Pages (estimate) | Floats (height, estimate) |
|---|---|---|---|
| 00-abstract | 216 | 0.28 | none |
| 01-introduction | 811 | 1.18 | Fig 1, column, 0.42 (0.21 page) |
| 02-background | 1,170 | 1.60 | Table 1, column, 0.20 (0.10 page) |
| 03-setup | 1,113 | 1.72 | Table 2, full width, 0.28 |
| 04-rq1 | 1,077 | 1.83 | Fig 2, full, 0.37; Table 3, full, 0.38 |
| 05-rq2 | 1,426 | 2.48 | Fig 3, column, 0.55 (0.28 page); Table 4, full, 0.43 |
| 06-rq3 | 1,173 | 1.86 | Table 5, full, 0.32 |
| 07-rq4 | 1,298 | 2.20 | Fig 4, full, 0.33; Table 6, full, 0.28 |
| 08-conclusion | 292 | 0.36 | none |
| **Counted main text** | **8,576** | **about 13.8** | floats about 3.0 pages |
| 09-limitations (not counted) | 491 | about 0.7 | none |
| 10-appendix (not counted) | 12,197 | pages 16–38 | Tables 7–25 and more |

Section 8 ends on page 14, right column, line 1040 of `paper.txt`. Limitations runs to page 15 line 1113; references start on page 15. The brief's 13.4 pages is therefore slightly below this measurement. The ARR rule that Limitations and appendices do not count is from memory and was not checked here.

**Calibration.** 8,576 words fill about 10.5 pages of text once floats and title are removed: about 815 words per page. The brief's 850 gives a slightly smaller estimate.

**Abstract claims** (for the variants):
- A1: English-only evidence on word form.
- A2: Fast-dLLM v2 at one token per step writes 2.36 breaks per 100 Spanish words, against 0.14 in English.
- A3: four tokens per step multiply both rates by a similar factor; the Spanish rise is larger by +7.75 [+6.50, +9.04], fixed before the main runs.
- A4: under Threshold (1.59 tokens per pass) the difference is +0.16 [−0.20, +0.49].
- A5: at k = 2, forbidding two pieces of one word in one step changes the Spanish rate by −4.73 against a placebo, with no detectable change in accuracy.
- A6: at k = 1, out-of-order multi-token words (17.8%) hold 60.8% of the breaks; we hypothesize a second mechanism.
- A7: L2R gives 0.21, at the AR source model's level (0.17); PARD gives 0.42, above it.
- A8: on MGSM the Spanish–English gap is +10.0 to +15.0 points wider than the source model's, with one token per step.
- A9: with weights fixed, NLD-3B's gap does not detectably change between AR and diffusion modes.
- A10: the detector and extractors lack human validation.

No abstract claim comes from RQ4 (A9 is in §6). Moving RQ4 to the appendix therefore costs the abstract nothing.

### Variant A: RQ1 and RQ2 central, RQ3 short, RQ4 in the appendix

**Moves:**
- §7 (all) to App F (eleven languages) and App G (fine-tune), with Fig 4 and Table 6. Keep one 40-word pointer in the conclusion. Saves about 1,260 words and 0.61 page of floats. Also drop the RQ4 sentences of intro item 3.
- Intro: compress items 1–3 (437 words) to about 180. Saves about 260.
- §2: "Order" to about 80; "Failures of parallel commits" to about 120; "Languages and tokenization" to about 70; "Training for parallelism" to one clause; "Masked and block diffusion" to about 100. Saves about 430.
- §3: "Registration" to about 60 (history to App A); "Machines and determinism" to one sentence; drop the NLD-3B and fine-tune definitions; shorten benchmarks. Optionally make Table 2 column width (0.28 to about 0.15 page). Saves about 380.
- §4: keep Fig 2 and Table 3. "Test and registration" to about 70; "A fixed k is a probe" to about 70 (loop, cap and k = 8 to App B); "Exposure and detector coverage" to App B. Saves about 400.
- §5: keep Fig 3 and Table 4. Drop "Finding"; "Question and design" to about 170; "Breaks remain" to about 150; "Relation to earlier work" to about 60; "Tokens per pass under PARD" to App C; "Order crossed with parallelism" to about 90. Saves about 450.
- §6: keep Table 5. "Question" to about 50; "Under both extractors" to about 60 (keeping +10.0 and +15.0); "Most of the extra gap" to about 150; NLD-3B paragraph to about 100; "three hypotheses" (315 words) to App with a one-sentence pointer; FLORES+ paragraph to App C. Saves about 740.
- §8: to about 180. Saves about 110.

**Result:** about 4,310 words stay; floats: Fig 1, Tables 1–5 (except Table 2 if shrunk), Figs 2–3, about 2.37 pages.

**Estimate:** 4,310/850 = 5.07 + 2.37 + 0.25 title = **about 7.7 pages**, about 7.9 at 815 words per page. Tight; no allowance for float waste. Backups: Table 2 at column width (−0.13 page); move the bottom block of Table 4 to App C (about −0.2).

**Abstract claims:** all of A1–A10 keep support in the main text. A8 depends on both extractor blocks of Table 5 and the two values in the shortened "Under both extractors" paragraph. Variant A gives up no abstract claim.

### Variant B: all four RQs, each cut to a core paragraph and one float

**Common cuts:** intro to about 450 words (four contributions of about 40 words each); background to about 500 (Table 1 folded into "Planners", saving 0.10 page); setup to about 600; conclusion to about 180.

**Per RQ:**
- §4: keep Fig 2; Table 3 to App C with the registered row in the text. Core about 490 words including the caption.
- §5: keep Fig 3; Table 4 to App C. Core about 605 words.
- §6: keep Table 5. Core about 330 words: "Most of the extra gap" (about 150), NLD-3B (about 100), one sentence of hypotheses.
- §7: keep Fig 4; Table 6 to App G. Core about 410 words.

**Result:** about 3,780 words; floats about 1.79 pages.

**Estimate:** 3,780/850 = 4.45 + 1.79 + 0.25 = **about 6.5 pages** (6.7 at 815). About 1 page of slack; restoring Table 4's top block (about 0.22 page) and about 300 words of RQ2 gives about 7.4 pages.

**Abstract claims:**
- Kept with support: A1, A2, A3 (Fig 2a; per-benchmark rows to the appendix), A4 (Threshold diamonds in Fig 2), A5 (Fig 3), A8 and A9 (Table 5), A10.
- **Weakened:** A6 (its order counts and caveats move to the appendix, leaving two sentences); A7 (Table 4 and the order-by-parallelism crossing leave the main text, so the numbers stay without full context).
- B needs one more abstract sentence (about 30 words) to justify the RQ4 space, because RQ4 has no abstract claim.

### How the cuts relate to the response files

- **Followed:** round-1 s7 "If the section must shrink" (order a to f) and round-1 s6 preference order; the round-2 and round-1 s4 "For the appendix" lists (k = 4 loop and length-cap shares, k = 8, per-checked and per-multi ratios, per-benchmark Threshold contrast); round-2 and round-1 s5 lists (k = 4 arms, IFEval tokens per pass); round-1 s3 (registration dates, commits and deviations to App A; machine and batch detail to App D).
- **Not in any list (new):** moving the RQ3 "three hypotheses" paragraph (315 words) reopens a request from round-1 s6 item 14; moving Table 3 and Table 4 (the responses only moved numbers, never main tables); folding Table 1 into text; shrinking Table 2 to column width; round-1 s1's appendix note on Fig 1 (both variants keep Fig 1).

**What is measured and what is estimated:** word counts per file and paragraph are measured. Page figures, float heights (read off the page images to about ±0.03 page), the words kept after each shortening, the 850 and 815 conversions and the final totals are estimates. Float placement can add 0.1 to 0.3 page of white space that was not modelled.

---

## 5. What the round-2 judges agree the paper now shows

At the strength the round-2 reviews accept:

1. **The Spanish excess under parallel commits is real at four tokens per step on MGSM, and it is a factor, not a Spanish-specific effect.** The contrast is +7.75 [+6.50, +9.04], fixed before the main runs, with a shared multiplicative factor of 1.05 [0.64, 1.67]. With Threshold at 1.59 tokens per pass the difference is +0.16 [−0.20, +0.49], so most of the rise is forced parallelism.
2. **No detected accuracy change, read descriptively.** On the same machine, +7.0 [−1.0, +14.5] (across machines +4.5 [−2.5, +11.5]). Forbidding two pieces of one word in one step cuts the Spanish rate by −4.73 against a placebo.
3. **Commit order is a partial hypothesis.** Out-of-order multi-token words hold 60.8% of the breaks at k = 1 and 46.6% at k = 4; this is stated as a hypothesis, not a finding.
4. **Frontier decoding reaches the AR source model's level for word form.** L2R gives 0.21 against 0.17 for Qwen (an interval that allows a small excess); PARD gives 0.42, above it (+0.25 [+0.18, +0.33]).
5. **Most of the conversion's extra gap is there with one token per step.** It is +10.0 to +15.0 points on MGSM (the range the paper now uses everywhere); PARD adds +1.5 [−2.0, +5.5]; the Spanish loss holds under both extractors.
6. **The NLD-3B model shows no detectable change on MGSM** when the weights are fixed (exploratory).
7. **The eleven-language half of RQ4 holds:** with fixed weights, PARD shows no detectable loss (pooled +0.5 [−1.2, +2.2]), and the text says losses of 6 to 10 points are not excluded. The fine-tune is framed as a pilot: neither registered check passes, and rescaling confidence alone reaches M2's tokens per pass.
8. **The registration history is told once and dated;** the limitations are honest about the detector, the extractors and the single-τ, single-window design.

Nothing in this list has been reviewed by a human.

## 6. Whole-paper reviews (added by the lead after this file was written)

Two rounds of three fresh Opus reviewers each read the compiled paper in ARR form
(`reviews/paper-round1/R*.md`, `reviews/paper-round2/R*.md`). Between the rounds the text was
revised without changing the title, the structure or the length (`reviews/paper-round1/response.md`).
No revision followed round 2: its objections are the open objections of this pass.

| Reviewer profile | Round | Soundness | Excitement | Overall | Reproducibility |
|---|---|---|---|---|---|
| Decoding of diffusion LMs | 1 | 3 | 2.5 | 2.5 | 3 |
| Multilingual evaluation | 1 | 2.5 | 3 | 2.5 | 3 |
| Rigor and reporting | 1 | 3 | 3 | 2.5 | 4 |
| Decoding of diffusion LMs | 2 | 2.5 | 3 | 2.5 | 3 |
| Multilingual evaluation | 2 | 2.5 | 3 | 2.5 | 4 |
| Rigor and reporting | 2 | 2.5 | 3 | 2.5 | 3.5 |

Overall 2.5 on the ARR scale is between "resubmit next cycle" (2) and "Findings" (3). The scores
did not move between rounds because what the reviewers object to cannot be fixed by wording.

Open objections of round 2, in the reviewers' order of weight:

1. **The detector has no human validation and behaves differently in the two languages** (all
   three, both rounds). It checks about 88% of Spanish and 55% of English multi-token words and,
   on the fluent text of the AR model, flags 0.48 Spanish against 3.91 English words per 100
   multi-token words. Closing it: label the annotation sheets that already exist, with two native
   annotators per language, and add flagged words from the L2R, PARD and Qwen cells.
2. **Title and framing against the paper's own data** (all three). The Spanish excess is there at
   one token per step under confidence order; four tokens per step multiply both languages by a
   similar factor; under Threshold the contrast is +0.16, inside the margin. The reviewers read the
   title as holding only because "parallel decoding" is defined to include one token per step.
   Closing it: the author's decision on the title and the framing (the text already says what the
   data show).
3. **The order effect crosses two machines, and the English Threshold cell is low** (R1, R3). It
   scores 73.0 against the 84.8 that Makarov et al. report at the same window, so our PARD minus
   Threshold step (+10.5) exceeds their +1.9. Closing it: rerun Top-k k = 1 and Threshold on the
   machine and code revision of the frontier cells (the planned gap run H2 covers k = 2 only).
4. **"Order as a second mechanism" is not tested by an intervention** (R1). By the reviewer's
   arithmetic on the appendix counts, most of the breaks left under one-per-word fall on words
   committed in order. Closing it: a word-serial or no-right-anchor arm at one token per step.
5. **Language is confounded with tokenization, and measurement differs across languages** (R2).
   Two languages; FLORES+ scored on the first line, which is a preamble for part of the Spanish
   outputs; token caps truncate Spanish more; extractors unchecked on Spanish number formats and
   non-Latin scripts; "eight of nine languages" rests on point estimates. Closing it: more
   languages for the fixed-k contrast (gap run H4), rescoring FLORES+ on the translation line
   everywhere, an extractor audit (H5).
6. **Abstract and conclusion still report two comparisons near the detector's floor** (L2R "at the
   level of the AR model", Threshold +0.16) that Section 3 and Limitation 1 say cannot be read
   without labels (R3). Closing it: a rewording decision, or the labels of item 1.
7. **Length**: about 13.8 pages of content against 8 (all). See Part 4.
