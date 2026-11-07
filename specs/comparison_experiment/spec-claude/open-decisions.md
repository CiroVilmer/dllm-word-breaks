# Open decisions: what a human must still decide or fix

> Written 2026-11-02 by the spec-writer agent from the decision files at commit `ea75b8c7b0a9411c96e9d6d0853003cb93a051b0`. No human has reviewed it. Order: conflicts (§1), blockers (§2), non-decided items most important first (§3), budget cut options (§4), arguments about decided items that I kept unchanged (§5), what I could not complete (§6). IDs `OD-n` are referenced from `spec.md`, `preregistration.md`, `results-schema.md` and `shells.md`.

## 1. Conflicts

**No `CONFLICT-n` item.** I found no two decision items that conflict with tied or missing dates. The near-conflicts I checked, and how each resolves:

| Where | Apparent conflict | Resolution |
|---|---|---|
| `decisions/01` Q2.2 | The question text names "the threshold cells of the other dLLMs" (decided 2026-11-01); the scope note limits the rule to Fast-dLLM v2 and Nemotron (decided 2026-11-02) | Later date wins: only the threshold models. The optional `LL-b32-t0.9` point, if run, is descriptive in Q2.2. |
| `decisions/04` §7 vs `decisions/01` Q2.9 | LLaDA at 1 token per step vs 2 tokens per step | Recorded consistency fix (2026-11-02): 2 tokens per step. |
| `decisions/01` Q2.4 vs `decisions/02` §1.3 | "at least 3 timing repeats" vs "5 warmup + 10 measured runs" | Not a conflict: 10 ≥ 3; this spec uses 5 + 10. |
| `decisions/03` §2 table vs §4 (Dream) | The table lists "top-k 50"; the decided recipe in §4 lists T 0.1, top-p 0.9, entropy, 2 seeds, without top-k | Not a conflict (an omission). The table row is unlabelled, so [proposed] per the file header: OD-14. |
| `decisions/01` E3a-1 | k = 1 decided in the sweep; "keep k = 1 only on a subsample" | The subsample is explicitly "not decided", a cut option (§4, X5). |
| `decisions/01` Q3b.1 vs `decisions/05` F3b.1 | Q3b.1 is "in Spanish"; F3b.1 shows "es and en" | Not a conflict: the English panel serves Q3b.3 (tier 2). Priority of the English arms: OD-50. |
| `decisions/03` §2 vs §4 (LLaDA optional point) | "Optional: block 32 + threshold 0.9" vs "Threshold: not used under pure diffusion" | Not a conflict: the optional point is block 32, not pure diffusion. |
| `decisions/02` §3 vs `decisions/01` Q2.1 | "No: it lies within a margin" vs "No: the 90% CI lies inside ±δ" | Not a conflict: `02` makes `01` precise. |

Human step H10: confirm this reading.

## 2. Blockers (nothing in the affected part can run until these are done)

| ID | Blocker | Blocks | Who acts |
|---|---|---|---|
| OD-1 | **Budget.** The decided tier-1 scope is about 710-760 L4-hours under the cost model of `spec.md` §12, against about 260-280 available [hypothesis, both]. No decided item was cut in this spec. A human chooses cuts after the pilot (§4) | everything after the pilot | team |
| OD-2 | **Broken-word validation labels.** 0 of 50 Spanish human labels and no English sheet exist; the gate needs about 100 flagged + 400-800 random unflagged multi-token words + 100 double-labelled words per language | decisions of Q3a.2, Q3b.1-Q3b.3 (runs can proceed; re-scoring only) | two students per language |
| OD-3 | **FLORES+ access.** `openlanguagedata/flores_plus` is gated; splits are unknown until access is granted | E0, every FLORES cell, the Q2.1/Q2.8/Q3a.1 FLORES decisions | one human with an HF account |
| OD-63 | **lm-eval replay is untested.** Scoring through a "replay" model is decided but must first pass a CPU test (`mgsm_native_cot_es --limit 3`); otherwise the scorers are re-implemented by copying lm-eval's regex and checkers [decided: Ciro, 2026-11-02, test later] | all scoring | developer |
| OD-65 | **Results CSV review.** `results-schema.md` is a shared contract; per `AGENTS.md` it needs one human review before code depends on it | WP-L, all shells | human reviewer |
| OD-4 | **Nemotron GPU gate** (Q2.8 is [agent's call], conditional). Not run; the 8B download (about 17 GB) needs approval; its revision is not pinned (candidate `16c67f05...`, reported by agent). Status of Q2.8: **conditional, not yet decidable** | Q2.8; Nemotron cells in E0, E2, E3a | human-run GPU test |
| — | **Harness work** per experiment (`spec.md` §10): dataset converters, scorers, language metrics, statistics, results CSV for E2 quality; timing mode and batched dLLM decoding for E2 timing; `topk` for block models and exposure metrics for E3a-1; the planner-interface PR for E3b | each experiment | developers (PRs for shared contracts) |
| — | **Approvals** (`AGENTS.md`): downloads over 2 GB; every GPU job; adding the approved dependencies to `pyproject.toml` | all GPU runs | human |

## 3. Non-decided items ([proposed], [pending], [agent's call]), most important first

"Default" is what `spec.md` and `preregistration.md` use until a human decides.

### 3.1 Items that change what a result can decide

| ID | Item | Label | Default used | Where |
|---|---|---|---|---|
| OD-29 | **SDE definition and verdict rule.** SDE = (z₁₋α/(2m) + z₀.₈₀) × SD / √n with α = 0.05, power 0.80, Holm worst case; verdict on the Holm-adjusted value; ranges → "can / cannot / depends"; recomputation rule after the pilot; "cannot decide at this n" never reported as "No". The equivalence-reach reading is narrower and also [proposed] | [proposed: spec-writer] | as stated | `spec.md` §2.8; `preregistration.md` §4 |
| OD-10 | **Pilot held out or not.** If held out, every n drops by 50 (MGSM 200, MMLU-ProX 538, FLORES 962, IFEval 491) | [proposed] (`decisions/01` §6, open) | SDEs given both ways; analysis default: held out | `spec.md` §2.2, §2.8 |
| OD-11 | Use MMLU-ProX validation (70) and FLORES+ dev (997) as pilot splits for those benchmarks, so their test n is not reduced | [proposed: spec-writer] | not adopted until approved | `spec.md` §2.2 |
| OD-33 | **E3 floor gate value** (Q2.1): Spanish score < 0.5 × the AR's Spanish score, or MMLU-ProX < 15% (chance 10% + 5 pp) | [proposed] (the floor's existence is decided; no value is) | as stated | `spec.md` Q2.1; `preregistration.md` Q2.1 |
| OD-44 | **Exposure threshold for E3b** (Q3a.3): 10%; runs if point estimate ≥ 10%, not if upper CI < 10%, else human | [proposed] (`decisions/01` §6) | as stated | Q3a.3 |
| OD-40 | **GPU-kernel-share bar** (Q2.6): 70%; CI-based labels | [proposed] (`decisions/01` §6) | as stated | Q2.6 |
| OD-35 | **Q2.3 primary outcome**: the es-en difference of log time ratios; "the dLLM is faster" per language is secondary. The decided question has two parts and `decisions/02` allows one primary per question | [proposed: spec-writer] | as stated | Q2.3 |
| OD-34 | **Q2.3 timing set**: MGSM-0 (all 250/lang) and FLORES (all 1012/dir) for the rule; MMLU-ProX and IFEval on 100-item subsamples (descriptive); 5 warmup items; each item timed once; Dream seed 0 only. On 100-item subsamples Q2.3 cannot decide (SDE 11-23%) | [proposed: spec-writer] | as stated | Q2.3; `spec.md` §9 |
| OD-28 | Bootstrap p-value definition; "No (effect below δ)" takes precedence when Yes and No both hold | [proposed: spec-writer] | as stated | `preregistration.md` §2.2 |
| OD-61 | Holm also applied to TOST (equivalence) p-values | [proposed: spec-writer] | as stated | `preregistration.md` §2.2 |
| OD-67 | Holm families per question (m values: Q2.1 6, Q2.2 2, Q2.3 6, Q2.8 2, Q3a.1/Q3a.2 5, Q3b.1 4, Q3b.2 8, Q3b.3 4; tier-2 models separate). `decisions/02` decides "Holm over model × benchmark"; the family boundaries are my reading | [proposed: spec-writer] | as stated | `preregistration.md` §3, §6 |
| OD-62 | Q2.9: one primary contrast without Holm; Dream items that overflow 2048 tokens excluded in both languages | [proposed: spec-writer] | as stated | Q2.9 |
| OD-24 | **Word definition**: `\p{L}+` runs; digits and punctuation are not words. Carried to point 2 in `decisions/01` §6 but not fixed in `decisions/02`. Also the E0 tokenization method (offsets; Dream via the Qwen2.5 fast tokenizer only if ids match) | [proposed: spec-writer] | as stated | `spec.md` §2.6, Q0.1 |
| OD-25 | Broken-word and grammar rates as pooled ratios (per-item mean as sensitivity); the human-labelled sheets split 50/50 into development (tune τ_Z) and test (gate) halves | [proposed: spec-writer] | as stated | `spec.md` §2.6, §11.3 |
| OD-54 | **Exclusion rules** beyond the decided EOS and newline cuts: truncated items kept; extraction failures scored 0; invalid and failed items excluded with counts; last word of truncated outputs and names/acronyms/digits excluded from broken-word counts; Dream context overflow excluded | [proposed: spec-writer] | as stated | `preregistration.md` §5 |
| OD-42 | Per-word matching check for Q3a.1: interpolate score vs words per forward per language; compare at English k = 4's words per forward | [proposed: spec-writer] | as stated | Q3a.1 |
| OD-41 | Q3a.1 secondary: DiD at k = 2, 8 and a slope on log₂ k (no decision value) | [proposed: spec-writer] | as stated | Q3a.1 |
| OD-43 | Exposure definition (≥ 2 pieces of a Spanish multi-token word committed in the same forward), pooled over the model's E3b guard benchmarks | [proposed: spec-writer] | as stated | Q3a.3 |
| OD-48 | Q3a.4 cost levels (Spanish forwards per word of top-k k = 2 and 4), interpolation in log scale, no extrapolation, and the "unique best / tied / inconclusive" rule | [proposed: spec-writer] | as stated | Q3a.4 |
| OD-49 | Q3a.5 regret rule ("carries over" if the 95th percentile of R < δ; "does not carry over" if the 5th percentile > 0 and R̂ ≥ δ) | [proposed: spec-writer] | as stated | Q3a.5 |
| OD-52 | Q3b.1 guard: one-sided 95% lower bound of the score difference > −δ on every guard benchmark | [proposed: spec-writer] | as stated | Q3b.1 |
| OD-53 | Q3b.2 outcome labels ("No (adjacency)", "No (any boundary-like constraint)") | [proposed: spec-writer] | as stated | Q3b.2 |
| OD-37 | Q2.4: words/s = tokens/s ÷ the model's tokens per word in that language; labels per batch size with a ±10% band; crossover band definition | [proposed: spec-writer] | as stated | Q2.4 |
| OD-32 | "Large fertility difference within a pair" (Q0.1 caveat): tokens per word differ by more than 10% in either language | [proposed: spec-writer] | as stated | Q0.1 |

### 3.2 Planner definitions and names (may need an ADR; only a human creates ADRs)

| ID | Item | Label | Default used |
|---|---|---|---|
| OD-30 | **Names and definitions of the two new grouping controls**, today called "no-adjacent-pair" and "shifted-boundary placebo". They are not ADR-0001 names; `decisions/01` §5 says they need names agreed with Ciro. Proposed definitions: no-adjacent-pair skips any candidate adjacent to a position already chosen in the step; the placebo applies `one-per-word` to word starts shifted one token right | [pending names] / [proposed definitions] | as in `spec.md` §6.0 |
| OD-31 | **`random-paced` at fixed k = 4**: paced on `one-per-word`'s per-step count, drawn from `co-reveal`'s 4 candidates. ADR-0001 (provisional) defines it by `word-serial`'s pace, and `vault/50-maps/open-questions.md` lists its definition under threshold as open | [proposed: spec-writer] | as in `spec.md` §6.0 |
| OD-51 | **Word membership of masked positions** for the word rules (which word a masked candidate belongs to: e.g. the start-of-word marker of its argmax token). Part of the planner-interface PR (WP-A); start-of-word markers for LLaDA and Nemotron are unverified | open (shared contract) | none; must be fixed before E3b |
| OD-45 | DUS applicability with Fast-dLLM v2's sub-block 8, and SetCommit on block models: "unknown" in the decided table | open check | DUS on Fast-dLLM v2 only if a CPU check shows it applies |
| OD-55 | Nemotron behaves like Fast-dLLM v2 as a block model for planner applicability | [agent's call] (`decisions/01` §5) | as decided-file text |

### 3.3 Models, decoding and protocol defaults

| ID | Item | Label | Default used |
|---|---|---|---|
| OD-14 | Dream sampler top-k 50: in the `decisions/03` §2 table (unlabelled → [proposed]); it is the harness default (`DREAM_TOP_K`, the official sampler's implicit default); `vault/50-maps/open-questions.md` asks whether the authors meant it | [proposed] | top-k 50 |
| OD-15 | Dream seed values {0, 1}; the item score is the mean over seeds; seeds not resampled; timing runs use seed 0 only | [proposed: spec-writer] (2 seeds decided) | as stated |
| OD-16 | AR quality outputs come from the trace-mode loop (HF `generate` saves no outputs at the frozen commit); HF `generate` is used for timing | [proposed: spec-writer] | as stated |
| OD-64 | Check on 10 pilot items per language that the 7B/8B AR loop and HF `generate` give the same greedy outputs | [proposed: spec-writer] | in the pilot |
| OD-17 | One `QW-ar` run serves both Qwen pairs only if the rendered prompt ids (Fast-dLLM v2 vs Dream chat templates) are identical for every item (CPU check); otherwise two runs | [proposed: spec-writer] | two runs budgeted as the upper bound |
| OD-18 | LLaDA EOS suppression on FLORES: decided that the pilot decides; rule: the setting with fewer outputs shorter than 3 words; tie → off. Also: report the share of very short MMLU-ProX outputs with suppression off (see §5, A3) | [proposed rule] | as stated |
| OD-21 | IFEval: chat template on; cap 1280 for block and AR models (lm-eval default; not in the list confirmed in `decisions/04` §8) | [proposed] | as stated |
| OD-20 | FLORES prompt wording under the chat template (for example lm-eval's "English sentence: {src}\nSpanish sentence:" inside a user turn, or an instruction to translate) | [proposed: spec-writer] | lm-eval wording inside a user turn |
| OD-19 | MGSM 8-shot rendering: one user turn with the 8 native CoT exemplars, then the question | [proposed: spec-writer] | as stated |
| OD-22 | Q2.9 100-item subsample: drawn with a fixed seed from non-pilot MGSM items, same ids in es and en | [proposed: spec-writer] | as stated |
| OD-23 | Q2.4: batch values 1, 2, 4, ... to OOM; MGSM-0 prompts; forced length 512; FLORES bucket at 128 only if budget allows; F2.3 forced lengths 128/256/512 | [proposed: spec-writer] | as stated |
| OD-36 | LLaDA as the full-canvas family of Q2.4 | [agent's call] (`decisions/01` Q2.4) | LLaDA |
| OD-27 | LLaDA optional block 32 + τ 0.9 point (E2 only, if budget allows) | [agent's call] (`decisions/03` §4) | not budgeted |
| OD-26 | TPF content = content tokens / forwards up to the forward that committed the last content token; NFE in Q2.2 = total forwards (prefill, decode, commit) | [proposed: spec-writer] | as stated |
| OD-38 | Q2.5 estimate: Monte Carlo over random batches of batch-1 traces (per-sub-block maxima for Fast-dLLM v2; longest output for AR) | [proposed: spec-writer] | as stated |
| OD-39 | Q2.6 profiling sample: MGSM-0, 20 items per language per path, plus one B > 1 point | [proposed: spec-writer] | as stated |
| OD-12 | Pilot scope: E2 primary points and ARs on all four benchmarks plus `LL-k4`, `DR-k4`, `V2-k1`, `V2-k4`, `LL-k1` (for E3a variances) | [proposed: spec-writer] | as stated |
| OD-13 | Pilot stop rule: if MGSM accuracy at 2 tokens per step is below the Q2.1 floor for LLaDA or Dream, stop and ask a human | [proposed: spec-writer] | as stated |
| OD-46 | E3a-2 budget points: 3 per planner; parameter values calibrated on pilot items (pooled es + en) to land near top-k k = 2, 4, 8 in forwards per word; Fast-dLLM v2 threshold extra points τ = 0.7, 0.8 | [proposed: spec-writer] (2-3 points decided) | as stated |
| OD-47 | E3a-2 benchmarks = the E3a set (MGSM, FLORES, + IFEval for block models) | [agent's call: spec-writer] | as stated (see cut X3) |
| OD-50 | E3b English arms run with tier 2 (Q3b.3); F3b.1's English panel waits | [proposed: spec-writer] | as stated |
| OD-56 | MMLU-ProX fixed 300-item subsample for full-canvas models | [proposed] (`decisions/04` §3 B) | not adopted (cut X7) |
| OD-57 | An 80 GB GPU for LLaDA's batch sweep beyond its L4 OOM batch | open (a larger GPU "can be requested") | not requested |
| OD-66 | Bootstrap seed 0; greedy cells record seed 0 | [proposed: spec-writer] | as stated |

### 3.4 Team-level and process items

| ID | Item | Label | Default |
|---|---|---|---|
| OD-7 | **H-001:** whether its main contrast moves to Q3a.2 and Q3b.1 on standard benchmarks with an English control, and whether `datasets/es-handwritten-v1.jsonl` becomes exploratory | [pending] | not moved; `spec.md` §14 describes both |
| OD-5 | Priority order and "results that make later runs unnecessary" | [agent's call] (`decisions/01` §6) | as in `spec.md` §12 |
| OD-6 | If Q3a.1 and Q3a.2 are both "No": run E3b as a generic anti-adjacency study, or drop it | [agent's call] says only that E3b loses its Spanish motivation | human decides then |
| OD-9 | Run quality-only grids on a faster GPU | [decided: open until pilot timings exist] | not used (cut X1) |
| OD-8 | Issue #13 dataset survey (literature comparability) | open team dependency | `spec.md` §15 states "no paper does X" claims as hypotheses |
| OD-58 | Path `results/<exp>/results.csv`; whether item-level rows are committed or kept under `runs/` (AGENTS.md forbids committing large data) | [proposed: spec-writer] | path as stated; commit policy open |
| OD-59 | Shell conventions (colors, footers) and the decision-label columns I added to T2.1 and T2.2 | [proposed: spec-writer] | as in `shells.md` |
| OD-60 | The Haiku translation ablation of issue #14 (translate the 250 English MGSM items with Haiku, compare with the human Spanish) is not in the decided design | open | not included; "saved Haiku translations" is therefore not applicable |
| — | Issue #12's batching hypothesis for `threshold` (stragglers) must be added to `vault/50-maps/open-questions.md` or dropped with a reason | human step H11 | not done (outside this run's write scope) |

## 4. Budget cut options

Every hour figure is a hypothesis from the cost model in `spec.md` §12 (one unlinked 37 s base figure; trace-mode constants). The pilot remeasures; `bench.py plan` recomputes. "Changes a decided item" means the cut needs Ciro's explicit decision.

| ID | Cut | L4-hours saved [hypothesis] | Changes a decided item? | Consequence per question |
|---|---|---|---|---|
| X1 | Run quality-only grids (E2 quality, E3a, E3b) on a faster GPU | moves up to ≈ 550 of the ≈ 710-760 off the L4 budget; their cost on the other GPU, in credits, is unknown | no (decided: open until pilot timings exist) | Design unchanged. All cells of one contrast must run on the same GPU type; timing stays on one L4; bf16 numerics may change greedy outputs vs the L4 [hypothesis]; `gpu_name` recorded per row. Q2.2 forward counts do not depend on GPU speed [hypothesis]. |
| X2 | No E3a-2 on LLaDA ("if budget allows" in `decisions/03` §1) | 53 | no | Q3a.4, Q3a.5 answered for the block family only. |
| X3 | E3a-2 on Fast-dLLM v2 without IFEval | 103 | no (benchmark set is my agent's call, OD-47) | Q3a.4, Q3a.5 decided on FLORES (MGSM cannot decide anyway); no IFEval frontier. |
| X4 | E3a-2 at 2 budget points instead of 3 | 44 on Fast-dLLM v2 (15 without IFEval), 18 on LLaDA | no (2-3 decided) | Coarser curves; more planners "not reached" at a cost level in Q3a.4/Q3a.5. |
| X5 | k = 1 only on a fixed 100-item subsample per language (`decisions/01` cut option, not decided) | 26 (Fast-dLLM v2) + 12 (LLaDA); ≈ 25 more for Dream in tier 2 | keeps k = 1 (decided) but on fewer items | Q3a.1 **cannot decide** at n = 100 on any benchmark (MGSM 13-22 pp, FLORES 2.7-5.1 chrF++, IFEval 13-22 pp with Holm); Q3a.2 cannot decide (1.0-3.4 per 100 words); T3a.3 "fraction of k = 1" columns rest on 100 items. |
| X6 | Dream with one seed instead of two | 65 in E2 (45 of it MMLU-ProX); 30 in E3a tier 2 | **yes** (2 seeds decided) | Q2.1/Q2.3 for the Dream pair lose the seed average; sampling noise enters each item score once. |
| X7 | MMLU-ProX on a fixed 300-item subsample per language for LLaDA and Dream (`decisions/04` §3 B, proposed) | 16 (LLaDA) + 44 (Dream, 2 seeds) | no | Q2.1 MMLU-ProX for those pairs: SDE 7.8-13.0 pp (cannot decide; it already cannot at 588 with Holm). Changes the Q2.1 pairing set per pair. |
| X8 | Dream in E2 at its primary point only (drop k = 4) | 43 | **yes** (two points decided) | F2.1's Dream line becomes a point; Q2.3 for Dream at one point; Dream's E3a (tier 2) would need k = 4 later. |
| X9 | Q2.4 forced length 256 instead of 512 | ≈ 11 | no (proposed) | Forced length below the 320 tokens that the serving paper associates with understated variance; F2.2 at a shorter output. |
| X10 | Q2.3 timing on 100-item subsamples instead of all MGSM and FLORES items | ≈ 50 | no (proposed) | Q2.3 **cannot decide** (SDE 11-23% > 10%); F2.1 and T2.2 still drawn. |
| X11 | Single pass for quality and timing: run E2 cells that need no per-step trace (`LL-k2`, `DR-k2`, `DR-k4`, AR cells) once, in timing mode with outputs saved, after timing mode passes its invariance test | ≈ 40-60 (Q2.3 batch-1 runs reuse the quality runs) | no | E2 quality waits for timing mode (WP-F); all those runs need an exclusive L4; per-step traces (and exposure) are missing for those cells, which no question needs (exposure uses k = 4 and τ = 0.9 cells; `LL-k4` keeps its trace). |
| X12 | Drop Llama-3-8B IFEval | 8 | **yes** (`decisions/04` A(c): AR models run IFEval) | No decision affected (LLaDA has no IFEval); a descriptive AR number is lost. |
| X13 | One Qwen2.5-7B AR run for both pairs (if the CPU id check passes, OD-17) | 18 | no | None. |
| X14 | Do not hold out the pilot (its outputs become part of the main grid) | ≈ 25 (pilot cells reused) | no (proposed) | n stays full (better SDEs); the pilot variance estimate is then computed on items that are also analyzed, which is acceptable because δ is fixed and the pilot sets no threshold [hypothesis]. |
| X15 | Defer E3b English arms (tier 2) | 29 | no | Q3b.3 and F3b.1's English panel wait (already the default). |
| X16 | Skip the Nemotron gate | ≈ 105 | no (gated) | Q2.8 dropped; no same-weights paradigm contrast. |
| X17 | Do not run the optional `LL-b32-t0.9` point | 24 | no | No literature-comparable fast LLaDA point (already the default). |
| X18 | No MMLU-ProX for full-canvas models at all | 32 (LLaDA) + 89 (Dream) | **yes** (decided benchmark) | Q2.1 for the LLaDA and Dream pairs on FLORES only; the Holm family shrinks, which helps FLORES. |
| X19 | E2 timing on a reduced set of models (for example Fast-dLLM v2 and LLaDA pairs only for Q2.3) | ≈ 30 | **yes** (Q2.3 pairs decided) | Dream (and Nemotron) Q2.3 rows not run. |

**Scale of the cut needed (illustration, not a recommendation).** Without X1, reaching about 270 hours from about 720 needs roughly X2 + X3 + X5 + X7 + X10 + X13 + X14 (≈ 350 hours, none changing a decided item) plus about 100 hours more, which requires cuts that change decided items (for example X6, X12, X18). With those cuts, Q2.3, Q3a.1 and Q3a.2 lose their ability to decide (X5, X10). X1 alone may make the decided design fit if the faster GPU's credit cost allows; that is unknown.

## 5. Arguments about decided items (kept unchanged in the spec)

| # | Decided item | Argument | What a human could consider |
|---|---|---|---|
| A1 | Q2.1 primary outcomes MMLU-ProX and FLORES, Holm over pair × benchmark (m = 6) | Under the assumed variance, MMLU-ProX at n = 588 cannot decide (SDE 5.6-9.3 pp with Holm > δ = 5 pp); only FLORES can | Accept "cannot decide" for MMLU-ProX; or decide whether the Holm family is per benchmark; the pilot may change the verdict |
| A2 | MGSM as an E3a benchmark | MGSM cannot decide any accuracy contrast at n = 250 (Q3a.1 8.4-14.0 pp, Q3a.4 6.8-10.8 pp, Q3a.5 5.6-8.9 pp); E3a's accuracy decisions rest on FLORES | Keep MGSM for broken words and for comparability with GSM8K papers; read its accuracy rows as descriptive |
| A3 | LLaDA EOS suppression off for MMLU-ProX | MMLU-ProX here is 0-shot CoT with a 512-token canvas, not plain multiple choice; the LLaDA paper says pure diffusion without suppression gives "extremely short generations" (App. B.4) | Check the share of very short outputs in the pilot before the main run |
| A4 | Llama-3-8B-Instruct (not 3.1) as LLaDA's partner | Its card states English as the intended use; a Spanish-weak AR could make LLaDA's es-en gap look smaller and confound Q2.1 and Q2.3 for that pair [hypothesis] | Keep, with the caveat; or add Llama-3.1 later as a sensitivity row (16 GB download, gated) |
| A5 | IFEval on AR models, including Llama-3 | Llama-3's IFEval has no paired dLLM (LLaDA does not run IFEval); it costs about 8 L4-hours for a descriptive number | Cut X12 |
| A6 | Dream with 2 seeds at 2 and 4 tokens per step on MMLU-ProX | Dream is the most expensive model (≈ 129 h of E2 quality, 89 h of it MMLU-ProX) | Cuts X6, X7, X8 |
| A7 | k = 1 in the E3a sweep on all items | It is about 53% of a full-canvas sweep's forwards, but Q3a.1 and Q3a.2 cannot decide if it is subsampled to 100 items | Keep as decided, cut elsewhere |
| A8 | Q2.3 on every speed point of every pair | Deciding Q2.3 needs full-n timing (FLORES all sentences); that is ≈ 75 hours | Cut X10 or X11 |
| A9 | One primary outcome per question | Q2.3 asks two things (speedup, and its language interaction) | OD-35 picks the interaction as primary |

## 6. What I could not complete, and limits of this run

- **No timing exists.** Every hour figure rests on one unlinked 37 s figure and extrapolations (`bench/plan.py`); the AR constants are mine.
- **Variance is assumed.** Every provisional SDE uses assumed SDs; none is measured.
- **Second-hand facts not verified:** everything from papers not in the folder (CaRE 2607.24763, LCB 2406.20052, GSM1k 2405.00332, MGSM 2210.03057, MMLU-ProX 2503.10497, McHugh 2012), from model cards, from `EVAL.md` / `eval.sh` / issue #56, and from the HF API (dataset revisions). They are rows marked "no" in `paper-numbers-check.md`.
- **Nemotron Table 5:** the column attribution of the AR vs diffusion averages is unclear from the PDF text (`paper-numbers-check.md` C1).
- **LLaDA Table 8:** values present, layout garbled; not verified (C2).
- **Harness facts:** I re-read only the lines listed in `paper-numbers-check.md` row 58; the rest of `spec.md` §10 is the readiness audit's (agent, line numbers approximate).
- **"No paper does X" statements** rest on keyword searches (mine: "spanish" over 84 PDFs) and on agents' non-systematic searches.
- **Exact versions** of numpy, wordfreq and the approved new dependencies are "to pin"; I did not read `uv.lock`.
- **FLORES+ splits and sizes** are unknown until access is granted; the 1012 devtest size is from the agent note and the benchmarks note.
- **I did not run** any project script, test, model or GPU job, and wrote nothing outside `specs/comparison_experiment/spec-claude/`; the human steps that edit the vault (H11, H14) are not done.
