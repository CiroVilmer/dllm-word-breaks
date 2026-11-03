# Review of `spec-claude/` (2026-11-02)

Three independent, read-only reviewer subagents (general-purpose) read the one-shot spec at commit `b47d1dd`. Their scopes:
- **R1, coverage:** `prompt.md` §3 and §5, issues #12–14, and fidelity to `decisions/`.
- **R2, statistics:** smallest detectable effect (SDE), decision rules, results schema and cost arithmetic.
- **R3, evidence:** 28 paper numbers checked in the PDFs, labels, 28 repo facts and planner naming.

This file consolidates their findings, grouped by how each must be handled. **Not reviewed by a human.** The verdicts below are the reviewers'. Ciro decides every item in §1, and nothing here changes `spec-claude/`, which stays as the run left it.

## What held up

- **Coverage:**
  - All seven files exist.
  - Every question (Q0.1–Q3b.4) is in `spec.md`.
  - Every question with a decision rule is in `preregistration.md`.
  - Every item of `decisions/05` has a shell (19/19).
  - Every `OD-n` reference resolves (R1).
- **Decided items checked and kept:**
  - the model pairs;
  - τ = 0.9 only for Fast-dLLM v2 and Nemotron;
  - LLaDA and Dream at 2 and 4 tokens per step, with no k = 1 point in E2;
  - no IFEval on LLaDA or Dream;
  - Dream sampled;
  - the caps and shots;
  - FLORES with all 1012 sentences at cap 128;
  - the margins δ;
  - Q2.2's rule scoped to the threshold models;
  - the shortfall rule (option A);
  - the small models excluded (R1).
- **Arithmetic:**
  - Every SDE value reproduces to ±0.1 from the stated assumptions, with the exceptions in §3.4 (R1, R2).
  - The cost subtotals reproduce (R2).
- **Paper numbers:** most of the 28 checked are confirmed, including the 24.4 % GPU-kernel share, Peng's forced length, Fast-dLLM v2 at threshold 1 and its 1.5× at batch 64, and Jazbec's Table 4 (R3).
- **Repo facts:** all 84 arXiv version stamps match. 28 repo facts match the code, with three line numbers off by a few lines (R3).

## 1. Needs a human decision

| ID | Finding | Source | Options |
|---|---|---|---|
| D1 | **Dream batch sweep: the decision files contradict each other.** `decisions/04` §7 and §8 record Ciro keeping the LLaDA and Dream batch sweeps. In the spec session, `01` (Q2.3) and `03` §1 instead wrote "Dream at batch 1 only, no batch sweep", on the orchestrator's recommendation. The spec followed `01`/`03` and raised no `CONFLICT-n`. | R1 B1 | (a) keep the Dream sweep, as in `04` §7; (b) batch 1 only |
| D2 | **"No" has two definitions.** The decided rule is "the 90 % CI lies inside ±δ" (`02` §3). The spec adds two proposed changes. OD-61 Holm-adjusts the equivalence test, which at m = 6 is like a 98.3 % CI. OD-29 forbids "No" whenever the pre-run SDE exceeds δ, even if the observed CI is inside ±δ. Shells and preregistration use different versions. | R1 M6; R2 B1, M4 | keep the decided rule as primary, with Holm-adjusted equivalence as sensitivity and "cannot decide at this n" as a planning label only; or adopt OD-61 and OD-29 |
| D3 | **Q3b.1: a weak guard is read as harm.** "Guard failed" (lower bound below −δ) is read as "at a quality cost; not adopted". With no true quality effect, about 40 % of cases fail the guard at the high SD. | R2 B2 | split it into "harm shown" (upper bound below −δ, blocks adoption) and "guard not shown" (inconclusive) |
| D4 | **Q3a.4: the "best planner" test is biased.** Re-selecting the top planner in every resample makes each difference ≥ 0. | R2 M5 | fix the top planner from the full sample, then an intersection-union test or Hsu's comparisons with the best |
| D5 | **Gates can be set after the pilot.** The preregistration freezes only before the main runs, but the pilot already yields the inputs of the E3 floor gate and the exposure gate. The exposure gate's human zone has no default. | R2 M2 | freeze and record the SHA of the preregistration, with the gate thresholds (OD-10/33/40/44), **before the pilot**; give the human zone a default |
| D6 | **Q2.7: one of the reasons for the scope is false.** "dInfer reports 10× from systems work alone" is wrong. dInfer combines algorithmic and system changes, measured on LLaDA-MoE on 8×H800 (2510.08666, abstract, §4.2). The claim came from `decisions/01`. Uno also does not say that a dLLM "must beat" a speculative AR; it says to evaluate "at realistic batch sizes". | R3 | keep "optimized engines out of scope" with the reason restated, or reopen it |

### Ciro's decisions on §1 (2026-11-02)

- **D1:** keep the Dream batch sweep. `decisions/01` (Q2.3, Q2.4) and `03` §1 are corrected to match `04` §7. [decided: Ciro]
- **D2:** keep the decided rule: "No" means the 90 % CI lies inside ±δ.
  - The Holm-adjusted equivalence test (OD-61) is reported as a sensitivity analysis only.
  - "Cannot decide at this n" is a planning label and never overrides an observed result (OD-29).

  [decided: Ciro]
- **D3:** split the Q3b.1 guard into three outcomes, judged against −δ:
  - **guard passed:** the lower bound lies above −δ;
  - **harm shown:** the upper bound lies below −δ, which blocks adoption;
  - **not shown:** the CI straddles −δ, reported as inconclusive on quality, with no cost claimed.

  [decided: Ciro, on the agent's recommendation]
- **D4:** Q3a.4 fixes the top planner once, from the full sample. It then tests each other planner against it, one-sided, as an intersection-union test. This is an analysis change only, with no new runs. [decided: Ciro, on the agent's recommendation]
- **D5:**
  - The preregistration, with every gate threshold (OD-10/33/40/44), is approved and frozen by commit SHA **before the pilot**.
  - The exposure gate's human zone gets a default.

  [decided: Ciro, on the agent's recommendation]
- **D6:** optimized engines stay out of scope (Q2.7). The dInfer and Uno reasons are restated as in §2. [decided: Ciro]
- **Context for the cut discussion:** Ciro wants no new runs added while finishing the spec. Budget cuts are discussed after the spec is final and Juan has been tagged.

## 2. Errata in our input files (`decisions/`)

Applied to `decisions/01` on 2026-11-02, each marked "Erratum 2026-11-02".

These are corrections of fact, not decision changes. Each goes in with a date.

| Claim in `decisions/` | Correct statement | Source |
|---|---|---|
| `01` Q2.4: "64 of 84 PDFs mention LLaDA" | 73 case-insensitive, 69 exact case. LLaDA is still the most cited. | R3 row 41 |
| `01` Q2.7: dInfer "systems work alone" | algorithmic and system changes together, on LLaDA-MoE | R3 row 38 |
| `01` Q2.7: Uno "a practical dLLM has to beat a speculative AR" | Uno: "practical acceleration should be evaluated at realistic batch sizes", with EAGLE-3 and DFlash as baselines | R3 row 39 |
| `01` §5: "PARD (static leftmost-k)" | 2607.24306 §3: the leftmost accepted prefix under a confidence, margin or entropy threshold | R3 item 3.4 |
| `01` Q2.2: Fayyaz "had no English output" | English is only the source in their 25-language run (Fig. D.1). They do generate English elsewhere (WMT23 de→en, §2). | R3 row 13 |

## 3. Fixes for `spec-final/` (no decision needed; each one logged)

### 3.1 Coverage and fidelity (R1)

- **Missing secondary metric:** ParallelBench's binary grammar score is a decided secondary metric (`02` §1.2), but it is missing from the spec and the schema.
- **Risks missing from §17:** the faster-GPU numerics risk (`spec.md:540` cites §17, but §17 has no such row), the chat-template mismatch (including Qwen's default system prompt), and the dLLM vs AR step-budget difference.
- **Items in `decisions/03` that are unlabelled, and so [proposed], but are missing from `open-decisions.md`:**
  - the excluded-model list;
  - the E3 tiers for Dream and Nemotron;
  - "LLaDA E3a-2 if budget allows" and "v1 cache port out of scope", which the spec labels as decided;
  - the optional continuous-batching AR curve.
- **Q2.4's tokens per word for dLLM outputs has no defined source.** Q0.1 covers only FLORES references and AR outputs.
- **Minor:**
  - Q3a.5 has no SDE row for IFEval; Q3b.2–3 have no n − 50 values; Q2.9's Dream secondary has none.
  - `≤` vs `<` for the log 1.10 ratio margin.
  - Dream is timed with seed 0 only, which narrows "2 seeds"; it needs an argument.
  - "Sub-block cache off" as V2's primary timing point is unlabelled.
  - LLaDA cell naming is inconsistent.
  - F2.3's forced lengths are not in the cost table.
  - The MMLU-ProX clause of the floor gate does nothing.
  - Seven plot shells have no legend line.
  - The "A1…" labels are used twice.
  - The deviation-log row says "project settings only" without saying that the global CLAUDE.md, the memory and the email still loaded.

### 3.2 Decision rules and statistics (R2)

- **Precedence:** a full precedence table per question. Reverse + No can co-occur, and in Q3b.2 so can Yes, both "No" branches and Reverse.
- **CI labels:** decide on Holm-adjusted p-values. Label displayed CIs as unadjusted, and optionally show Bonferroni CIs. "95 % CI (Holm)" is undefined.
- **Variance source for the SDE recomputation:** name one per question. The pilot has no timing, E3a-2 or E3b cells. Use the bootstrap SE for every pooled ratio.
- **Q3a.5:** define the English cost level, and size the rule by simulation.
- **Dream's two seeds in corpus metrics:** sum the per-item sufficient statistics over both seeds; do not average scores.
- **Q2.3's "secondary decision, own family":** it has no m, and it contradicts "secondary outcomes carry no decision value".

### 3.3 Results schema (R1, R2)

- **`row_id`:** hash every grain key (seed, run mode, batch fields, repeat index, warmup flag, forced length), plus a `scoring_variant` key. Today timing repeats and re-scored rows collide.
- **`engine` column:** add one (HF `generate` vs our loop). `speed_ar` must save output ids, or seconds per word for the primary AR path has no data.
- **Tokens per word:** one definition (letter words, consistent with E0), one source per model × language, and its uncertainty carried into Q2.4.
- **Cell-level forwards per word:** Σ NFE / Σ words.
- **Columns for four shells that today depend on traces:**
  - F2.6 per-phase values;
  - Q2.5 per-sub-block forwards;
  - T0.1's text source;
  - T3b.2's pieces and commit steps.

  The alternative is to state that T3b.2, which is illustration only, may read traces.
- **Smaller gaps:**
  - the numerator of broken words among multi-token words;
  - the grammar denominator;
  - the GPU-share denominator at batch > 1;
  - two `pair_id`s for the shared Qwen AR;
  - the pilot as one seeded set of `parallel_id`s.

### 3.4 Numbers, cost and design threats (R2)

- **SDE corrections:**
  - Q3b.1's guard reach should be unadjusted. With that, IFEval becomes "can decide".
  - Small differences: Q2.3 FLORES n − 50; Q2.9 equivalence reach; Q2.4 with t(18).
  - The ρ assumption is inconsistent: 0.3–0.5 vs 0 in Q3b.3. With ρ = 0, Q2.8 MMLU-ProX cannot decide.
- **Cost:**
  - The tier-1 total is 719–759, not 710–760.
  - Add a sensitivity range over the per-cell constants. The Fast-dLLM v2 constant drives about 40 % of tier 1 and looks implausible against LLaDA's [hypothesis].
- **Design threats to state in the preregistration:**
  - **T1:** in the full-canvas pairs, Q2.3 is set by the cap. The es−en contrast mostly tracks the AR's Spanish output length.
  - **T2:** Q2.2's "Yes" mixes three factors. Make the es−en contrast of log(1 / content TPF) co-primary.
  - **T3:** the forced length past EOS. Report the share of tokens past EOS.
  - **T4:** randomize or interleave the timing order, and record clocks and temperature.
  - **T5:** a truncation-imbalance flag.
  - **T6:** an MMLU-ProX extraction-asymmetry flag.
  - **T7:** strip leading whitespace before the FLORES newline cut.

### 3.5 Evidence (R3)

- **Labels to fix:**
  - Peng does not test the same pair as Fast-dLLM v2. Peng uses Llama-3.1-8B on an A800 in FP16.
  - "the known adjacency effect (DUS Table 11; SetCommit Fig. 3)": neither source measures broken words. DUS Table 11 is LLaDA-Base and measures spacing only.
  - "threshold collapses" should read "peaks at 38.7 %".
  - Kim and Uno are in the folder and should be read, not marked as unverified. Kim covers block-wise LLaDA with dual cache, not our setting.
  - "Nemotron's Spanish ability is unreported" has no search behind it.
  - Vault-note content is labelled [sourced]. The mask-reveal error can be sourced to `decoding/types.py:108-113`.
- **Missing from `paper-numbers-check.md`:**
  - "49.1 % vs 5.4 %" (LLaDA tokenizer);
  - FLORES 1012 / 997, which also contradicts "splits unknown";
  - the planner-applicability and exclusion reasons;
  - the variance ranges from `drafts/review-e0-e2-v1.md`;
  - lm-eval task names and the FLORES prompt;
  - "~200 prompts";
  - "50 prompts written by Claude Code";
  - the weight sizes;
  - Dream raising an error on `<|mask|>`.
- **Line numbers off by a few:** `manifest.py:87`; the quote at `plan.py:13`; `run_ladder` at `speed/ar.py:351`.
- **Planner naming:**
  - `top-k-schedule` and `top-k-schedule-dream` are harness names. ADR-0001 defines `top-k` as the scheduled version, while the code's `TopK` uses a fixed k. Put this clash in `open-decisions.md`.
  - The ordering score (random vs confidence) is a third axis outside count rule × grouping rule.
  - The mapping of DUS, SetCommit and PARD to grouping families is unverified per AGENTS.md. DUS holds; PARD does not.

## 4. Not checked by any reviewer

- Rows 16–37 and 42–61 of `paper-numbers-check.md` against non-PDF sources (model cards, the HF API, lm-eval YAMLs), and C2 (LLaDA Table 8).
- Dataset SHAs against Hugging Face.
- Whether the IFEval_es keys match IFEval, and whether the MGSM es/en rows align by index.
- `shells.md` in full against `results-schema.md`, beyond the gaps above.
