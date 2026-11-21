# Checkpoint 4 mechanism analysis (L2R vs PARD, first divergence)

Exploratory (preregistration §8). Not reviewed by a human. Every table here is descriptive: no
label, no test, and no claim that links L2R vs PARD differences to tokens per word.

- Code: `src/dllm_planners/analysis/divergence.py` (definitions, tests in
  `tests/unit/test_divergence.py`) and the driver `../mechanism.py`.
- Research note: `vault/10-research/investigations/2026-11-21-checkpoint4-analysis.md`.
- Run (repo root, no GPU, no model; about 15 s on Ciro's laptop on 2026-11-21):
  `uv run python results/comparison-final/checkpoint-4/analysis/mechanism.py`

## Pairing

Items are paired by sample id (`mgsm-es-0000`, ...) between one L2R and one PARD run directory;
scores come from the `items.csv` rows of the same run ids.

| Benchmark | L2R (threshold-prefix tau 1.0) | PARD (threshold-prefix tau 0.9) | Score |
|---|---|---|---|
| MGSM | `cp4-dllm-mgsm-…-ptau1.0-b16-s0` | `cp4-dllm-mgsm-…-ptau0.9-b16-s0` (checkpoint 4 replicate) | `quality_primary` (exact match) |
| FLORES+ | `cp4-dllm-flores-…-ptau1.0-b16-s0` | `cp4-dllm-flores-…-ptau0.9-b16-s0` | `chrf_sentence` (sentence chrF++) |
| IFEval | `cp4-dllm-ifeval-…-ptau1.0-b16-s0` | `cp3-dllm-ifeval-…-ptau0.9-b16-s0` (checkpoint 3, §7 rule) | `quality_primary` (prompt-level strict) |

Checks written by the run (`checks.txt`): all 400 / 1924 / 982 samples paired, every sample has a
scored row in both cells, the stop ids are the same in both manifests, and the L2R outputs have 0
co-revealed tokens before the stop token [measured].

## Definitions

- Outputs are compared on the tokens before the first stop token (`metrics/words.cut_at_stop`,
  stop ids from `manifest.model.stop_ids`, as `broken_words@2` does).
- identical: same id sequence. Otherwise `d = ar_gate.first_divergence(l2r_ids, pard_ids)`.
- `length`: d equals the length of one of the outputs (one is a prefix of the other).
- co-revealed: d > 0 and PARD's token at d has the same `reveal_fwd` as its left neighbour. With
  threshold-prefix the chosen set of a step is a prefix of the masked positions, so this is "not
  the leftmost of its step". Not co-revealed gives `not_co_revealed`.
- Token type (from `output_text[char_span]` and `sample_words` pieces), first match wins: empty
  text (a byte fragment of a multi-byte character) -> `other`; a digit and no letter -> `digit`;
  a letter and a non-first piece of its word -> `word_internal`; a letter and the first piece of
  its word -> `word_start`; a letter and no word piece -> `other`; no letter and no digit ->
  `punct_space`. Categories: `length`, `not_co_revealed`, `co_word_internal`, `co_digit`,
  `co_word_start`, `co_punct_space`, `co_other`.
- FLORES+ `in_scored_text`: d is a token kept by the FLORES newline cut
  (`cut_result(..., newline=True)`) of at least one of the two outputs. When it is false, both
  scored texts lie in the shared prefix and chrF++ cannot differ (`n_diverge_after_cut`).
- Baseline: the type distribution of all co-revealed PARD tokens and of all PARD tokens (before
  the stop token).
- Over-representation: share of a type among co-revealed first divergences / its share among all
  co-revealed PARD tokens, per benchmark x language; 95% percentile bootstrap over items (2000
  resamples, seed 0).
- Confidence bins of PARD's `conf`: [0, 0.5), [0.5, 0.8), [0.8, 0.95), [0.95, 1]. Every
  co-revealed PARD token has conf >= 0.9 (minimum 0.9023 at a first divergence) [measured], so
  the two lower bins are empty and the third holds [0.9, 0.95) only.
- Regression, per benchmark x language: OLS with an intercept of delta = score(L2R) -
  score(PARD) on (n_sameword, n_tokens) and on (n_coreveal, n_tokens); n_coreveal = co-revealed
  PARD tokens, n_sameword = consecutive pieces of one word with the same `reveal_fwd`, n_tokens =
  PARD length, all before the stop token (for FLORES+ too, not only the scored text). 95%
  percentile bootstrap over items (2000 resamples, seed 0, numpy lstsq). All items enter,
  identical ones included.

## Files

`items.csv` (one row per item), `identity.csv`, `first_divergence_types.csv` (schema
`benchmark, lang, category, n, share`, read by figure 5), `coreveal_baseline.csv`,
`overrep.csv`, `conf_bins.csv`, `regression.csv`, one `.md` per table, `checks.txt`.

## What this does not show

- No noise floor for the first divergence (§11): there is no run of the same planner with a
  different batch composition, so how many items would diverge between two L2R runs is unknown.
- PARD on IFEval comes from checkpoint 3 (same VM, a week earlier, another commit).
- One seed, greedy decoding; CIs cover item sampling only.
- The token types and the word segmentation are provisional (`metrics/words.py`), not validated
  against human annotation.
- The regression has known confounders (longer outputs have more co-reveals and more chances to
  diverge); slopes are associations, not effects.
- Exploratory and not reviewed by a human; nothing here is a tested claim of checkpoint 4.
