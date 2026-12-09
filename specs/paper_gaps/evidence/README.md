# Evidence behind the paper-gap design choices (exploratory, not reviewed by a human)

Two subagent analyses of 2026-12-09, kept so that the numbers cited in `../preregistration.md` and in
`vault/30-experiments/2026-12-09-paper-gap-runs-plan.md` can be traced and rerun. They are prototypes:
CPU only, no model weights, written outside the package and not covered by tests. They read run
directories that exist on Ciro's laptop (`runs/`, and the sibling checkout `../dllm-planners-analysis/runs/`
for checkpoint 1). The large per-word row files they produced (8-10 MB each) are not kept.

## `h3_tau/`: which PARD thresholds to add for M0 (ft-es checkpoint 3)

- `cf_tau.py`: one-step counterfactual of the threshold-prefix rule. At every recorded decode state of a
  trace, how many tokens the rule would commit at another τ (bf16-rounded like the decoder), and from that
  an estimated tokens per forward per model. Writes `cf_*.csv` and `summary.csv` here.
- `calib.py`: checks against actual decodes (τ 0.9 traces reproduce `items.csv` exactly; M1's conf_scale
  1.15 / 1.3 runs fall inside the estimated range; Nemotron's L2R trace predicts its PARD τ 0.9 run).
- `summary.csv`: estimated tokens per forward by τ for M0, M1, M2. Columns `*_stale` / `*_opt` are the low
  and high ends of the estimate from the τ 0.9 trace; `M0_L2R_exact_state` uses M0's L2R trace.
- Limits: output text and length are held at the recorded ones; below τ 0.7 it is an extrapolation.

## `h4_word_mix/`: what Fast-dLLM v2 would add to H4

- `mgsm_fertility.py` / `mgsm_fertility.txt`: tokens per word and % multi-token words on the 200 MGSM questions per
  language (es, en, de, fr, ru), Qwen2.5 and Nemotron tokenizers.
- `mgsm_pieces.py`, `bucket_rates.py`: word breaks per 100 words by tokens per word (1, 2, 3, 4+).
- `decompose.py`: word-mix decomposition of the es−en gap at k = 4 and of the k = 1 → k = 4 rise, with a
  paired item bootstrap (2,000 resamples, seed 0); usage `decompose.py <k1 rows> <k4 rows> <name>`, where the
  rows are per-word `broken_words@2` rows (`kind == "word"`, `n_tokens`, `broken`, `subtype`, `skip`).
