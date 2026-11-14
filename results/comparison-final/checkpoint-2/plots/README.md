# Checkpoint 2 plots 32 and 34 and tables 38 and 41 (rendered after the run)

The checkpoint 2 worker did not render the arm contrasts (`prompt-final.md`, Checkpoint 2: "no script for the arm contrasts (tier B); the humans render them after the checkpoint"). They were rendered afterwards on a laptop, CPU only, from the worker's per-item and per-word rows. The worker's `RESULT.md` is unchanged. **No human has reviewed any of this.** The word-break metric is **unvalidated** (no human labels, table 36 absent). Research note: `vault/10-research/investigations/2026-11-14-checkpoint2-arm-plots.md`.

Setup common to all files [measured]: NVIDIA L4, bf16. Fast-dLLM v2 7B at global batch 16 (finished rows `keep`), greedy, top-k k = 2 x grouping arm (`one-per-word`, `random-paced`, `no-adjacent-pair`, `shifted-boundary` placebo; ADR-0014). Main items: MGSM 200 and IFEval 491 pairs, Spanish and English. The arms ran on Franco's VM at commit bebc986. The `co-reveal` k = 2 reference was **not rerun**: it is checkpoint 1's `k2-b16` cell of `cp1-main-{mgsm,ifeval}`, run on Ciro's VM at b5d9364. **Token identity between the two VMs was not measured** (same driver, torch, CUDA and transformers; Python 3.11.17 vs 3.11.18), so part of each arm − `co-reveal` difference could come from the machine [hypothesis]. Word breaks = (non_word + splice) per 100 words, detector det2, Zipf τ 1.5 (τ 2.0 as a sensitivity), with the IFEval response-language exclusion (28 pairs) unless stated. Everything is descriptive: no label, no Holm.

## How to regenerate

```
uv run --with matplotlib python results/comparison-final/checkpoint-2/plots/make_plots.py results [--analysis-root <root>]
```

Without `--analysis-root` the script redraws the PNGs from `plots/data/`. With it, it first rebuilds `plots/data/*`, `tables/table38.*` and `tables/table41.*` from these files under `<root>` (none in git):
- `results/cp2-arms-{mgsm,ifeval}/items.csv` and `metrics/broken_words@2/*.jsonl` (from `cp2-results.tgz`, sha256 `7e9c82c0…`, copied from the VM);
- `results/cp1-main-{mgsm,ifeval}/items.csv` and `metrics/broken_words@2/*k2-b16*.jsonl` (from Ciro's `cp1-k2-reference-rows.tgz`, sha256 `58b55cf7…`).

The rendering on 2026-11-14 used the repo root as `<root>`. Bootstraps use numpy with seed 0. The script reuses `src/dllm_planners/analysis` (`items`, `table37`, `contrasts`).

## Checks against the committed numbers

`data/checks.md` (written by the script) [measured]: every check matched, 0 differences:
- the same item ids in `co-reveal` and the four arms (MGSM 200, IFEval 491 per language);
- 40 word-break / word counts without the exclusion vs the worker's hand arithmetic in `RESULT.md` (5 settings x 2 benchmarks x 2 languages x τ 1.5 and 2.0);
- 32 arm cells vs `results/cp2-arms-*/summary_broken_words_v2.csv`;
- `co-reveal` k = 2 with the exclusion vs `checkpoint-1/tables/ksweep-k2/table37_descriptive.csv` (4 cells; IFEval es 9.57 per 100 words);
- 20 task scores and their CI95 vs `tables/scores.csv` (arms) and `checkpoint-1/tables/main/scores.csv` (`co-reveal`);
- 8 tokens-per-forward values vs `results/cp2-arms-*/summary.csv`;
- word breaks summed from the per-word rows vs `items.csv` (20 cells).

## Files

| File | What it shows | Data source | Caveats |
|---|---|---|---|
| `plot32-arms-forest.png` | Plot 32 (F3b.1 layout, intervals only). Each arm minus `co-reveal`, and `one-per-word` minus `random-paced` and minus `shifted-boundary`: word breaks per 100 words (pooled MGSM + IFEval and per benchmark; τ 1.5, τ 2.0 as hollow diamonds) and score per benchmark, Spanish and English side by side. | `data/contrasts.csv` | CI95 = paired percentile bootstrap over item pairs (the same items in both cells), 10,000 resamples, seed 0; pooled stratified by benchmark. Scores use all items (no exclusion). The ±1 band is the table 37 margin, drawn for scale only. No Holm and no label. |
| `plot34-mechanism-arms.png` | Plot 34 per arm. Word breaks per 100 multi-token words by the largest number of the word's pieces revealed in the same forward (1 or 2 at k = 2), Spanish vs English, for `co-reveal` and each arm. | `data/mechanism.csv`, from the per-word rows (`reveal_fwds`). | Observational, not causal [hypothesis about confounding, as in checkpoint 1]. `one-per-word` still has 115 (es) and 5 (en) words in bin 2; that the R3 word of the predicted tokens differs from the final output word is the likely reason, not checked. CI95 = bootstrap over samples, 2,000 resamples. |
| `../tables/table38.md`, `../tables/table38.csv` | Table 38 (T3b.1). Per arm, language and scope: tpf_content, tpf_raw, shortfall steps (and rate over decode steps), shortfall positions per item, forwards per item, extra forwards vs `co-reveal` (paired, CI95), geometric-mean forward ratio, forwards per word, duplicates per 100 words and loop samples. | `items.csv` rows | T3b.1's `steps_total` is read as `nfe_decode` [hypothesis: same quantity]. Forward counts are per row in a batch-16 run and can depend on the batch. Repetition and loops use the exclusion; the other columns use all items. |
| `../tables/table41.md`, `../tables/table41.csv` | Table 41 (T3b.2). Six random `one-per-word` word breaks per language: word, subtype, tokens, reveal forward of each token, context. | Per-word rows (`metrics/broken_words@2/*k2-gopw-b16*.jsonl`) | Drawn with `random.Random(0).sample` (pools: 7,072 es, 505 en). Examples only. Flags unvalidated; T3b.2 asks for human-labelled words, which do not exist yet. |
| `data/*.csv`, `data/checks.md` | Cell-level aggregates behind the plots and the check log. | As above. | Aggregates only; no item text. |

## Observations (descriptive; not reviewed by a human)

- [measured] Pooled Spanish word breaks per 100 words, arm minus `co-reveal` (CI95): `one-per-word` −4.92 [−5.97, −3.92], `no-adjacent-pair` −3.50 [−4.59, −2.44], `random-paced` −1.34 [−2.41, −0.24], `shifted-boundary` −0.18 [−1.53, +1.18]. In English every arm is within ±0.3 of `co-reveal`.
- [measured] `one-per-word` minus `random-paced` in Spanish: −3.58 [−4.56, −2.60]; minus `shifted-boundary`: −4.73 [−5.98, −3.55]. These are the two Q3b.2-style controls, here at k = 2 and without Holm, so they carry no label.
- [measured] No score difference has a CI95 that excludes 0 (all arms, both benchmarks, both languages). The MGSM intervals are wide (n = 200; up to ±8.5 pp).
- [measured] Cost: pooled forwards per item change by −7 to +11 vs `co-reveal`; every CI95 of that mean difference includes 0 (all scopes). The geometric-mean ratio excludes 1 only for `no-adjacent-pair` in English, pooled: 1.061 [1.002, 1.126]. Pooled shortfall steps are 3.0 to 6.8% of decode steps (0.2 to 7.5% across all cells).
