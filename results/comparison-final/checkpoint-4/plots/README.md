# Checkpoint 4 figures (preregistration §10) and descriptive extras (rendered after the run)

Rendered on a laptop, CPU only, from the per-item rows of the runs (`results/<exp>/items.csv`, not in git) and from the preregistered tables that `scripts/checkpoint4.py` wrote to `../analysis/tables/`. **No human has reviewed any of this.** The word-break metric is **unvalidated** (no human labels, table 36 pending): every word-break number carries that label. Everything here is descriptive except the FLORES+ labels shown in figure 1, which come from the preregistered test (§5). Research note: `vault/10-research/investigations/2026-11-21-checkpoint4-analysis.md`.

Cells [measured]: L2R = `threshold-prefix` τ = 1.0 (`ptau1.0-b16`) and PARD = τ = 0.9 (`ptau0.9-b16`), Fast-dLLM v2 7B, batch 16, NVIDIA L4, bf16, greedy.

| Cells | Checkpoint | Machine and commit |
|---|---|---|
| L2R (MGSM, FLORES+, IFEval), PARD on FLORES+, PARD MGSM replicate | 4 | Franco's VM, add67c9 |
| PARD on MGSM and IFEval (§7 rule: IFEval PARD not rerun), Qwen2.5-7B AR | 3 | Franco's VM, c1f400e |
| k = 1 and threshold τ = 0.9 | 1 | Ciro's VM, b5d9364 (MGSM k = 1 at 6276f06) |

The PARD MGSM replicate is token-identical to checkpoint 3's PARD (400/400, `RESULT.md`), and its derived row equals checkpoint 3's exactly (`data/checks.md`). Token identity across VMs is not measured, so any difference involving the checkpoint 1 cells may include the machine [hypothesis].

## How to regenerate

```
uv run --with matplotlib python results/comparison-final/checkpoint-4/plots/make_plots.py [--results-dir results] [--stage derive|plot|all]
```

`derive` reads `results/{cp4-dllm,cp3-dllm,cp3-ar,cp1-main}-*/items.csv`, `results/cp4-dllm-*/summary_language_fidelity.csv` and `../../checkpoint-3/plots/data/cells.csv`, and writes `data/`. `plot` reads `data/`, `../analysis/tables/` and, if present, `../analysis/mechanism/first_divergence_types.csv`, and writes the PNGs. Bootstraps use numpy with seed 0, 10,000 resamples. Matplotlib is an ephemeral dependency (`--with`), not a project one.

## Data files

- `data/cells.csv`: checkpoint 3's 80 rows copied unchanged plus 10 checkpoint 4 rows (`l2r`, `pard` on FLORES+, `pard-rep`), same columns and formulas (forwards per output word and per content token as ratios of sums; word breaks with the IFEval response-language exclusion and a per-cell bootstrap CI; scores with `table37.quality_scores`). Score is a fraction for MGSM and IFEval and chrF++ for FLORES+.
- `data/fwd_table.csv`: per benchmark × language × role (k = 1, threshold τ 0.9, PARD, L2R, Qwen): forwards per generated token, per content token and per output word, content tokens per output word, mean generated tokens and mean output words (ratios of sums over all items). Not preregistered.
- `data/fidelity.csv`: language fidelity (`language_fidelity@1`, reading `strip_math`; subset `all`, and also `same_lang` for IFEval) of the checkpoint 4 cells, copied from the summaries. PARD on IFEval (checkpoint 3) has no fidelity summary, so it is missing. The CIs are prompt-clustered bootstraps from the summary and are provisional (see `analysis/language_fidelity.py`).
- `data/flores_truncation.csv`: FLORES+ outputs that hit the 128-token cap (`truncated` = `stopped_by == "length"`). Among those, the share where `flores_newline_cut` is true (the model wrote a newline and kept writing, and only the first line is scored) and the share with `flores_empty`. Also the mean sentence chrF++ of truncated vs non-truncated items. Sentence chrF++ is shown for display only; the benchmark score is corpus chrF++.
- `data/checks.md`: derivation checks. All of them returned 0 differences on 2026-11-21.

## Figures

**`fig1-forest.png` (§10.1, readings 1 and 2).** Q1 (the Spanish margin, score(L2R) − score(PARD)) and Q2 (Q1 minus the English margin) per benchmark, with 95% (thin) and 90% (thick) paired-bootstrap CIs. It has three panels: accuracy in pp (MGSM, IFEval, pooled), chrF++ (FLORES+) and word breaks per 100 words (PARD − L2R; MGSM, FLORES+, IFEval). The gray band is ±δ (5 pp, 1 chrF++, 0.25). The red line is the relevance threshold (2 pp, 1 chrF++; word breaks have none). FLORES+ is highlighted as the only tested benchmark (word breaks there are the secondary test). Accuracy rows show the preregistered `threshold_reading` (an estimate, read against 2 pp, not against δ). Source: `../analysis/tables/scores.csv` and `word_breaks.csv`. Caveats: IFEval PARD is from checkpoint 3; IFEval word breaks leave out 28 pairs; the word-break metric is unvalidated.

**`fig2-decomposition.png` (§10.2, reading 4).** For each benchmark and for the MGSM + IFEval pool, G(PARD) (the extra Spanish deficit relative to Qwen) is drawn as a stacked bar of G(L2R) ("what remains relative to L2R") plus the interaction I = Q2. Both parts are also drawn as separate bars with their 95% CIs, and the share I / G(PARD) is printed with its interval. Reported, not tested. G(L2R) mixes weights, the diffusion objective and mask context; this design cannot separate them. Source: `../analysis/tables/decomposition.csv`.

**`fig3-square.png` (§10.3).** The order × parallelism interaction plot per benchmark, with Spanish and English as colors. The x axis is one token per step vs adaptive. One line is the confidence order (k = 1 → threshold τ 0.9) and the other is left-to-right (L2R → PARD). Scores are in the top row, word breaks (symlog) in the bottom row. CIs are per-cell bootstraps from `data/cells.csv`; values come from `../analysis/tables/square.csv`, and the script asserts they match. Caveat, also printed in the figure: k = 1 and threshold come from checkpoint 1 on another VM, so the comparison between the lines mixes machines.

**`fig4-frontier.png` (§10.4).** An update of checkpoint 3's plot 33: score (bottom row) and word breaks (top row) against forwards (decode + commit) per content token, for every cell and benchmark × language. L2R and PARD on FLORES+ are new and are highlighted (yellow edge, labelled). The PARD MGSM replicate is not drawn because it is identical to checkpoint 3's point. Source: `data/cells.csv`. Caveats are as in checkpoint 3: three VMs; LLaDA ran at batch 1 on 25% of the items and has no CI.

**`fig5-mechanism.png` (§10.5, exploratory).** For each benchmark, it shows the share of first-divergence categories, Spanish vs English, among the L2R/PARD pairs whose outputs differ. Each category is the type of PARD's token at the first differing index: length, not co-revealed, or co-revealed as a word-internal piece, word start, digit, punctuation/space or other. n is the number of diverging pairs. Source: `../analysis/mechanism/first_divergence_types.csv`, written by `../analysis/mechanism.py`. The figure is skipped while that file is absent. Caveats: written after the run (§8); no noise floor (no mixed-batch run, §11); not reviewed.

**`fig6-forwards-per-word.png` (descriptive, not preregistered).** Forwards per output word (top) and word breaks per 100 words with 95% CIs (bottom), for k = 1, threshold τ 0.9, PARD, L2R and Qwen, Spanish vs English, per benchmark. Sources: `data/fwd_table.csv` and `data/cells.csv`. Caveats: k = 1 and threshold come from checkpoint 1 (another VM); PARD on MGSM and IFEval comes from checkpoint 3; the word-break metric is unvalidated.
