# figures/

Figures of the paper. Never edit the PDFs by hand: regenerate them.

```
uv run --with matplotlib python paper/figures/make_figures.py
```

`make_figures.py` reads only committed CSVs under `results/comparison-final/` and writes:

| File | Paper | Source |
|---|---|---|
| `fig-teaser.pdf` | Fig. 1 (§1, teaser), column width | `checkpoint-3/plots/data/cells.csv` (MGSM, IFEval: Qwen2.5 AR, co-reveal k = 1, threshold, PARD) |
| `fig-breaks-vs-k.pdf` | Fig. 3 (§5.1), column width | `checkpoint-1/plots/data/word_breaks_per_cell.csv` (pooled rows) |
| `fig-frontier.pdf` | Fig. 4 (§5.3), text width | `checkpoint-3/plots/data/cells.csv` |
| `../tables/grouping-arms.tex` | Table (§5.2) | `checkpoint-3/plots/data/cells.csv`; fails if the pooled Spanish rates differ from the checkpoint 2 and 3 RESULT.md headlines |

`planners.tex` (Fig. 2) is TikZ, compiled with the paper; its segmentation and confidences are illustrative.

Style: language is color (Spanish orange `#eb6834`, English blue `#2a78d6`) plus line style (solid / dashed) so the figures survive grayscale; planner is the marker. Serif font (Times if installed, else STIX, which ships with matplotlib). The palette validator of the dataviz guide was not run (no Node on this laptop); both hues are slots 1-2 of its validated reference palette.
