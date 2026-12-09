ft-es checkpoint 2, FLORES+ en→es, PARD τ 0.9, 256 new tokens, n = 962 per model: chrF++ on the extracted translation M0 48.85 [48.23, 49.49] / M1 48.03 [47.37, 48.69] / M2 48.26 [47.61, 48.92]; tokens per forward M0 1.516 [1.504, 1.528] / M1 1.596 [1.581, 1.612] / M2 1.669 [1.653, 1.686] (not comparable with the Nemotron checkpoint-1 FLORES+ cells, which used 128 tokens).

This worker measured everything below on the L4 VM, in one launch (2026-12-05). It is descriptive only, and no human has reviewed it.

- **HEAD SHA of this launch** (`git log -1 --format=%H`): `b297fe8ebd48f29e3fc7b82d78d47b59ca082c74`, branch `cv/ftes-eval`. This is the same commit as checkpoint 1.
- **Report of record:** `tables/report-20261205T213740Z/`. It comes from job `ft-report` (exit 0), which ran `scripts/ft_report.py --items results/ft-es-c2-flores/items.csv --runs-dir runs`.
  - The input has 2886 rows (sha256 `443bfda7…c7b684`), rebuilt with `rows --complete-only` after the last cell job.
  - The manifest has `incomplete_groups: []` and `exit_ok: true`. It records git `b297fe8e…`, dirty false, and the dataset sha256 `8b40adb4fb1d…`.
- **Intervals** come from the tool: 95 % percentile bootstrap, paired over items, 10,000 resamples, seed 0.
- **chrF++** is corpus chrF++ (sacrebleu 2.6.0), in points.
- **Validation status:**
  - The word-break metric (broken_words@2) is unvalidated against human labels in Spanish.
  - The translation extractor (`scoring/flores_extract.py`) has no human validation recorded in this folder.
  - Both are reported as they are.
- **No comparison with the Nemotron experiment:** none of the FLORES+ numbers below is comparable with the Nemotron checkpoint-1 FLORES+ cells. Those cells used a 128-token cap and batched es and en together; these use 256 tokens and Spanish only.

## Tables

### Q5: FLORES+ en→es, summary

The full tables follow below. The chrF++ intervals are the tool's marginal 95 % CIs: on the official cut from `flores-es_side_by_side.csv`, on the extracted translation from `flores-es_flores_rescore.csv`.

| model | chrF++, official cut (OD-74) | chrF++, extracted translation | tokens per forward | cap hits (256) |
|---|---|---|---|---|
| M0 | 13.10 [11.70, 14.53] | 48.85 [48.23, 49.49] | 1.516 [1.504, 1.528] | 132 / 962 (0.137 [0.115, 0.159]) |
| M1 | 14.93 [13.53, 16.37] | 48.03 [47.37, 48.69] | 1.596 [1.581, 1.612] | 88 / 962 (0.091 [0.074, 0.110]) |
| M2 | 15.71 [14.30, 17.12] | 48.26 [47.61, 48.92] | 1.669 [1.653, 1.686] | 131 / 962 (0.136 [0.115, 0.158]) |

**Official cut and extracted translation differ.** The official cut strips leading whitespace and keeps the first line (OD-74). The tool's extractor classed each output:
- 787 (M0), 749 (M1) and 747 (M2) of the 962 outputs as `after_label_line`;
- 169, 207 and 176 as `first_line`;
- 6, 6 and 39 as `inline_label`;
- 0 as `no_translation`.

The extracted text differs from the official cut for 812, 797 and 798 outputs (`flores-es_flores_rescore.csv`). I read no output by hand in this checkpoint.

The Nemotron checkpoint-1 worker had flagged that the official cut can score a preamble line instead of the translation (2 outputs read there). These counts are the tool's classification of the same form; no human has validated it.

### Q5: side by side (`flores-es_side_by_side.csv`)

Value [95 % CI], n = 962 per model, 0 null rows in every cell. Where a metric's definition comes from the docstring of `analysis/ft_es.py`, the table says so.

| metric | M0 | M1 | M2 |
|---|---|---|---|
| chrF++, official cut | 13.099 [11.700, 14.525] | 14.933 [13.526, 16.375] | 15.714 [14.296, 17.124] |
| tokens per forward | 1.516 [1.504, 1.528] | 1.596 [1.581, 1.612] | 1.669 [1.653, 1.686] |
| forwards per word (pooled `nfe_gen` / `out_words`; `out_words` counts the official-cut words) | 16.19 [14.70, 17.93] | 11.98 [10.92, 13.19] | 10.44 [9.59, 11.42] |
| NFE per answer (prefill incl.) | 116.38 [113.56, 119.27] | 99.91 [97.14, 102.73] | 99.41 [96.69, 102.13] |
| broken words / 100 (items.csv broken_words@2; unvalidated) | 0.481 [0.327, 0.651] | 0.554 [0.401, 0.712] | 0.552 [0.400, 0.710] |
| cap hits (256) | 0.137 [0.115, 0.159] | 0.091 [0.074, 0.110] | 0.136 [0.115, 0.158] |
| empty outputs | 0.000 | 0.000 | 0.000 |
| content tokens | 176.68 [172.37, 181.07] | 159.83 [155.47, 164.27] | 166.99 [162.41, 171.69] |
| output words (official cut) | 7.13 [6.52, 7.74] | 8.25 [7.62, 8.90] | 9.42 [8.77, 10.07] |
| batch forwards | 228.79 [228.27, 229.25] | 214.42 [213.67, 215.11] | 214.83 [214.12, 215.53] |

`out_words` counts the official-cut words. The evidence: its mean times 962 equals `words_official` in the rescore table for all three models (6856, 7940, 9065).

The forwards-per-word row therefore divides the forwards of the whole output by the words of the first line. The extracted-span version is in the rescore table below.

### Q5: paired differences (`flores-es_differences.csv`)

Difference [paired 95 % CI]. n_paired = 962 in every row, with 0 null and 0 unpaired rows.

| metric | M1 − M0 | M2 − M0 | M2 − M1 |
|---|---|---|---|
| chrF++, official cut | +1.835 [+0.590, +3.090] | +2.615 [+1.376, +3.904] | +0.780 [−0.378, +1.931] |
| tokens per forward | +0.080 [+0.068, +0.093] | +0.153 [+0.140, +0.167] | +0.073 [+0.058, +0.087] |
| forwards per word (official-cut words) | −4.21 [−5.49, −3.05] | −5.75 [−7.15, −4.52] | −1.54 [−2.46, −0.66] |
| NFE per answer | −16.47 [−19.06, −13.94] | −16.97 [−19.69, −14.26] | −0.51 [−3.03, +2.01] |
| broken words / 100 (unvalidated) | +0.073 [−0.078, +0.225] | +0.070 [−0.109, +0.248] | −0.003 [−0.155, +0.153] |
| cap hits | −0.046 [−0.071, −0.022] | −0.001 [−0.027, +0.024] | +0.045 [+0.021, +0.068] |
| empty outputs | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| content tokens | −16.85 [−20.76, −13.02] | −9.69 [−13.89, −5.44] | +7.16 [+3.27, +11.08] |
| output words (official cut) | +1.13 [+0.61, +1.64] | +2.30 [+1.73, +2.88] | +1.17 [+0.60, +1.73] |
| batch forwards | −14.37 [−15.05, −13.70] | −13.96 [−14.89, −13.07] | +0.41 [−0.44, +1.25] |

### Q5: rescore on the extracted translation (`flores-es_flores_rescore.csv`)

`fpw_extracted` follows the tool's docstring: the decode + commit forwards of the whole output over the `\p{L}+` words of the extracted span, as a mean over items with words. The extracted columns carry the tool's marginal 95 % CIs.

| model | n | first_line / after_label_line / inline_label / no_translation | changed | span cut by cap | cap hits | chrF++ official | wb official (words) | chrF++ extracted | wb extracted (words), unvalidated | fpw extracted |
|---|---|---|---|---|---|---|---|---|---|---|
| M0 | 962 | 169 / 787 / 6 / 0 | 812 | 0 | 132 | 13.099 | 0.452 (6856) | 48.852 [48.229, 49.492] | 0.679 [0.571, 0.791] (22830) | 5.400 [5.214, 5.597] |
| M1 | 962 | 207 / 749 / 6 / 0 | 797 | 0 | 88 | 14.933 | 0.504 (7940) | 48.028 [47.372, 48.685] | 0.809 [0.695, 0.927] (22744) | 4.667 [4.491, 4.847] |
| M2 | 962 | 176 / 747 / 39 / 0 | 798 | 0 | 131 | 15.714 | 0.452 (9065) | 48.260 [47.610, 48.922] | 0.744 [0.634, 0.860] (22719) | 4.687 [4.513, 4.867] |

The rescore computes word breaks on the official cut differently from the side-by-side table:
- side by side, from items.csv `bw_broken` / `bw_words`: M0 0.481, M1 0.554, M2 0.552;
- rescore, from the word rows inside the official span: 0.452, 0.504, 0.452.

I did not reconcile the two; both are printed as the tool wrote them.

### Q5: paired differences on the extracted translation (`flores-es_flores_differences.csv`)

Difference [paired 95 % CI], n_paired = 962 in every row.

| metric | M1 − M0 | M2 − M0 | M2 − M1 |
|---|---|---|---|
| chrF++, extracted | −0.824 [−1.184, −0.485] | −0.592 [−0.923, −0.271] | +0.232 [−0.081, +0.533] |
| word breaks / 100, extracted (unvalidated) | +0.130 [+0.020, +0.241] | +0.065 [−0.034, +0.167] | −0.065 [−0.163, +0.032] |
| forwards per word, extracted | −0.732 [−0.864, −0.606] | −0.713 [−0.854, −0.575] | +0.019 [−0.107, +0.146] |

On the official cut the chrF++ differences against M0 are positive; on the extracted translation they are negative. I give no reading of that beyond the numbers.

### Empty outputs (`flores-es_empty_outputs.csv`)

- No model produced an empty output: n_empty = 0 of 962 for M0, M1 and M2, so tokens per forward has 962 non-null rows per arm.
- The all-item metric (content tokens / total NFE of the answer; an empty output counts 0), per arm: M0 1.505 [1.492, 1.517], M1 1.586 [1.571, 1.601], M2 1.656 [1.640, 1.672].
- Its paired differences, with n_paired 962:
  - M1 − M0: +0.082 [+0.069, +0.094];
  - M2 − M0: +0.151 [+0.137, +0.165];
  - M2 − M1: +0.070 [+0.055, +0.084].

### Agreement (`flores-es_agreement.csv`)

| base | other | n_paired | identical output ids | identical content ids |
|---|---|---|---|---|
| M0 | M1 | 962 | 28 (0.029) | 28 (0.029) |
| M0 | M2 | 962 | 28 (0.029) | 28 (0.029) |
| M1 | M2 | 962 | 36 (0.037) | 36 (0.037) |

The tool also writes `same_answer` = 0 and `both_no_answer` = 962 for every pair. The module's docstring defines "same answer" through `mgsm_final_answer`, which FLORES+ rows do not carry. So those two columns do not apply to translation, and I leave them out of the table.

### Run directories (all under `runs/`, left in place)

| spec | cell_id | run_id (= `runs/<run_id>`) |
|---|---|---|
| ft-es-c2-flores | dfd82276e4d6 | ft-es-c2-flores-nemotron-labs-diffusion-3b-ptau0.9-b32-s0 |
| ft-es-c2-flores | 73946ce82908 | ft-es-c2-flores-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b32-s0 |
| ft-es-c2-flores | 7e396855e73e | ft-es-c2-flores-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b32-s0 |

The bench also wrote `results/ft-es-c2-flores/`, left in place: `report.json`, `summary.csv`, `paired.csv`, `summary_broken_words_v2.csv`, `items.csv` and `metrics/`.

No speed statement is made: checkpoint 2 ran no `timing` job. Tokens per forward and forwards are not time.

## Plots

None. The figures and the Spanish PDF report belong to the humans' report (S5).

## Gate

Checkpoint 2 has no gate of its own. The adapter acceptance gate was accepted in checkpoint 1 (`results/ft-es/checkpoint-1/RESULT.md`, "Gate") at the same HEAD SHA `b297fe8e…`.

The M1 and M2 run manifests of this checkpoint carry the adapters that gate accepted:
- M1: `artifacts/ft-es/m1/ckpt-p100`, fingerprint `fca0f00a…78c8`, step 676, scope bidirectional;
- M2: `artifacts/ft-es/m2/ckpt-p100`, fingerprint `c3ec7263…bb85`, step 676, scope bidirectional.

## Deviations and choices

1. **Preflight.**
   - `bench.py plan configs/experiments/ft-es-c2-flores.yaml --check-prompts` printed "no problems". It read 962 items (dataset sha256 `8b40adb4fb1d…`).
   - Every cell shows `batch=32`.
   - The YAML has no `batching:` key (the word appears only in a comment), so `padded` applies.
   - The cell ids and run ids are in the run-directory table above, in the printed order.
2. **Data check.** `ls datasets/gated/flores-plus-devtest-v1-main.jsonl` and `ls -la datasets/gated` were denied by the permission checker, and I did not work around it. Evidence that the file was present:
   - `bench.py plan` read it;
   - each of the three cells decoded 962 items from it;
   - the `ft_report.py` manifest records its sha256 `8b40adb4fb1ddc8d…`.

   I listed both final adapter directories with `ls`: each holds `adapter_config.json`, `adapter_model.safetensors`, `step.json` and `README.md`.
3. **Batch of every cell.** Each cell ran padded canonical batches, B = 32, finished rows `keep`, with one model load. The job logs show 30 batches of 32 plus 1 of 2: 962 samples.
4. **Git SHA of every cell.** The three run manifests all carry `b297fe8ebd48f29e3fc7b82d78d47b59ca082c74`, dirty false, branch `cv/ftes-eval`. No provenance refusal and no resume happened.
   - `launch-env.txt` says `dirty: true`.
   - At launch, `git status --short` listed only untracked paths: `.cache`, `datasets/gated`, `results/ft-es-c1-mgsm-en/`, `results/ft-es-c1-mgsm-es/`, `results/ft-es/checkpoint-1/` and `results/ft-es/checkpoint-2/`.
5. **Projections.** COST.md gives each GPU job's projection and the seconds per sample behind it.
   - fl-m0 used the prompt's extrapolation, 0.781 × 256/128.
   - fl-m1 used my own fl-m0 value. Both it and the fl-m2 projection were also checked against checkpoint 1's cell-time ratios. Every job fitted under both projections.
6. **Order of the CPU jobs.** The four bench CPU jobs of step 3 ran one at a time, without `--gpu`, after the last cell, with no GPU job running: `report`, then `score --metric broken_words@2 --taus 1.5,2.0`, then `aggregate --metric broken_words@2`, then `rows --complete-only`. `ft_report.py` ran after them.
7. **bench report pairing.** `bench.py report` printed `not paired: <cell>: no_reference` for each of the three cells. As in checkpoint 1, the spec has no reference cell for the bench's own `paired.csv`, and the M0 / M1 / M2 pairing comes from `ft_report.py`. I record this as printed, not as a failure.
8. **Choices in this file.**
   - I left the MGSM-only agreement columns out of the agreement table (see the note there).
   - I did not reconcile the two word-break computations on the official cut (see the note under the rescore table).
9. **No code changes.** I made no code change and added no dependency. I passed no `--audit-*` option. Checkpoint 2 prescribes no test, so I ran none and skipped none. With no code change, I created no `exp` branch and made no commit.

## Absent cells

None. All 3 cells are complete: `bench.py status` shows 962/962 for each, 2886/2886 in total. `rows --complete-only` wrote 2886 rows from 3 cells and excluded 0 cells.

## Absent diagnostics

None. Checkpoint 2 prescribes no diagnostic.

Absent tables:
- None of the prompt's FLORES+ tables is missing.
- The figures are absent: humans' report (S5).

## Failures

None. Every job (3 GPU cells, 5 CPU jobs) ended with exit 0, and no job was LOST or resumed.

Observations, not classified as failures:
- **Model load warning.** Each model load prints the transformers warning ``Unrecognized keys in `rope_scaling` for 'rope_type'='yarn': {'llama_4_scaling_beta', 'rope_theta'}``, as in checkpoint 1. I did not investigate it.
- **Denied `ls`.** The `ls` of `datasets/gated/` was denied by the permission checker (see "Deviations and choices", item 2). The run did not depend on it.

## Not reviewed by a human

Everything in this folder, including:
- every table and value above;
- the extractor counts;
- the note on the two word-break computations;
- the cost accounting and the checkpoint 3 projection;
- the choices under "Deviations and choices".

The word-break metric is unvalidated against human labels. No human validation of the FLORES+ translation extractor is recorded in this folder.
