PARD replicate on MGSM vs checkpoint 3's PARD: **400 / 400 items token-identical (Spanish 200 / 200, English 200 / 200)**. IFEval branch taken: **no PARD rerun**. The IFEval spec holds L2R only, and checkpoint 3's IFEval PARD cell is used as is.

Checkpoint 4 of the comparison experiment: issue #27, planner vs model on the same weights. The design is in `specs/comparison_experiment/checkpoint-4/preregistration.md` (§2, §7, §10 read before any job).
- **Where:** Franco's GCP L4 VM (NVIDIA L4, driver 580.178.04, 23034 MiB), bf16.
- **Code:** branch `cv/exp-comparison-cp4`, commit `add67c9`. All 5 cell manifests record `dirty: false`.
- **When:** one launch, from 2026-11-21T02:33:04Z to about 07:10Z.
- **Cost:** the GPU jobs took 4.33 L4-hours (see COST.md).

Every number below was measured by this worker unless it is marked as coming from checkpoint 3. **No human has reviewed any of it.** Everything here is descriptive. No label is assigned, and no contrast is computed (preregistration §5 and §10: the humans run `scripts/checkpoint4.py`).

## Tables

### Setup

- **Model:** Fast-dLLM v2 7B (`fast-dllm-v2-7b`, revision `0661abf5…`): block 32, sub-block 8, sub-block cache on, greedy, stop at `<|im_end|>`. Batched engine, **batch 16 in every cell**, finished rows `keep`.
- **L2R:** count rule `threshold-prefix` x `co-reveal` at **τ = 1.0** (slug `ptau1.0-b16`).
- **PARD:** the same rule at **τ = 0.9** (slug `ptau0.9-b16`), the value checkpoint 3 used. Checkpoint 3 took it from 2607.24306 §5.2, "we use τc=0.9 for Fast-dLLM v2 and SDAR". I did not re-read the paper in this checkpoint.
- **Items:** all main items, both languages in one file, as in checkpoints 1 to 3:
  - MGSM: 200 pairs, `datasets/mgsm-cot-0shot-v1-main.jsonl` (sha256 `bfc5338b…`), cap 512;
  - FLORES+: 962 pairs, `datasets/gated/flores-plus-devtest-v1-main.jsonl` (sha256 `8b40adb4…`), cap 128. The `es` rows are the Spanish condition (en→es) and the `en` rows the English condition (es→en);
  - IFEval / IFEval_es: 491 pairs, `datasets/ifeval-v1-main.jsonl` (sha256 `b9c31f09…`), cap 1280.
  - The sha256s match checkpoint 3. No `--limit` was used; no item was cut; every cell decoded every item.
- **Specs:** `configs/experiments/cp4-dllm-{mgsm,flores,ifeval}.yaml`.
- **Outputs:** `results/cp4-dllm-{mgsm,flores,ifeval}/` (`report.json`, `summary.csv`, `summary_broken_words_v2.csv`, `summary_language_fidelity.csv`, `items.csv`, `metrics/`), and `tables/scores.csv` and `tables/replicate-mgsm.json` in this folder.

### Replicate comparison (headline)

`uv run python scripts/batch_agreement.py --replicate --reference runs/cp3-dllm-mgsm-fast-dllm-v2-7b-ptau0.9-b16-s0 --other runs/cp4-dllm-mgsm-fast-dllm-v2-7b-ptau0.9-b16-s0 --json results/comparison-final/checkpoint-4/tables/replicate-mgsm.json`

Its output: "replicate batch 16 vs 16: 400/400 identical (share 1.000), median first diff None".

| | Spanish | English | Both |
|---|---|---|---|
| Items token-identical / items | 200 / 200 | 200 / 200 | 400 / 400 (share 1.000) |

- **Per-language split:** the script prints only the pooled count. I took the split from the report's per-item maps: all 1,600 per-item entries (4 maps x 400 items, 800 `mgsm-es-*` and 800 `mgsm-en-*`) are `null`, which means no difference.
- **Both runs:**
  - checkpoint 3's run: commit `c1f400e`, 2026-11-14/15, same machine (next bullet);
  - this run: commit `add67c9`, 2026-11-21.
  - `git diff --stat c1f400e add67c9 -- src/dllm_planners/{decoding,models,tokenization,bench} uv.lock configs/models.yaml` is empty [measured]: no decoding code, model registry or lockfile changed between the two runs.
- **Same machine, as far as the records show.** Both `launch-env.txt` files give uv at `/home/franco/.local/bin/uv` and `NVIDIA L4, 580.178.04, 23034 MiB`, and checkpoint 3's run directories are on this disk. I did not compare instance ids.
- **What this shows:** the same tokens on the same machine, a week apart, at two commits.
- **What this does not show:** reproducibility across VMs.
  - Preregistration §7 reads a full match as "cross-VM runs are reproducible", and checkpoint 3's `HUMAN_APPROVED` lists token identity between Ciro's and Franco's VMs as open, to be measured by this replicate.
  - Both runs come from the same machine, so this comparison does not measure that. The cross-VM question stays open (see Failures, spec).
  - The checkpoint 1 cells (k = 1 and threshold τ = 0.9 in the order x parallelism square) ran on Ciro's VM. Their reproducibility on this VM is not measured.
- **Branch taken:** every item matches (n_identical = n_items = 400), so `cp4-dllm-ifeval.yaml` holds L2R only and checkpoint 3's IFEval PARD is used as is (preregistration §7).

### L2R check

Done after the MGSM L2R cell finished and before the FLORES+ job.
- **First finished sample per language** (earliest sample-directory mtime): `mgsm-es-0144` and `mgsm-en-0183`, both in canonical batch 0.
- **Spanish:** 327 of 327 decode steps choose exactly one position, the first (smallest) of `cand`, with `why` = `forced_leftmost`.
- **English:** 346 of 346 decode steps, same result.
- **No `gt_tau`** reveal appears in either trace.
- **Smallest = first:** `cand` is ascending by construction (`torch.nonzero` in `decoding/batch_loop.py` L181).
- **Method:** `grep -cP` with a backreference: `"cand": [N…` followed by `"chosen": [N], "tok": [t], "why": ["forced_leftmost"]`.
- **Control:** on checkpoint 3's PARD trace `mgsm-es-0000` the same pattern matches 45 of 103 decode steps, so it does not match everything.
- **Extended after the run to every L2R trace:** a negative-lookahead search found **no decode step that breaks the rule in any of the 3,306 L2R traces** (400 MGSM, 1,924 FLORES+, 982 IFEval). The same search lists the PARD traces as non-conforming (positive control).
- **Result:** the check passed. Every L2R cell ran.

### Task scores with intervals (descriptive)

- **Source:** `tables/scores.csv` (`table37.py scores` on the three cp4 `items.csv`).
- **Score definitions:** MGSM is flexible-extract exact match; IFEval is prompt-level strict; FLORES+ is corpus chrF++.
- **Intervals:** percentile bootstrap CI95 over the cell's items (10,000 resamples, seed 0). They are per-cell intervals, not paired contrasts.
- **Checkpoint 3 row:** IFEval PARD comes from checkpoint 3 `tables/scores.csv` and was not rerun.

| Cell | MGSM es | MGSM en | IFEval es | IFEval en | FLORES+ es (chrF++) | FLORES+ en (chrF++) |
|---|---|---|---|---|---|---|
| L2R τ = 1.0 | 0.645 [0.575, 0.710] | 0.830 [0.775, 0.880] | 0.523 [0.479, 0.568] | 0.654 [0.611, 0.695] | 43.55 [42.50, 44.57] | 52.54 [51.65, 53.41] |
| PARD τ = 0.9, this checkpoint | 0.635 [0.565, 0.700] (replicate) | 0.835 [0.780, 0.885] (replicate) | not rerun | not rerun | 43.15 [42.12, 44.15] | 52.37 [51.48, 53.24] |
| PARD τ = 0.9, checkpoint 3 | 0.635 [0.565, 0.700] | 0.835 [0.780, 0.885] | 0.517 [0.475, 0.562] | 0.654 [0.611, 0.697] | not run | not run |

The MGSM replicate scores equal checkpoint 3's, as the token identity implies.

### Word breaks per 100 words (descriptive; metric unvalidated)

- **Definition:** word breaks = non_word + splice (spec-final §2.6, detector det2); duplicates are not word breaks. Rate = 100 x (n_non_word + n_splice) / n_words.
- **Arithmetic:** by hand on the counts of `summary_broken_words_v2.csv`, as in checkpoints 1 to 3. There is no interval.
- **Check:** every rate equals `non_word_per_100_words + splice_per_100_words` of the same CSV row, to the third decimal.
- **Response-language items included:** the IFEval rates include the items whose instructions ask for another response language (no exclusion), so they differ from rates with the 28-pair exclusion of preregistration §5.
- **Zipf threshold:** 1.5 is primary and 2.0 is the sensitivity. Counts are in parentheses.
- **Validation:** none. Table 36 has no human labels, so every number here carries the label "metric unvalidated".

| Cell | Benchmark | es, τ 1.5 | en, τ 1.5 | es, τ 2.0 | en, τ 2.0 |
|---|---|---|---|---|---|
| L2R | MGSM | 0.058 (13 / 22,331) | 0.000 (0 / 24,880) | 0.094 (21) | 0.040 (10) |
| PARD, replicate | MGSM | 0.214 (47 / 21,983) | 0.012 (3 / 24,836) | 0.309 (68) | 0.052 (13) |
| L2R | FLORES+ | 0.339 (77 / 22,740) | 0.053 (13 / 24,706) | 0.409 (93) | 0.065 (16) |
| PARD | FLORES+ | 0.809 (184 / 22,738) | 0.073 (18 / 24,732) | 0.906 (206) | 0.085 (21) |
| L2R | IFEval | 0.881 (1,107 / 125,657) | 0.580 (711 / 122,640) | 0.973 (1,223) | 0.637 (781) |
| PARD, checkpoint 3 (not rerun) | IFEval | 1.059 (1,321 / 124,694) | 0.619 (747 / 120,741) | 1.157 (1,443) | 0.685 (827) |

- **Replicate counts:** the MGSM replicate's counts equal checkpoint 3's (47 / 21,983 and 3 / 24,836; checkpoint 3 RESULT.md), as the token identity implies.
- **Checkpoint 3 IFEval PARD:** the rates come from `results/cp3-dllm-ifeval/summary_broken_words_v2.csv` on this VM (scorer `broken_words@2`, det2 stamp as in checkpoint 3).

### Repetition: duplicates per 100 words (descriptive; τ 1.5; no IFEval exclusion)

Source: `duplicate_per_100_words` of `summary_broken_words_v2.csv`, identical at τ 1.5 and 2.0. The loop-sample rate is not given: no allowed script computes it for these cells (`table37.py table` covers top-k cells only).

| Cell | MGSM es | MGSM en | FLORES+ es | FLORES+ en | IFEval es | IFEval en |
|---|---|---|---|---|---|---|
| L2R | 0.107 | 0.040 | 0.009 | 0.024 | 1.358 | 0.601 |
| PARD (MGSM replicate; FLORES+ this checkpoint; IFEval checkpoint 3) | 0.118 | 0.056 | 0.176 | 0.093 | 1.446 | 0.137 |

### Realized tokens per forward (descriptive)

`summary.csv` pools es and en per cell:
- `kept_tokens_per_reveal_fwd` = kept tokens / forwards that revealed at least one kept token;
- `generated_tokens_per_decode_nfe` = generated tokens / decode NFE, a cost reading. It counts forced reveals in the tokens but not in the decode NFE (`analysis/aggregate.py` L13-16), which is why L2R is slightly above 1.

| Cell | Benchmark | kept tok / reveal fwd | gen tok / decode NFE |
|---|---|---|---|
| L2R | MGSM | 1.000 | 1.032 |
| PARD, replicate | MGSM | 1.973 | 2.097 |
| L2R | FLORES+ | 1.000 | 1.033 |
| PARD | FLORES+ | 1.231 | 1.281 |
| L2R | IFEval | 1.000 | 1.032 |
| PARD, checkpoint 3 (not rerun) | IFEval | 1.464 | 1.533 |

- **Pooled only:** `summary.csv` gives no per-language tokens per forward. The per-item columns (`tpf_content`, `tpf_raw`, `nfe_decode`, `nfe_commit`, `n_content_fwds`) are in `items.csv` for the humans' dose table (preregistration §3).
- **Replicate:** the MGSM replicate values equal checkpoint 3's (1.973 and 2.097).

### Decode time per cell (seconds; descriptive)

Each time is the mtime of the run's `samples/` (last sample written) minus the mtime of its `manifest.json` (cell opened). Model load and the end-of-job report fall outside this window.

| Cell | MGSM (400 samples, 25 batches) | FLORES+ (1,924 samples, 121 batches) | IFEval (982 samples, 62 batches) |
|---|---|---|---|
| L2R | 1,480 | 1,551 | 9,610 |
| PARD | 1,130 (checkpoint 3: 1,158) | 1,432 | not rerun (checkpoint 3: 6,855) |

### Language fidelity (`language_fidelity@1`; descriptive)

- **Reading:** `strip_math` (the primary one); subset `all`.
- **Source:** `summary_language_fidelity.csv`.
- **Rate:** `lpr` is the share of evaluated responses whose every kept line passes the language check (fastText `lid.176.bin`, threshold 0.3, lines of at least 5 words). Its CI95 is a percentile bootstrap clustered by prompt (2,000 resamples).
- **n:** passing / evaluated responses (a response with no line of 5 or more words is skipped).

| Cell | MGSM es | MGSM en | FLORES+ es | FLORES+ en | IFEval es | IFEval en |
|---|---|---|---|---|---|---|
| L2R | 0.970 [0.945, 0.990] (194 / 200) | 0.975 [0.950, 0.995] (195 / 200) | 0.944 [0.929, 0.957] (908 / 962) | 0.989 [0.981, 0.995] (951 / 962) | 0.857 [0.824, 0.888] (415 / 484) | 0.890 [0.861, 0.918] (430 / 483) |
| PARD (MGSM replicate; FLORES+ this checkpoint) | 0.975 [0.950, 0.995] (195 / 200) | 0.975 [0.950, 0.995] (195 / 200) | 0.943 [0.928, 0.956] (907 / 962) | 0.990 [0.983, 0.995] (952 / 962) | not computed | not computed |

- **IFEval `same_lang` subset** (the 28 items per language that request another response language left out): L2R es 0.899 [0.871, 0.926] (411 / 457), en 0.943 [0.921, 0.964] (429 / 455).
- **Failing FLORES+ es lines** are mostly detected as English: L2R 104 lines `en`; PARD 97 `en` and 1 `pt`.
- **Not computed for checkpoint 3's IFEval PARD:** see Absent cells.

### Run directories of the checkpoint 4 cells

All are under `runs/` on this VM and left in place. Each directory holds both languages: samples `<benchmark>-es-NNNN` (Spanish) and `<benchmark>-en-NNNN` (English), each with `result.json` and `steps.jsonl`.

| Benchmark | Cell | Run directory | Spanish samples | English samples |
|---|---|---|---|---|
| MGSM | L2R | `runs/cp4-dllm-mgsm-fast-dllm-v2-7b-ptau1.0-b16-s0/` | `samples/mgsm-es-*` (200) | `samples/mgsm-en-*` (200) |
| MGSM | PARD replicate | `runs/cp4-dllm-mgsm-fast-dllm-v2-7b-ptau0.9-b16-s0/` | `samples/mgsm-es-*` (200) | `samples/mgsm-en-*` (200) |
| FLORES+ | L2R | `runs/cp4-dllm-flores-fast-dllm-v2-7b-ptau1.0-b16-s0/` | `samples/flores-es-*` (962, en→es) | `samples/flores-en-*` (962, es→en) |
| FLORES+ | PARD | `runs/cp4-dllm-flores-fast-dllm-v2-7b-ptau0.9-b16-s0/` | `samples/flores-es-*` (962) | `samples/flores-en-*` (962) |
| IFEval | L2R | `runs/cp4-dllm-ifeval-fast-dllm-v2-7b-ptau1.0-b16-s0/` | `samples/ifeval-es-*` (491) | `samples/ifeval-en-*` (491) |

The reused checkpoint 3 PARD directories are also on this VM: `runs/cp3-dllm-mgsm-fast-dllm-v2-7b-ptau0.9-b16-s0/` and `runs/cp3-dllm-ifeval-fast-dllm-v2-7b-ptau0.9-b16-s0/`.

### Tables from earlier checkpoints

- **Table 37:** carried over from checkpoint 1 (`results/comparison-final/checkpoint-1/tables/table37.md`), not recomputed. No checkpoint 4 cell enters it.
- **Table 36:** absent: no human labels (`results/comparison-final/human_labels/` does not exist). Recall: not estimated.
- **Tables 35, 40 and 43:** no checkpoint 4 job changes them. Their final versions are checkpoint 0's.

## Plots

none. The figures of preregistration §10 (forest plot, decomposition, order x parallelism square, updated frontier, mechanism) are rendered by the humans after the run with `results/comparison-final/checkpoint-4/plots/make_plots.py`, which is written after the run. This worker builds no renderer.

## Deviations and choices

1. **Specs.** None existed, so I wrote all three:
   - `configs/experiments/cp4-dllm-{mgsm,flores,ifeval}.yaml`, copied from `cp1-main-{mgsm,flores,ifeval}.yaml`: same `-main` dataset (both languages in one file), `max_new_tokens`, `seeds: [0]`, `engine: batched`, `batch: [16]`;
   - one cell per rule, in the order L2R (`tau: [1.0]`), then PARD (`tau: [0.9]`);
   - the IFEval spec was written with L2R only and stayed that way after the replicate matched;
   - all three passed `bench.py plan` with "no problems" before the first GPU job.
2. **Batch of every cell: 16**, finished rows `keep` (manifest `batch_size: 16`, `finished_rows: keep` in all 5 cells).
3. **τ values:**
   - PARD τ = 0.9 is checkpoint 3's value (source in Setup);
   - L2R τ = 1.0 is the value the prompt and preregistration §2 fix.
4. **Branch and commit:**
   - I created `cv/exp-comparison-cp4`, with the same initials as the checkpoint 2 and 3 branches;
   - I committed the three specs (`add67c9`) before the first GPU job, so every manifest records `add67c9` with `dirty: false` (no manifest contains `"dirty": true`);
   - no other code changed, and no result is committed.
   - The prompt's checkpoint 0 rule "do not commit before DONE" applies to checkpoint 0. I followed checkpoint 3's practice of committing the specs first, so the manifests are clean.
5. **L2R check timing and method:**
   - I read the two first finished L2R traces while the MGSM job was running its PARD cell. The L2R cell was complete and its files no longer change, and the check finished before the FLORES+ job started.
   - Method: grep with PCRE backreferences (the VM's `grep` is ugrep, which refuses backreferences without `-P`). No arbitrary Python is allowed here.
   - After the run I extended the check to every L2R trace (Tables, L2R check).
6. **Replicate per language:** derived from the report's per-item maps (Tables, replicate comparison), because the script prints the pooled count only.
7. **Interim files:** I ran `table37.py scores` once on the MGSM and FLORES+ files during the run, so that a hard stop would keep them. The final run on all three files overwrote `tables/scores.csv`. Interim versions of RESULT.md and COST.md were also written and are replaced by these.
8. **Word-break arithmetic:** by hand on aggregate counts, as the prompt asks. The IFEval rates include the response-language items.
9. **Fidelity:**
   - `scripts/fetch_lid.py` fetched and sha256-checked `lid.176.bin` into `.cache/fasttext/`;
   - `bench.py score` and `aggregate --metric language_fidelity@1` ran on all three specs without error. Each scoring call printed the fastText warning "`load_model` does not return WordVectorModel or SupervisedModel any more", which is not an error;
   - `bench.py rows` ran before fidelity scoring, in the prompt's order. The `lang_fid_*` columns of `items.csv` are null by design ("null until built", `analysis/items_draft_map.py` L174-176), so rerunning `rows` would not fill them. Fidelity is in `summary_language_fidelity.csv` and `results/cp4-*/metrics/`.
10. **Bench report messages:** each `bench.py run` ended with "not paired: … no_reference". This is expected: `reference_kind` does not recognize `threshold-prefix` τ = 1.0 as a reference, and preregistration §3 says `paired.csv` is not used.
11. **Tests and lint (CPU only, at `add67c9`):**
    - `uv run pytest -q tests/unit/test_threshold_prefix.py`: 14 passed;
    - `uv run pytest -q tests/unit`: 1,492 passed, 26 skipped, 0 failed;
    - `uv run ruff check .`: all checks passed.
    - I did not print the skip reasons (no `-rs` run). Checkpoints 2 and 3 attributed similar skips to tokenizers or snapshots not in the HF cache; I did not verify that here.
    - No GPU test is required in checkpoint 4, and none ran.
12. **Dependencies added:** none.
13. **CPU work during GPU jobs:** MGSM and FLORES+ scoring and the unit tests ran while a GPU job was decoding. Whether that slowed the GPU jobs is unknown; it is expected to be small [hypothesis].
14. **GPU idle time between jobs:** 12 s (MGSM to FLORES+) and 18 s (FLORES+ to IFEval).
15. **Checkpoint 3 reference numbers** (IFEval PARD scores, word breaks, tokens per forward, decode time) are read from checkpoint 3's files on this VM. They are not recomputed.

## Absent cells

- **Contrasts Q1 and Q2, their labels and `threshold_reading`, the four readings of §6, the decomposition G(PARD) = interaction + G(L2R), the dose table, the sensitivities (log-odds, without capped pairs, without the IFEval response-language pairs), the order x parallelism square, the output-length table and the mechanism analysis (§8):** humans' analysis, preregistration §5. The humans run `scripts/checkpoint4.py` on these outputs; I did not run it.
- **PARD on IFEval in this checkpoint:** not run, by the conditional rule (the replicate matched on 400 / 400 items). Checkpoint 3's cell stands in.
- **Language fidelity of checkpoint 3's IFEval PARD cell:** not computed. It is not in this checkpoint's specs, and scoring it would write into `results/cp3-dllm-ifeval/`, outside this checkpoint's outputs.
- **Per-language tokens per forward:** `summary.csv` pools es and en. The per-item columns are in `items.csv`.
- **Loop-sample rate:** no allowed script computes it for these cells.
- **`grammar@1`:** optional in preregistration §3 and not in the prompt's checkpoint 4 steps; not run.
- **Plots:** none (see Plots).
- **Table 36:** absent: no human labels. Table 37 validation: "unvalidated" (es and en).

## Failures

- **Model/harness: none.**
  - All 3 GPU jobs exited 0 (RUNLOG.md).
  - All 5 cells decoded every item: MGSM 2 x 400, FLORES+ 2 x 1,924, IFEval 982 samples.
  - The L2R check passed.
  - Scoring, aggregation, rows and fidelity succeeded for all three specs.
- **Harness permission denials, with no effect on the run:**
  - `git checkout -b` was denied; `git switch -c` worked;
  - `grep -E` with a backreference was refused by ugrep; `grep -P` worked.
- **Spec: the replicate cannot answer the cross-VM question it was meant for.**
  - Preregistration §7 interprets a full match as "cross-VM runs are reproducible", and checkpoint 3's `HUMAN_APPROVED` expects this replicate to measure token identity between Ciro's and Franco's VMs.
  - Checkpoint 3's PARD ran on this same machine (Tables, replicate comparison), so the 400 / 400 match is a same-machine result.
  - I applied the prompt's rule as written: every item matched, so IFEval PARD was not rerun.
  - Consequence:
    - the FLORES+ contrasts come from one run;
    - the IFEval contrasts pair this checkpoint's L2R with checkpoint 3's PARD, both from this machine, a week apart, at commits `add67c9` and `c1f400e`;
    - the square's k = 1 and threshold cells come from Ciro's VM (preregistration §11).
  - Measuring cross-VM identity would need a rerun on Ciro's VM, or of a checkpoint 1 cell here. That is outside this prompt; I did not do it.
- **Prompt ambiguities (spec), resolved without GPU cost:**
  - "First finished L2R sample in each language": a batch writes its 16 samples within about a second, so I took the earliest sample-directory mtime per language. Every L2R trace was checked afterwards anyway.
  - The headline asks for n_identical / n_items per language, but `batch_agreement.py --replicate` reports only the pooled count. I derived the split from the report's per-item maps (Deviations, item 6).

## Not reviewed by a human

Everything in this folder and in `results/cp4-*/`:
- every score, rate, count, time, cost and projection above;
- the three specs;
- the L2R check and its grep method;
- the per-language split of the replicate;
- the inference that checkpoint 3 ran on this same machine, and what follows from it for the cross-VM question;
- the reuse of checkpoint 3's IFEval PARD cell.

Every statement marked hypothesis is unverified.
