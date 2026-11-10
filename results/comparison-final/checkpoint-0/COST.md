# COST: checkpoint 0

Not reviewed by a human. Measured = from `job.sh` start/end epochs (`jobs/<name>/start_epoch`, `end_epoch`; same numbers as `job.sh status`). Projections are hypotheses built from the throughput measured here, not from `bench.py plan` (its fallback constants ignore the batch).

## Measured

VM wall clock for this checkpoint (one launch): 2026-11-09T19:28:48Z (`launch-env.txt`) to 23:36:08Z, when DONE was written: **4.12 h** of the 16 h cap. The `LAUNCH END` line in RUNLOG.md, written by the launcher a moment later, gives the exact end.

L4-hours of GPU jobs (sum of the `--gpu` job durations): **13,857 s = 3.85 h**. Overrun: none. The pilot did not need its cap exemption.

| Job | Kind | Seconds | L4-hours |
|---|---|---|---|
| download | snapshots already cached (idempotent check) | 3 | 0.001 |
| checkenv-v2 | `check_env.py --forward fast-dllm-v2-7b` | 98 | 0.027 |
| checkenv-llada | `check_env.py --forward llada-8b-instruct` | 92 | 0.026 |
| checkenv-qwen | `check_env.py --forward qwen2.5-7b-instruct-ar` | 92 | 0.026 |
| gputest-parity-v2 | v2 7B parity | 171 | 0.048 |
| gputest-batch-v2 | batched decoder (check a, GPU) | 54 | 0.015 |
| gputest-parity-llada | LLaDA parity | 625 | 0.174 |
| gputest-ar-generate | Qwen generate_batch | 120 | 0.033 |
| memcheck-v2-b16 | v2 memory check, B = 16 | 284 | 0.079 |
| memcheck-ar-b16 | Qwen memory check, B = 16 | 208 | 0.058 |
| smoke-v2-b1-es / -en | v2 τ 0.9, B = 1, 50 items | 521 / 374 | 0.145 / 0.104 |
| smoke-ar-b1-es / -en | Qwen, B = 1, 50 items | 791 / 813 | 0.220 / 0.226 |
| smoke-v2-b8-es / -en | v2, B = 8, 48 items | 226 / 166 | 0.063 / 0.046 |
| smoke-ar-b8-es / -en | Qwen, B = 8, 48 items | 231 / 204 | 0.064 / 0.057 |
| smoke-v2-b16-es / -en | v2, B = 16, 48 items | 243 / 175 | 0.068 / 0.049 |
| smoke-ar-b16-es / -en | Qwen, B = 16, 48 items | 186 / 164 | 0.052 / 0.046 |
| pilot-mgsm | `bench.py run cp0-pilot-mgsm.yaml` (3 cells x 100 items, B = 16) | 929 | 0.258 |
| pilot-flores | `bench.py run cp0-pilot-flores.yaml` | 223 | 0.062 |
| pilot-ifeval | `bench.py run cp0-pilot-ifeval.yaml` | 2,656 | 0.738 |
| diag-batch1-mgsm | `bench.py run cp0-batch1-mgsm.yaml` (k 1, 4 at B = 1) | 2,282 | 0.634 |
| diag-drop-es / -en | v2 τ 0.9 drop, B = 16 | 207 / 158 | 0.058 / 0.044 |
| diag-nocache-b1-es / -en | v2 τ 0.9 cache off, B = 1 | 532 / 398 | 0.148 / 0.111 |
| diag-nocache-b16-es / -en | v2 τ 0.9 cache off, B = 16 | 351 / 280 | 0.098 / 0.078 |

By step: load and GPU tests 1,255 s (0.35 h); memory check 492 s (0.14 h); latency smoke 4,094 s (1.14 h); pilot 3,808 s (1.06 h); diagnostics 4,208 s (1.17 h). CPU job `r3-agreement` (no GPU): 131 s.

## Measured throughput used for the projections (Fast-dLLM v2, B = 16, keep, pilot logs)

Seconds per full batch of 16 items, averaged over the 6 full batches of each pilot cell (the bench's canonical batches, longest prompt first, both languages):

| Benchmark (cap) | k = 1 | k = 4 | τ = 0.9 |
|---|---|---|---|
| MGSM (512) | 67.0 | 27.8 | 47.5 |
| FLORES+ (128) | 13.8 | 6.3 | 12.5 |
| IFEval (1280) | 190.3 | 81.5 | 116.0 |

Main items (both languages): MGSM 400 (25 batches), FLORES+ 1,924 (121 batches), IFEval 982 (62 batches).

## Projection of the remaining checkpoints

All numbers below are hypotheses (projections), not measurements.

| Checkpoint | Item | Projected L4-hours | Basis |
|---|---|---|---|
| 1 | v2 top-k k = 1, 3 benchmarks, main items | 4.21 | measured k = 1 per-batch times x batches |
| 1 | v2 top-k k = 2 | 2.61 | extrapolated: t = a + b/k fitted to the measured k = 1 and k = 4 totals (a = 1.01, b = 3.20) |
| 1 | v2 top-k k = 4 | 1.81 | measured k = 4 per-batch times x batches |
| 1 | v2 top-k k = 8 | 1.41 to 1.81 | extrapolated: fit gives 1.41; 1.81 (k = 4 time) used as the planning value because outputs got longer at k = 4 (IFEval en words 13,848 at k = 1 vs 24,321 at k = 4), so the fit may be optimistic |
| 1 | v2 threshold τ = 0.9 | 2.75 | measured τ = 0.9 per-batch times x batches |
| 1 | LLaDA control (B = 1; k 1, 4; es, en; 50 MGSM + 240 FLORES+ items per language) | about 8 (low confidence) | extrapolated: no LLaDA decode at this setting was timed. Basis: the LLaDA parity job ran about 4,100 forwards in about 600 s (about 0.14 s per forward at 150 to 290 tokens); assumed 0.28 s per forward at MGSM length (prompt + 512) and 0.14 s at FLORES+ length (prompt + 128). The checkpoint table's batch-1 ceiling is 5.8 h |
| 1 | **total** | **about 21** (cap 99) | |
| 2 | 4 grouping arms at k = 4 (`one-per-word`, `random-paced`, no-adjacent-pair, shifted-boundary), MGSM + IFEval, es and en; `co-reveal` reused | 6.4 to 15.0 | extrapolated: each arm between the measured k = 4 cost (1.60 h on MGSM + IFEval) and the measured k = 1 cost (3.74 h), because a shortfall reveals fewer than 4 tokens per step; the per-step word-map overhead was not timed |
| 2 | **total** | **6.4 to 15.0** (cap 36.8) | |
| 3 | `one-per-word` at k = 2 and k = 8, MGSM + IFEval | up to 7.5 | extrapolated: at most the k = 1 cost per setting (3.74 h each) |
| 3 | PARD (threshold-prefix, τ = 0.9), MGSM + IFEval | 2.3 to 3.7 | extrapolated: between the measured τ = 0.9 cost (2.33 h on MGSM + IFEval) and the k = 1 cost |
| 3 | Qwen2.5-7B AR anchor, 3 benchmarks, main items, B = 16 | about 3.5 | MGSM from the smoke (B = 16: 38.5 s per batch of 16, measured) = 0.27 h; IFEval extrapolated from the memory check (16 rows x 1280 tokens in a 208 s job, upper bound about 170 s per batch) = up to 2.9 h; FLORES+ extrapolated (about 10 s per batch, not measured) = 0.34 h |
| 3 | **total** | **about 13 to 15** (cap 45.5) | |

Every projected checkpoint fits its cap with margin. The largest uncertainties are LLaDA (not timed at its setting) and the arms' shortfall.
