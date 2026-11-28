# Nemotron-Labs-Diffusion-3B smoke

Measured by this smoke; not reviewed by a human. No claim beyond these numbers.

- GPU: NVIDIA L4, driver 580.178.04, torch 2.9.1+cu128, transformers 4.57.6
- git e51be6cb5bbc5193f40edfd04e206177fb60c8b3 (dirty: no), model nemotron-labs-diffusion-3b @ 0d51902da1f8869f83413ce642fab402fa5641e0, bfloat16, seed 0

## 1. Parity at B = 1

Pass: no. Wall time 1607.0 s.

n = 32 MGSM prompts (half es, half en), max_new_tokens 512, tau 0.9. Tokens compared up to the first stop.

| comparison | n | identical | pass | nfe diff: count |
|---|---|---|---|---|
| diffusion_vs_generate | 32 | 30 | no | {"-26": 1, "-1": 26, "0": 4, "14": 1} |
| ar_vs_ar_generate | 32 | 32 | yes | {"0": 32} |
| pard_batched_vs_loop | 32 | 32 | yes | {"0": 32} |
| ar_batched_vs_loop | 32 | 32 | yes | {"0": 32} |

nfe_diff of (a) is our decode + commit forwards minus the official nfe (which has no prefill); NemotronAdapter documents up to 2 forwards fewer at a stop token, tokens identical

## 2. Artificial padding

Pass: yes. Wall time 580.7 s.

n = 8 prompts x pads [1, 13, 64] (24 rows), B = 1. Pass = the fp32 logit check on these weights: padded vs the same prompt through the same masked SDPA call (N = 0) <= 0.01 (our choice, PAD_LOGIT_TOL_FP32), TF32 off. The bfloat16 columns are informational; the kernel column is the noise floor without any padding (masked N = 0 vs the stock path).

| forward | fp32 padded vs masked (pass) | fp32 tolerance | fp32 kernel floor | bfloat16 padded vs masked | bfloat16 kernel floor |
|---|---|---|---|---|---|
| diffusion_prefill | 0.00029 | 0.010 | 0.000459 | 3.22 | 1.64 |
| diffusion_block | 0.000162 | 0.010 | 0.00013 | 0.984 | 0.93 |
| diffusion_commit | 9.73e-05 | 0.010 | 6.2e-05 | 0.594 | 0.531 |
| ar_encoder | 0.00029 | 0.010 | 0.000459 | 3.22 | 1.64 |

bfloat16 full-decode token identity vs no padding (informational): PARD 9/24, AR 10/24. A bfloat16 mismatch can come from the masked SDPA kernel (see its noise floor), not from a leak. Logits pass (fp32): yes.

## 3. Memory and seconds per sample

Pass: yes. Wall time 2316.6 s.

Worst case: the B longest prompts (tokens) over mgsm main, mgsm11 main (11 languages) and FLORES+ main; stop set = {vocab_size + 1}, an id outside the vocabulary, so no row stops and every row generates max_new_tokens tokens. CUDA: yes (peaks null without it).

| decoder | B | longest prompt | peak alloc GiB | peak reserved GiB | OOM | reached cap | wall s |
|---|---|---|---|---|---|---|---|
| pard | 16 | 334 | 9.285 | 9.904 | no | yes | 72.269 |
| ar | 16 | 334 | 8.698 | 10.123 | no | yes | 46.753 |
| pard | 32 | 334 | 11.422 | 12.668 | no | yes | 137.108 |
| ar | 32 | 334 | 10.250 | 15.480 | no | yes | 77.558 |
| pard | 64 | 334 | 15.700 | 18.115 | no | yes | 270.115 |
| ar | 64 | 334 | 13.353 | 21.746 | no | yes | 137.310 |

Largest batch that passed (no OOM and every row at the cap, both modes): 64.

Seconds per sample (decode_batch_nemotron wall time with record_steps=True (the bench path), summed over batches, divided by the rows; includes no model load):

| decoder | batching | B | n | mean realized B | s/sample | mean generated | OOM |
|---|---|---|---|---|---|---|---|
| pard | padded | 16 | 64 | 16 | 2.346 | 267.562 | no |
| ar | padded | 16 | 64 | 16 | 1.827 | 272.719 | no |
| pard | padded | 32 | 64 | 32 | 2.428 | 268.312 | no |
| ar | padded | 32 | 64 | 32 | 1.667 | 281.500 | no |
| pard | padded | 64 | 64 | 64 | 3.134 | 268.609 | no |
| ar | padded | 64 | 64 | 64 | 1.666 | 281.625 | no |
| pard | bucketed | 64 | 64 | 1.488 | 3.827 | 269.953 | no |
| ar | bucketed | 64 | 64 | 1.488 | 7.668 | 278.172 | no |

## 4. Quality: padded B vs B = 1

Pass: yes. Wall time 3855.8 s.

Padded batches at B = 32 (--quality-batch) vs B = 1 (loop), 100 MGSM items per language; paired bootstrap 95 % CI (10000 resamples, seed 0).

| decoder | lang | n | score B=1 | score batched | mean diff | CI95 | CI has 0 | identical tokens |
|---|---|---|---|---|---|---|---|---|
| pard | es | 100 | 0.270 | 0.230 | -0.040 | -0.110 .. 0.030 | yes | 45/100 |
| pard | en | 100 | 0.050 | 0.060 | 0.010 | -0.020 .. 0.050 | yes | 44/100 |
| ar | es | 100 | 0.370 | 0.350 | -0.020 | -0.080 .. 0.040 | yes | 52/100 |
| ar | en | 100 | 0.130 | 0.140 | 0.010 | -0.040 .. 0.060 | yes | 39/100 |

## 5. Agreement: padded vs unpadded control vs bucketed

Pass: -. Wall time 2989.8 s.

n = 32 MGSM prompts (half es, half en; a subset of the quality items) at B = 32 (--quality-batch), each vs B = 1 (loop), tokens up to the first stop.

| decoder | batching | n | identical | share | median first diff | notes |
|---|---|---|---|---|---|---|
| pard | padded | 32 | 15 | 0.469 | 88 |  |
| pard | control | 32 | 13 | 0.406 | 71 | 25 batches, pool fill 596, copies 172 |
| pard | bucketed | 32 | 26 | 0.812 | 91.500 | mean realized B 1.28 |
| ar | padded | 32 | 17 | 0.531 | 64 |  |
| ar | control | 32 | 17 | 0.531 | 149 | 25 batches, pool fill 596, copies 172 |
| ar | bucketed | 32 | 26 | 0.812 | 39.000 | mean realized B 1.28 |

## 6. Saturation

Pass: -. Wall time 717.0 s.

padded batches at B = 32, max_new_tokens 512 on MGSM and 128 on FLORES+ (the FLORES specs' value). MGSM: mean exact match (flexible-extract); FLORES+: corpus chrF++.

| decoder | dataset | lang | max new tokens | n | metric | score | mean generated | share at max tokens | skipped |
|---|---|---|---|---|---|---|---|---|---|
| ar | mgsm | es | 512 | 50 | exact_match,flexible-extract | 0.360 | 235.480 | 0.020 | - |
| topk2 | mgsm | es | 512 | 50 | exact_match,flexible-extract | 0.440 | 249.160 | 0.040 | - |
| ar | mgsm | en | 512 | 50 | exact_match,flexible-extract | 0.080 | 306 | 0.000 | - |
| topk2 | mgsm | en | 512 | 50 | exact_match,flexible-extract | 0.060 | 283.960 | 0.020 | - |
| ar | mgsm11 | sw | 512 | 50 | exact_match,flexible-extract | 0.120 | 428.280 | 0.660 | - |
| topk2 | mgsm11 | sw | 512 | 50 | exact_match,flexible-extract | 0.100 | 366.560 | 0.380 | - |
| ar | flores | en-es | 128 | 50 | chrf++,corpus | 35.140 | 84.240 | 0.480 | - |
| topk2 | flores | en-es | 128 | 50 | chrf++,corpus | 33.810 | 98.700 | 0.680 | - |
| ar | flores | es-en | 128 | 50 | chrf++,corpus | 53.321 | 51.420 | 0.140 | - |
| topk2 | flores | es-en | 128 | 50 | chrf++,corpus | 54.926 | 59.540 | 0.140 | - |

## Proposal (awaiting Ciro's approval)

Batching mode: **padded**, B = 32, by the design's decision rule (padded only if the fp32 artificial-padding logit check passes AND padded identity >= the unpadded control's in both modes; otherwise length-bucketed).

- every condition for padding holds

This is a proposal; the specs change only after a human approves it.
