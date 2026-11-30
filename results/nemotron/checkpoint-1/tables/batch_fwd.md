# Batch forward passes per cell (checkpoint 1)

Source: `totals.batch.batch_fwd` in each sample's `result.json`. I read it with
`grep -h -o '"batch_index": [0-9]*, "slot": 0, "finished_rows": "keep", "batch_fwd": [0-9]*' -r runs/<run_id>/samples --include=result.json`,
which gives one line per batch (slot 0 of each batch). Each batch's value is counted once, never summed over its rows. Finished rows: `keep` in every cell.
The sums are my own hand arithmetic over the listed values (worker, not a tool), and no human has reviewed them.
A batch's forwards minus one row's `nfe_total` is a number of forwards the batch ran after that row had finished. It is not elapsed time. T2 does not tabulate these values.

Canonical padded batches of B = 32. MGSM: 400 samples = 12 batches of 32 plus 1 of 16. FLORES+: 1924 samples = 60 batches of 32 plus 1 of 4.

| benchmark | decoder | run_id | batches | batch_fwd per batch_index (0, 1, 2, ...) | min | max | sum (by hand) |
|---|---|---|---|---|---|---|---|
| mgsm | AR | nemo-a-mgsm-nemotron-labs-diffusion-3b-ar-ar-b32-s0 | 13 | 512, 512, 512, 512, 512, 467, 512, 360, 414, 439, 512, 512, 354 | 354 | 512 | 6130 |
| mgsm | L2R | nemo-a-mgsm-nemotron-labs-diffusion-3b-ptau1.0-b32-s0 | 13 | 513, 513, 513, 513, 473, 513, 513, 362, 399, 358, 494, 478, 361 | 358 | 513 | 6003 |
| mgsm | PARD t=0.9 | nemo-a-mgsm-nemotron-labs-diffusion-3b-ptau0.9-b32-s0 | 13 | 415, 396, 336, 370, 339, 316, 370, 236, 249, 252, 326, 312, 197 | 197 | 415 | 4114 |
| mgsm | k=4 | nemo-a-mgsm-nemotron-labs-diffusion-3b-k4-b32-s0 | 13 | 145, 145, 145, 145, 145, 144, 135, 145, 99, 145, 145, 135, 108 | 99 | 145 | 1781 |
| mgsm | k=2 | nemo-a-mgsm-nemotron-labs-diffusion-3b-k2-b32-s0 | 13 | 273, 273, 273, 273, 273, 245, 273, 254, 221, 271, 272, 254, 208 | 208 | 273 | 3363 |
| flores | AR | nemo-a-flores-nemotron-labs-diffusion-3b-ar-ar-b32-s0 | 61 | 128 for batches 0-59; 112 for batch 60 | 112 | 128 | 7792 |
| flores | L2R | nemo-a-flores-nemotron-labs-diffusion-3b-ptau1.0-b32-s0 | 61 | 129 for every batch 0-60 | 129 | 129 | 7869 |
| flores | PARD t=0.9 | nemo-a-flores-nemotron-labs-diffusion-3b-ptau0.9-b32-s0 | 61 | 119, 108, 109, 115, 114, 118, 109, 105, 105, 106, 111, 110, 109, 105, 116, 112, 111, 107, 118, 110, 116, 114, 110, 107, 113, 109, 116, 117, 122, 112, 121, 103, 116, 112, 113, 111, 111, 113, 105, 117, 112, 114, 103, 115, 107, 112, 111, 110, 112, 119, 113, 115, 119, 113, 119, 113, 114, 118, 117, 115, 108 | 103 | 122 | 6854 |
| flores | k=4 | nemo-a-flores-nemotron-labs-diffusion-3b-k4-b32-s0 | 61 | 37 for batches 0-59; 9 for batch 60 | 9 | 37 | 2229 |
| flores | k=2 | nemo-a-flores-nemotron-labs-diffusion-3b-k2-b32-s0 | 61 | 69 for every batch 0-60 | 69 | 69 | 4209 |
