# Batch forward passes per cell (checkpoint 2)

Source: `totals.batch.batch_fwd` in each sample's `result.json`. I read it with
`grep -h -o -r '"batch_index": [0-9]*, "slot": 0, "finished_rows": "keep", "batch_fwd": [0-9]*' runs/<run_id>/samples --include=result.json`.
This gives one line per batch (slot 0 of each batch). I count each batch's value once and never sum it over the batch's rows. Finished rows: `keep` in both cells.
I ordered the values by `batch_index` and summed them by hand (worker arithmetic, not a tool). No human has reviewed them.
A batch's forwards minus one row's `nfe_total` is a number of forwards the batch ran after that row had finished. It is not elapsed time. T2 does not tabulate these values.

Canonical padded batches, B = 32. mgsm11 (9 languages × 200 = 1800 samples) = 56 batches of 32 plus 1 of 8 (batch 56), as the job logs print. Each batch can hold items of several languages: I did not read the per-batch language mix.

| benchmark | decoder | run_id | batches | batch_fwd per batch_index (0, 1, 2, ...) | min | max | sum (by hand) |
|---|---|---|---|---|---|---|---|
| mgsm11 | AR | nemo-b-mgsm11-nemotron-labs-diffusion-3b-ar-ar-b32-s0 | 57 | 512 for every batch except batch 45 (412) | 412 | 512 | 29084 |
| mgsm11 | PARD t=0.9 | nemo-b-mgsm11-nemotron-labs-diffusion-3b-ptau0.9-b32-s0 | 57 | 475, 446, 413, 454, 414, 407, 414, 442, 414, 448, 441, 427, 423, 417, 416, 431, 400, 354, 369, 435, 370, 374, 417, 408, 417, 351, 408, 381, 389, 392, 429, 415, 369, 413, 423, 422, 345, 372, 398, 406, 408, 326, 393, 288, 315, 432, 336, 360, 326, 385, 330, 347, 378, 354, 285, 362, 275 | 275 | 475 | 22239 |
