# Table 43 (memory part): global batch and peak memory

global batch: 16 (both fit at batch 16 and reached the 1280 cap) [measured peaks; the choice is the spec rule]
measured batches: 16

| side | status | model | batch | OOM | reached cap | peak allocated GiB | peak reserved GiB | GPU |
|---|---|---|---|---|---|---|---|---|
| dllm | measured | fast-dllm-v2-7b | 16 | no | yes | 16.51 | 21.75 | NVIDIA L4 |
| ar | measured | qwen2.5-7b-instruct-ar | 16 | no | yes | 16.23 | 17.04 | NVIDIA L4 |

prompts: batch 16: 16 ids; max_new_tokens 1280
