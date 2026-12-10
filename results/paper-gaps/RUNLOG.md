# RUNLOG: paper gap GPU runs

Written by specs/paper_gaps/run_gpu.sh, not by a person.

- 2026-12-09T18:59:18Z gpu: NVIDIA L4, 580.196.07, 23034 MiB
- 2026-12-09T18:59:20Z launch: commit f8818513b3dba960f4b348f9880a80e272278482, dirty=0, free disk 97G
- 2026-12-09T18:59:20Z START gap-h2-mgsm plan

```
experiment gap-h2-mgsm  spec sha256 3c20d98847f9
dataset mgsm-cot-0shot-v1-main.jsonl: 400 items, sha256 bfc5338b694c
cell_id            done  s/sample  source      run_id
7b62fe0222d0     0/400       45.0  fallback    gap-h2-mgsm-fast-dllm-v2-7b-k2-b16-s0  batch=16
0d793a8c7ca8     0/400       90.0  fallback    gap-h2-mgsm-fast-dllm-v2-7b-ptau0.9-b16-s0  batch=16
cells 2, model loads 1, samples left 800, estimated 15.00 h [hypothesis: fallback constants are rough extrapolations]
note: a session --limit N on an hf-generate or batched cell with batch size B > 1 runs its first ceil(N / B) canonical batches, i.e. the longest prompts (mostly Spanish): not a stratified subset, so not a pilot
no problems
```

- 2026-12-09T18:59:29Z END gap-h2-mgsm plan exit=0
- 2026-12-09T18:59:29Z START gap-h2-mgsm run: uv run python scripts/bench.py run configs/experiments/gap-h2-mgsm.yaml --max-hours 1.0 --no-report
- 2026-12-09T19:37:12Z END gap-h2-mgsm run exit=0 elapsed=2263s

```
 400/400  gap-h2-mgsm-fast-dllm-v2-7b-k2-b16-s0  /home/cirov/dllm-planners/runs/gap-h2-mgsm-fast-dllm-v2-7b-k2-b16-s0
 400/400  gap-h2-mgsm-fast-dllm-v2-7b-ptau0.9-b16-s0  /home/cirov/dllm-planners/runs/gap-h2-mgsm-fast-dllm-v2-7b-ptau0.9-b16-s0
done 800/800 samples
```

- 2026-12-09T19:37:17Z gap-h2-mgsm: every sample done (done 800/800 samples)
- 2026-12-09T19:37:17Z START gap-h2-mgsm report: uv run python scripts/bench.py report configs/experiments/gap-h2-mgsm.yaml
- 2026-12-09T19:37:38Z END gap-h2-mgsm report exit=0 elapsed=21s
- 2026-12-09T19:37:38Z START gap-h2-mgsm bw-score: uv run python scripts/bench.py score configs/experiments/gap-h2-mgsm.yaml --metric broken_words@2 --taus 1.5,2.0
- 2026-12-09T19:38:43Z END gap-h2-mgsm bw-score exit=0 elapsed=65s
- 2026-12-09T19:38:43Z START gap-h2-mgsm bw-aggregate: uv run python scripts/bench.py aggregate configs/experiments/gap-h2-mgsm.yaml --metric broken_words@2
- 2026-12-09T19:38:55Z END gap-h2-mgsm bw-aggregate exit=0 elapsed=12s
- 2026-12-09T19:38:55Z START gap-h2-mgsm rows: uv run python scripts/bench.py rows configs/experiments/gap-h2-mgsm.yaml
- 2026-12-09T19:39:38Z END gap-h2-mgsm rows exit=0 elapsed=43s
- 2026-12-09T19:39:38Z START gap-h3-ftes-rep plan

```
experiment gap-h3-ftes-rep  spec sha256 9133daddd9dc
dataset mgsm-cot-0shot-v1-main.jsonl: 200 items, sha256 bfc5338b694c, langs es
cell_id            done  s/sample  source      run_id
335791aa0556     0/200        2.2  fallback    gap-h3-ftes-rep-nemotron-labs-diffusion-3b-ptau0.9-b32-s0  batch=32
6b6a1168690b     0/200        2.2  fallback    gap-h3-ftes-rep-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b32-s0  batch=32
e7ceab68a4b8     0/200        2.2  fallback    gap-h3-ftes-rep-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b32-s0  batch=32
cells 3, model loads 3, samples left 600, estimated 0.37 h [hypothesis: fallback constants are rough extrapolations]
note: a session --limit N on an hf-generate or batched cell with batch size B > 1 runs its first ceil(N / B) canonical batches, i.e. the longest prompts (mostly Spanish): not a stratified subset, so not a pilot
no problems
```

- 2026-12-09T19:39:44Z END gap-h3-ftes-rep plan exit=0
- 2026-12-09T19:39:44Z START gap-h3-ftes-rep run: uv run python scripts/bench.py run configs/experiments/gap-h3-ftes-rep.yaml --max-hours 0.8 --no-report
- 2026-12-09T20:07:18Z END gap-h3-ftes-rep run exit=0 elapsed=1654s

```
 200/200  gap-h3-ftes-rep-nemotron-labs-diffusion-3b-ptau0.9-b32-s0  /home/cirov/dllm-planners/runs/gap-h3-ftes-rep-nemotron-labs-diffusion-3b-ptau0.9-b32-s0
 200/200  gap-h3-ftes-rep-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b32-s0  /home/cirov/dllm-planners/runs/gap-h3-ftes-rep-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b32-s0
 200/200  gap-h3-ftes-rep-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b32-s0  /home/cirov/dllm-planners/runs/gap-h3-ftes-rep-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b32-s0
done 600/600 samples
```

- 2026-12-09T20:07:25Z gap-h3-ftes-rep: every sample done (done 600/600 samples)
- 2026-12-09T20:07:25Z START gap-h3-ftes-rep report: uv run python scripts/bench.py report configs/experiments/gap-h3-ftes-rep.yaml
- 2026-12-09T20:07:40Z END gap-h3-ftes-rep report exit=0 elapsed=15s
- 2026-12-09T20:07:40Z START gap-h3-ftes-rep bw-score: uv run python scripts/bench.py score configs/experiments/gap-h3-ftes-rep.yaml --metric broken_words@2 --taus 1.5,2.0
- 2026-12-09T20:08:34Z END gap-h3-ftes-rep bw-score exit=0 elapsed=54s
- 2026-12-09T20:08:34Z START gap-h3-ftes-rep bw-aggregate: uv run python scripts/bench.py aggregate configs/experiments/gap-h3-ftes-rep.yaml --metric broken_words@2
- 2026-12-09T20:08:43Z END gap-h3-ftes-rep bw-aggregate exit=0 elapsed=9s
- 2026-12-09T20:08:43Z START gap-h3-ftes-rep rows: uv run python scripts/bench.py rows configs/experiments/gap-h3-ftes-rep.yaml
- 2026-12-09T20:09:14Z END gap-h3-ftes-rep rows exit=0 elapsed=31s
- 2026-12-09T20:09:14Z START ft-es-c3-tau plan

```
experiment ft-es-c3-tau  spec sha256 813d37f19da1
dataset mgsm-cot-0shot-v1-main.jsonl: 200 items, sha256 bfc5338b694c, langs es
cell_id            done  s/sample  source      run_id
c5df1850e99e     0/200        2.2  fallback    ft-es-c3-tau-nemotron-labs-diffusion-3b-ptau0.7-b32-s0  batch=32
28d4a36fc9f5     0/200        2.2  fallback    ft-es-c3-tau-nemotron-labs-diffusion-3b-ptau0.8-b32-s0  batch=32
11ce24a24ab0     0/200        2.2  fallback    ft-es-c3-tau-nemotron-labs-diffusion-3b-ptau0.95-b32-s0  batch=32
323e7b55acd9     0/200        2.2  fallback    ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m1-ptau0.7-b32-s0  batch=32
20927faf49ab     0/200        2.2  fallback    ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m1-ptau0.8-b32-s0  batch=32
c740b96ddbfa     0/200        2.2  fallback    ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m1-ptau0.95-b32-s0  batch=32
563e43722ff1     0/200        2.2  fallback    ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m2-ptau0.7-b32-s0  batch=32
e9d4fa5033dd     0/200        2.2  fallback    ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m2-ptau0.8-b32-s0  batch=32
8e4f05917003     0/200        2.2  fallback    ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m2-ptau0.95-b32-s0  batch=32
c4e33018d449     0/200        2.2  fallback    ft-es-c3-tau-nemotron-labs-diffusion-3b-ptau0.6-b32-s0  batch=32
15d4ce7b772b     0/200        2.2  fallback    ft-es-c3-tau-nemotron-labs-diffusion-3b-ptau0.55-b32-s0  batch=32
cells 11, model loads 3, samples left 2200, estimated 1.36 h [hypothesis: fallback constants are rough extrapolations]
note: a session --limit N on an hf-generate or batched cell with batch size B > 1 runs its first ceil(N / B) canonical batches, i.e. the longest prompts (mostly Spanish): not a stratified subset, so not a pilot
no problems
```

- 2026-12-09T20:09:23Z END ft-es-c3-tau plan exit=0
- 2026-12-09T20:09:23Z START ft-es-c3-tau run: uv run python scripts/bench.py run configs/experiments/ft-es-c3-tau.yaml --max-hours 3.0 --no-report
- 2026-12-09T21:35:29Z END ft-es-c3-tau run exit=0 elapsed=5166s

```
 200/200  ft-es-c3-tau-nemotron-labs-diffusion-3b-ptau0.7-b32-s0  /home/cirov/dllm-planners/runs/ft-es-c3-tau-nemotron-labs-diffusion-3b-ptau0.7-b32-s0
 200/200  ft-es-c3-tau-nemotron-labs-diffusion-3b-ptau0.8-b32-s0  /home/cirov/dllm-planners/runs/ft-es-c3-tau-nemotron-labs-diffusion-3b-ptau0.8-b32-s0
 200/200  ft-es-c3-tau-nemotron-labs-diffusion-3b-ptau0.95-b32-s0  /home/cirov/dllm-planners/runs/ft-es-c3-tau-nemotron-labs-diffusion-3b-ptau0.95-b32-s0
 200/200  ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m1-ptau0.7-b32-s0  /home/cirov/dllm-planners/runs/ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m1-ptau0.7-b32-s0
 200/200  ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m1-ptau0.8-b32-s0  /home/cirov/dllm-planners/runs/ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m1-ptau0.8-b32-s0
 200/200  ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m1-ptau0.95-b32-s0  /home/cirov/dllm-planners/runs/ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m1-ptau0.95-b32-s0
 200/200  ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m2-ptau0.7-b32-s0  /home/cirov/dllm-planners/runs/ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m2-ptau0.7-b32-s0
 200/200  ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m2-ptau0.8-b32-s0  /home/cirov/dllm-planners/runs/ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m2-ptau0.8-b32-s0
 200/200  ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m2-ptau0.95-b32-s0  /home/cirov/dllm-planners/runs/ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m2-ptau0.95-b32-s0
 200/200  ft-es-c3-tau-nemotron-labs-diffusion-3b-ptau0.6-b32-s0  /home/cirov/dllm-planners/runs/ft-es-c3-tau-nemotron-labs-diffusion-3b-ptau0.6-b32-s0
 200/200  ft-es-c3-tau-nemotron-labs-diffusion-3b-ptau0.55-b32-s0  /home/cirov/dllm-planners/runs/ft-es-c3-tau-nemotron-labs-diffusion-3b-ptau0.55-b32-s0
done 2200/2200 samples
```

- 2026-12-09T21:35:42Z ft-es-c3-tau: every sample done (done 2200/2200 samples)
- 2026-12-09T21:35:42Z START ft-es-c3-tau report: uv run python scripts/bench.py report configs/experiments/ft-es-c3-tau.yaml
- 2026-12-09T21:36:26Z END ft-es-c3-tau report exit=0 elapsed=44s
- 2026-12-09T21:36:26Z START ft-es-c3-tau bw-score: uv run python scripts/bench.py score configs/experiments/ft-es-c3-tau.yaml --metric broken_words@2 --taus 1.5,2.0
- 2026-12-09T21:37:35Z END ft-es-c3-tau bw-score exit=0 elapsed=69s
- 2026-12-09T21:37:35Z START ft-es-c3-tau bw-aggregate: uv run python scripts/bench.py aggregate configs/experiments/ft-es-c3-tau.yaml --metric broken_words@2
- 2026-12-09T21:37:58Z END ft-es-c3-tau bw-aggregate exit=0 elapsed=23s
- 2026-12-09T21:37:58Z START ft-es-c3-tau rows: uv run python scripts/bench.py rows configs/experiments/ft-es-c3-tau.yaml
- 2026-12-09T21:39:08Z END ft-es-c3-tau rows exit=0 elapsed=70s
- 2026-12-09T21:39:08Z START gap-h4-nemo-mgsm5 plan

```
experiment gap-h4-nemo-mgsm5  spec sha256 f5115b2d769c
dataset mgsm11-cot-0shot-v1-main.jsonl: 1000 items, sha256 da836a43f038, langs es,en,de,fr,ru
cell_id            done  s/sample  source      run_id
e8b4e8ec59bd     0/1000       2.2  fallback    gap-h4-nemo-mgsm5-nemotron-labs-diffusion-3b-k1-b32-s0  batch=32
f72ddee1184b     0/1000       0.6  fallback    gap-h4-nemo-mgsm5-nemotron-labs-diffusion-3b-k4-b32-s0  batch=32
cells 2, model loads 1, samples left 2000, estimated 0.77 h [hypothesis: fallback constants are rough extrapolations]
note: a session --limit N on an hf-generate or batched cell with batch size B > 1 runs its first ceil(N / B) canonical batches, i.e. the longest prompts (mostly Spanish): not a stratified subset, so not a pilot
no problems
```

- 2026-12-09T21:39:17Z END gap-h4-nemo-mgsm5 plan exit=0
- 2026-12-09T21:39:17Z START gap-h4-nemo-mgsm5 run: uv run python scripts/bench.py run configs/experiments/gap-h4-nemo-mgsm5.yaml --max-hours 2.5 --no-report
- 2026-12-09T23:04:51Z END gap-h4-nemo-mgsm5 run exit=0 elapsed=5134s

```
1000/1000 gap-h4-nemo-mgsm5-nemotron-labs-diffusion-3b-k1-b32-s0  /home/cirov/dllm-planners/runs/gap-h4-nemo-mgsm5-nemotron-labs-diffusion-3b-k1-b32-s0
1000/1000 gap-h4-nemo-mgsm5-nemotron-labs-diffusion-3b-k4-b32-s0  /home/cirov/dllm-planners/runs/gap-h4-nemo-mgsm5-nemotron-labs-diffusion-3b-k4-b32-s0
done 2000/2000 samples
```

- 2026-12-09T23:05:03Z gap-h4-nemo-mgsm5: every sample done (done 2000/2000 samples)
- 2026-12-09T23:05:03Z START gap-h4-nemo-mgsm5 report: uv run python scripts/bench.py report configs/experiments/gap-h4-nemo-mgsm5.yaml
- 2026-12-09T23:05:45Z END gap-h4-nemo-mgsm5 report exit=0 elapsed=42s
- 2026-12-09T23:05:45Z START gap-h4-nemo-mgsm5 bw-score: uv run python scripts/bench.py score configs/experiments/gap-h4-nemo-mgsm5.yaml --metric broken_words@2 --taus 1.5,2.0
- 2026-12-09T23:07:39Z END gap-h4-nemo-mgsm5 bw-score exit=0 elapsed=114s
- 2026-12-09T23:07:39Z START gap-h4-nemo-mgsm5 bw-aggregate: uv run python scripts/bench.py aggregate configs/experiments/gap-h4-nemo-mgsm5.yaml --metric broken_words@2
- 2026-12-09T23:08:01Z END gap-h4-nemo-mgsm5 bw-aggregate exit=0 elapsed=22s
- 2026-12-09T23:08:01Z START gap-h4-nemo-mgsm5 rows: uv run python scripts/bench.py rows configs/experiments/gap-h4-nemo-mgsm5.yaml
- 2026-12-09T23:09:32Z END gap-h4-nemo-mgsm5 rows exit=0 elapsed=91s
- 2026-12-09T23:09:32Z START gap-h4-v2-mgsm5 plan

```
experiment gap-h4-v2-mgsm5  spec sha256 f8f23f130790
dataset mgsm11-cot-0shot-v1-main.jsonl: 1000 items, sha256 da836a43f038, langs es,en,de,fr,ru
cell_id            done  s/sample  source      run_id
0685f7069cb7     0/1000      90.0  fallback    gap-h4-v2-mgsm5-fast-dllm-v2-7b-k1-b16-s0  batch=16
c5662021848f     0/1000      22.5  fallback    gap-h4-v2-mgsm5-fast-dllm-v2-7b-k4-b16-s0  batch=16
cells 2, model loads 1, samples left 2000, estimated 31.25 h [hypothesis: fallback constants are rough extrapolations]
note: a session --limit N on an hf-generate or batched cell with batch size B > 1 runs its first ceil(N / B) canonical batches, i.e. the longest prompts (mostly Spanish): not a stratified subset, so not a pilot
no problems
```

- 2026-12-09T23:09:44Z END gap-h4-v2-mgsm5 plan exit=0
- 2026-12-09T23:09:44Z START gap-h4-v2-mgsm5 run: uv run python scripts/bench.py run configs/experiments/gap-h4-v2-mgsm5.yaml --max-hours 3.0 --no-report
- 2026-12-10T01:00:52Z END gap-h4-v2-mgsm5 run exit=0 elapsed=6668s

```
1000/1000 gap-h4-v2-mgsm5-fast-dllm-v2-7b-k1-b16-s0  /home/cirov/dllm-planners/runs/gap-h4-v2-mgsm5-fast-dllm-v2-7b-k1-b16-s0
1000/1000 gap-h4-v2-mgsm5-fast-dllm-v2-7b-k4-b16-s0  /home/cirov/dllm-planners/runs/gap-h4-v2-mgsm5-fast-dllm-v2-7b-k4-b16-s0
done 2000/2000 samples
```

- 2026-12-10T01:01:08Z gap-h4-v2-mgsm5: every sample done (done 2000/2000 samples)
- 2026-12-10T01:01:08Z START gap-h4-v2-mgsm5 report: uv run python scripts/bench.py report configs/experiments/gap-h4-v2-mgsm5.yaml
- 2026-12-10T01:01:56Z END gap-h4-v2-mgsm5 report exit=0 elapsed=48s
- 2026-12-10T01:01:56Z START gap-h4-v2-mgsm5 bw-score: uv run python scripts/bench.py score configs/experiments/gap-h4-v2-mgsm5.yaml --metric broken_words@2 --taus 1.5,2.0
- 2026-12-10T01:03:59Z END gap-h4-v2-mgsm5 bw-score exit=0 elapsed=123s
- 2026-12-10T01:03:59Z START gap-h4-v2-mgsm5 bw-aggregate: uv run python scripts/bench.py aggregate configs/experiments/gap-h4-v2-mgsm5.yaml --metric broken_words@2
- 2026-12-10T01:04:22Z END gap-h4-v2-mgsm5 bw-aggregate exit=0 elapsed=23s
- 2026-12-10T01:04:22Z START gap-h4-v2-mgsm5 rows: uv run python scripts/bench.py rows configs/experiments/gap-h4-v2-mgsm5.yaml
- 2026-12-10T01:05:34Z END gap-h4-v2-mgsm5 rows exit=0 elapsed=72s
- 2026-12-10T01:05:34Z GPU_DONE: every spec ran and was reported
- 2026-12-10T01:05:34Z not stopping the VM: GPU state is 'busy'
