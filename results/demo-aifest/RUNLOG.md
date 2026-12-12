# RUNLOG: paper gap GPU runs

Written by specs/paper_gaps/run_gpu.sh, not by a person.

- 2026-12-12T02:58:34Z gpu: NVIDIA L4, 580.196.07, 23034 MiB
- 2026-12-12T02:58:34Z launch: commit ffaa350eaeccd74b01607ec22b370effe26ce507, dirty=0, free disk 92G
- 2026-12-12T02:58:34Z START demo-aifest-es plan

```
experiment demo-aifest-es  spec sha256 ca3fef8db85d
dataset es-handwritten-v1.jsonl: 50 items, sha256 8bb3a54b412b
cell_id            done  s/sample  source      run_id
70ce136a05f8     0/50         2.2  fallback    demo-aifest-es-nemotron-labs-diffusion-3b-ptau0.9-b1-s0  batch=1
8d5bf9095117     0/50         2.2  fallback    demo-aifest-es-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b1-s0  batch=1
0f3c8f0b0884     0/50         2.2  fallback    demo-aifest-es-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b1-s0  batch=1
79f24477e707     0/50         0.6  fallback    demo-aifest-es-nemotron-labs-diffusion-3b-k4-b1-s0  batch=1
040b61d0ae76     0/50         0.6  fallback    demo-aifest-es-nemotron-labs-diffusion-3b-ft-m2-k4-b1-s0  batch=1
b76e1e54c5bc     0/50         0.6  fallback    demo-aifest-es-nemotron-labs-diffusion-3b-ft-m1-k4-b1-s0  batch=1
2427399577b3     0/50         2.0  fallback    demo-aifest-es-nemotron-labs-diffusion-3b-ar-ar-b1-s0  batch=1
cells 7, model loads 4, samples left 350, estimated 0.14 h [hypothesis: fallback constants are rough extrapolations]
no problems
```

- 2026-12-12T02:58:52Z END demo-aifest-es plan exit=0
- 2026-12-12T02:58:52Z START demo-aifest-es run: uv run python scripts/bench.py run configs/experiments/demo-aifest-es.yaml --max-hours 1.5 --no-report
- 2026-12-12T03:18:31Z gpu: NVIDIA L4, 580.196.07, 23034 MiB
- 2026-12-12T03:18:31Z launch: commit ffaa350eaeccd74b01607ec22b370effe26ce507, dirty=0, free disk 92G
- 2026-12-12T03:18:31Z START demo-aifest-es plan

```
experiment demo-aifest-es  spec sha256 ca3fef8db85d
dataset es-handwritten-v1.jsonl: 50 items, sha256 8bb3a54b412b
cell_id            done  s/sample  source      run_id
70ce136a05f8    34/50        13.8  measured    demo-aifest-es-nemotron-labs-diffusion-3b-ptau0.9-b1-s0  batch=1
8d5bf9095117     0/50         2.2  fallback    demo-aifest-es-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b1-s0  batch=1
0f3c8f0b0884     0/50         2.2  fallback    demo-aifest-es-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b1-s0  batch=1
79f24477e707     0/50         0.6  fallback    demo-aifest-es-nemotron-labs-diffusion-3b-k4-b1-s0  batch=1
040b61d0ae76     0/50         0.6  fallback    demo-aifest-es-nemotron-labs-diffusion-3b-ft-m2-k4-b1-s0  batch=1
b76e1e54c5bc     0/50         0.6  fallback    demo-aifest-es-nemotron-labs-diffusion-3b-ft-m1-k4-b1-s0  batch=1
2427399577b3     0/50         2.0  fallback    demo-aifest-es-nemotron-labs-diffusion-3b-ar-ar-b1-s0  batch=1
cells 7, model loads 4, samples left 316, estimated 0.17 h [hypothesis: fallback constants are rough extrapolations]
no problems
```

- 2026-12-12T03:18:53Z END demo-aifest-es plan exit=0
- 2026-12-12T03:18:53Z START demo-aifest-es run: uv run python scripts/bench.py run configs/experiments/demo-aifest-es.yaml --max-hours 1.5 --no-report
- 2026-12-12T04:36:44Z END demo-aifest-es run exit=0 elapsed=4671s

```
  50/50   demo-aifest-es-nemotron-labs-diffusion-3b-ptau0.9-b1-s0  /home/cirov/dllm-planners/runs/demo-aifest-es-nemotron-labs-diffusion-3b-ptau0.9-b1-s0
  50/50   demo-aifest-es-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b1-s0  /home/cirov/dllm-planners/runs/demo-aifest-es-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b1-s0
  50/50   demo-aifest-es-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b1-s0  /home/cirov/dllm-planners/runs/demo-aifest-es-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b1-s0
  50/50   demo-aifest-es-nemotron-labs-diffusion-3b-k4-b1-s0  /home/cirov/dllm-planners/runs/demo-aifest-es-nemotron-labs-diffusion-3b-k4-b1-s0
  50/50   demo-aifest-es-nemotron-labs-diffusion-3b-ft-m2-k4-b1-s0  /home/cirov/dllm-planners/runs/demo-aifest-es-nemotron-labs-diffusion-3b-ft-m2-k4-b1-s0
  50/50   demo-aifest-es-nemotron-labs-diffusion-3b-ft-m1-k4-b1-s0  /home/cirov/dllm-planners/runs/demo-aifest-es-nemotron-labs-diffusion-3b-ft-m1-k4-b1-s0
  50/50   demo-aifest-es-nemotron-labs-diffusion-3b-ar-ar-b1-s0  /home/cirov/dllm-planners/runs/demo-aifest-es-nemotron-labs-diffusion-3b-ar-ar-b1-s0
done 350/350 samples
```

- 2026-12-12T04:37:03Z demo-aifest-es: every sample done (done 350/350 samples)
- 2026-12-12T04:37:03Z START demo-aifest-es report: uv run python scripts/bench.py report configs/experiments/demo-aifest-es.yaml
- 2026-12-12T04:37:26Z END demo-aifest-es report exit=0 elapsed=23s
- 2026-12-12T04:37:26Z START demo-aifest-es bw-score: uv run python scripts/bench.py score configs/experiments/demo-aifest-es.yaml --metric broken_words@2 --taus 1.5,2.0
- 2026-12-12T04:38:34Z END demo-aifest-es bw-score exit=0 elapsed=68s
- 2026-12-12T04:38:34Z START demo-aifest-es bw-aggregate: uv run python scripts/bench.py aggregate configs/experiments/demo-aifest-es.yaml --metric broken_words@2
- 2026-12-12T04:38:44Z END demo-aifest-es bw-aggregate exit=0 elapsed=10s
- 2026-12-12T04:38:44Z START demo-aifest-es rows: uv run python scripts/bench.py rows configs/experiments/demo-aifest-es.yaml
- 2026-12-12T04:38:48Z END demo-aifest-es rows exit=1 elapsed=4s
- 2026-12-12T04:38:48Z STOP: demo-aifest-es: rows failed
