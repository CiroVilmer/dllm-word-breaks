"""Denoise-forward microbenchmark of the ft-es LoRA implementations on real PARD decode states
(phase 1 of vault/10-research/investigations/2026-12-05-ft-es-speed-plan.md): which implementation
is fastest per batch size and when active-row compaction pays. GPU: human-run on the L4, ask
first. Recommended allocator setting (recorded in the manifest):

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python scripts/fwd_bench.py \
        --spec configs/experiments/ft-es-c1-mgsm-es.yaml \
        --model nemotron-labs-diffusion-3b-ft-m2 --base-model nemotron-labs-diffusion-3b \
        --impls peft-fp32,peft-bf16,fused-bf16,merged-bf16 --batch-sizes 1,2,4,8,16,32 \
        --ctx 150,450 --warmup 10 --repeats 50 --rounds 2 --fidelity-every 4 --fidelity-max 40 \
        --out results/ft-es/speed/fwd-bench [--profile] [--batch-index 0] [--device cuda] \
        [--reference-run runs/ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b32-s0]

One reference decode (M2, peft-fp32, decode_rows all, finished_rows keep, the cell's PARD at its
tau, seeds and conf_scale) of the `--batch-index`-th frozen Spanish batch of the spec's batched
`--model` cell, with an observer that (a) at sampled denoise forwards (spread over the blocks)
compares every `--impls` implementation's PARD decisions and logits with peft-fp32, each row fed
alone on the batch's own cache and padding with the row in the batch (`row-alone-same-cache`, not
the B = 1 decode drift), and the compacted forward with the full one; (b) snapshots the forward
inputs at the first block whose cache length reaches each `--ctx`. Then every snapshot is replayed
and timed per implementation, batch size B and policy (`full`, contiguous `slice`, `compact` on a
non-contiguous subset of B rows without row 0, `subset` = the same rows preselected outside the
timer so `compact` minus `subset` is the selection cost, `compact-active`), all with a device sync
before each forward, in `--rounds` rounds (second round in reverse impl order) with GPU clock,
power, temperature and throttle reasons per block; then the base model is loaded alone and timed
on the same snapshots (M0). Outputs in `--out`, written as the run advances (manifest.json has
"complete": false until the end): timing.csv, decisions.csv, decisions_summary.csv,
compaction.csv, compaction_summary.csv, profile_<name>.txt (with --profile), manifest.json.
`--reference-run` compares the reference decode's outputs with a stored run's. Refuses to run
without CUDA unless `--device cpu`. Code and file contents: `dllm_planners.analysis.fwd_bench`.
"""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # must run before huggingface_hub reads HF_HOME / HF_TOKEN

from dllm_planners.analysis.fwd_bench import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
