#!/usr/bin/env bash
# Probe (Ciro, 2026-12-03): regenerate the pilot's capped answers with max_new_tokens 960, filter
# them, then a 4-update M1 training smoke on the long examples. tmux session ftes-probe.
set -u
cd ~/dllm-ft-es
export PYTHONWARNINGS=ignore::FutureWarning
PY=.venv/bin/python
L=~/ftes-logs
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L/chain.log"; }
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 10 >> "$L/nvsmi-probe.log" 2>&1 &
NVSMI=$!
trap 'kill $NVSMI 2>/dev/null' EXIT
say "chain start probe 960"

# 1. the capped pilot items, as a prompt file (same rows, same ids)
$PY - <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from dllm_planners.data.io import read_dataset
from dllm_planners.metrics.lid import get_identifier
from dllm_planners.training import filter as F
run = Path("runs/ft-es-gen-pilot-nemotron-labs-diffusion-3b-ar-ar-b32-s0")
src = Path("datasets/ft-es/prompts-pilot-v1.jsonl")
items, _ = read_dataset(src)
res = F.filter_run(run, items, identifier=get_identifier())
capped = {d.id for d in res.rejected if d.reason == "capped"}
out = Path("datasets/ft-es/probe960/prompts-capped-pilot-v1.jsonl")
out.parent.mkdir(parents=True, exist_ok=True)
n = 0
with src.open(encoding="utf-8") as fh, out.open("w", encoding="utf-8", newline="\n") as w:
    for line in fh:
        if line.strip() and json.loads(line)["id"] in capped:
            w.write(line if line.endswith("\n") else line + "\n"); n += 1
print("probe prompts:", n, "of capped", len(capped))
EOF
cat > configs/experiments/ft-es-probe-960.yaml <<'EOF'
# Probe, not committed as a spec: the pilot's capped answers again with max_new_tokens 960
# (prompt + answer within the trainer's max_len 1024). Same settings as ft-es-gen-pilot.yaml otherwise.
name: ft-es-probe-960
description: Probe of the generation cap, pilot capped prompts, AR mode of Nemotron-Labs-Diffusion-3B, greedy, 960 tokens, batched B=32 padded.
dataset: datasets/ft-es/probe960/prompts-capped-pilot-v1.jsonl
max_new_tokens: 960
seeds: [0]
cells:
  - model: nemotron-labs-diffusion-3b-ar
    rate: {kind: autoregressive, engine: batched, batch: [32]}
EOF
$PY scripts/bench.py plan configs/experiments/ft-es-probe-960.yaml > "$L/probe-plan.log" 2>&1 || { say "STOP: probe plan failed"; exit 1; }

# 2. generation at 960
say "probe gen start"
$PY scripts/bench.py run configs/experiments/ft-es-probe-960.yaml --no-report > "$L/probe-gen.log" 2>&1
rc=$?
say "probe gen exit=$rc"
[ $rc -eq 0 ] || { say "STOP: probe gen failed"; exit 2; }

# 3. filter
RUN=runs/ft-es-probe-960-nemotron-labs-diffusion-3b-ar-ar-b32-s0
$PY scripts/ft_data.py filter --run "$RUN" --dataset datasets/ft-es/probe960/prompts-capped-pilot-v1.jsonl \
  --out-dir datasets/ft-es/probe960 --tag probe960 > "$L/probe-filter.log" 2>&1
say "probe filter exit=$? train=$(wc -l < datasets/ft-es/probe960/train-probe960.jsonl) val=$(wc -l < datasets/ft-es/probe960/val-probe960.jsonl)"

# 4. training smoke on the long examples only (worst case), M1, micro-batch 4 then 2 on OOM
for mb in 4 2 1; do
  out=artifacts/ft-es/probe960-m1-mb$mb
  say "probe train mb=$mb start"
  $PY scripts/ft_train.py --arm m1 --data datasets/ft-es/probe960/train-probe960.jsonl \
    --val-data datasets/ft-es/val-pilot-v1.jsonl --out "$out" --max-steps 4 --micro-batch $mb \
    > "$L/probe-train-mb$mb.out" 2> "$L/probe-train-mb$mb.err"
  rc=$?
  say "probe train mb=$mb exit=$rc"
  [ $rc -eq 0 ] && break
  grep -q -e 'OutOfMemoryError' -e 'CUDA out of memory' "$L/probe-train-mb$mb.err" || { say "STOP: probe train failed (not OOM)"; exit 3; }
done
say "DONE: probe 960"
