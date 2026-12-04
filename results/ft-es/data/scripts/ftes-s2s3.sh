#!/usr/bin/env bash
# ft-es S2 + S3 chain on fs-l4 (run as franco in tmux session ftes). Ciro approved on 2026-12-04:
# full generation -> filter -> audit export -> M1 -> M2 -> shutdown, training before the audit is
# labelled (protocol deviation, recorded in the vault). Stops at the first anomaly.
# Control files in ~/ftes-logs: HOLD stops before the next training arm; GO-X4 runs the X4 GPU
# test after M2; NO-SHUTDOWN keeps the VM up at the end.
set -u
cd /home/franco/dllm-ft-es || exit 1
export PYTHONWARNINGS=ignore::FutureWarning
PY=.venv/bin/python
L=/home/franco/ftes-logs
RUN=runs/ft-es-gen-nemotron-labs-diffusion-3b-ar-ar-b32-s0
DS=datasets/ft-es/prompts-v1.jsonl
TRAIN=datasets/ft-es/train-v1.jsonl
VAL=datasets/ft-es/val-v1.jsonl
LR=5e-5
MB=4
MIN_TRAIN=5000
MIN_VAL=200
START=${START:-gen}
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L/s2s3-chain.log"; }
summary_field() { tail -1 "$1" | $PY -c "import json,sys; print(json.load(sys.stdin).get('$2'))" 2>/dev/null; }
finish() {
  kill "$NVSMI" 2>/dev/null
  if [ -e "$L/NO-SHUTDOWN" ]; then say "NO-SHUTDOWN present: VM stays up"; exit "$1"; fi
  say "shutting the VM down (exit $1)"; sudo -n shutdown -h +2; exit "$1"
}

nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 30 >> "$L/nvsmi-s2s3.log" 2>&1 &
NVSMI=$!
say "chain start $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) dirty_lines=$(git status --porcelain --untracked-files=no | wc -l) start=$START"

# ---- S2.1 full generation (GPU)
if [ "$START" = gen ]; then
  say "gen start"
  $PY scripts/bench.py run configs/experiments/ft-es-gen.yaml --no-report > "$L/gen.out" 2> "$L/gen.err"
  rc=$?
  say "gen exit=$rc ($(tail -1 "$L/gen.out"))"
  [ $rc -ne 0 ] && { say "STOP: generation failed"; finish 1; }
  $PY scripts/bench.py status configs/experiments/ft-es-gen.yaml > "$L/gen-status.txt" 2>&1
  say "gen status: $(tail -2 "$L/gen-status.txt" | tr '\n' ' ')"
  START=filter
fi

# ---- S2.2 filter (CPU)
if [ "$START" = filter ]; then
  say "filter start"
  $PY scripts/ft_data.py filter --run "$RUN" --dataset "$DS" --tag v1 > "$L/filter-v1.txt" 2>&1 \
    || { say "STOP: filter failed"; finish 1; }
  START=audit
fi
n_train=$(wc -l < "$TRAIN"); n_val=$(wc -l < "$VAL")
say "filter train=$n_train val=$n_val"
if [ "$n_train" -lt $MIN_TRAIN ] || [ "$n_val" -lt $MIN_VAL ]; then
  say "STOP: train < $MIN_TRAIN or val < $MIN_VAL (projected ~7300 / ~390): no training"; finish 2
fi

# ---- S2.3 audit export (CPU), 50 kept + 50 wrong_answer, seed 0
if [ "$START" = audit ]; then
  say "audit export start"
  $PY scripts/ft_data.py audit --run "$RUN" --dataset "$DS" --out-dir datasets/ft-es/audit-v1 \
    --key-dir datasets/ft-es/audit-v1-key --n 50 --seed 0 > "$L/audit-v1.txt" 2>&1 \
    || say "WARNING: audit export failed (training goes on; export it by hand)"
  START=m1
fi

# ---- data freeze record (the files training reads)
say "freeze train-v1 sha256 $(sha256sum "$TRAIN" | cut -d' ' -f1) val-v1 sha256 $(sha256sum "$VAL" | cut -d' ' -f1)"

# ---- S3 training, M1 then M2 (GPU); horizon = ceil(3 * n_train / 32)
train_arm() {
  local arm=$1 out=artifacts/ft-es/$1 rc extra=""
  [ -e "$out/state/LATEST" ] && extra="--resume"
  for attempt in 1 2; do
    if [ -e "$L/HOLD" ]; then say "HOLD present: stopping before $arm"; finish 0; fi
    say "train $arm start attempt=$attempt $extra"
    $PY scripts/ft_train.py --arm "$arm" --data "$TRAIN" --out "$out" --lr $LR --micro-batch $MB \
      $extra >> "$L/train-$arm.out" 2>> "$L/train-$arm.err"
    rc=$?
    say "train $arm exit=$rc diverged=$(summary_field "$L/train-$arm.out" diverged) $(tail -c 600 "$L/train-$arm.out" | tail -1 | cut -c1-400)"
    [ $rc -eq 0 ] && break
    [ $rc -eq 4 ] && { say "STOP: nonfinite loss or gradient in $arm"; finish 4; }
    [ $rc -eq 3 ] && { extra="--resume"; continue; }
    say "STOP: $arm failed with exit $rc"; finish 5
  done
  [ $rc -ne 0 ] && { say "STOP: $arm still not finished after a resume"; finish 3; }
  for c in "$out"/ckpt-p*; do
    say "fingerprint $c $($PY -c "import sys; from dllm_planners.models.nemotron_lora import adapter_fingerprint as f; print(f(sys.argv[1]))" "$c" 2>&1)"
  done
}
if [ "$START" = m1 ]; then train_arm m1; START=m2; fi
if [ "$START" = m2 ]; then train_arm m2; START=x4; fi

# ---- optional: X4 GPU acceptance (random adapter), only with GO-X4
if [ "$START" = x4 ] && [ -e "$L/GO-X4" ]; then
  say "x4 gpu test start"
  FT_RECORD="$L/s2s3-adapter-acceptance.json" $PY -m pytest -m gpu -p no:cacheprovider -v -s \
    tests/gpu/test_ft_adapter_gpu.py > "$L/x4-gpu.txt" 2>&1
  say "x4 gpu test exit=$? ($(tail -1 "$L/x4-gpu.txt"))"
fi
say "DONE"
finish 0
