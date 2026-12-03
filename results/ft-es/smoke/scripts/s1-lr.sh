#!/usr/bin/env bash
# ft-es S1 step 7: LR rule, both arms, H = ceil(3 * retained / 32). Ciro accepted 798 retained.
# LR=5e-5 is the rule's single rerun after a divergence at 1e-4; if it also diverges, stop (Ciro decides).
set -u
cd ~/dllm-ft-es
export PYTHONWARNINGS=ignore::FutureWarning
PY=.venv/bin/python
L=~/ftes-logs
LR=${LR:-1e-4}
TRAIN=datasets/ft-es/train-pilot-v1.jsonl
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L/chain.log"; }
summary_field() { tail -1 "$1" | $PY -c "import json,sys; print(json.load(sys.stdin).get('$2'))" 2>/dev/null; }
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 10 >> "$L/nvsmi-lr.log" 2>&1 &
NVSMI=$!
trap 'kill $NVSMI 2>/dev/null' EXIT
n_train=$(wc -l < "$TRAIN")
H=$(( (3 * n_train + 31) / 32 ))
say "chain start step 7 (lr $LR): H=$H retained=$n_train"
for arm in m1 m2; do
  mb=$(cat "$L/mb-$arm"); out=artifacts/ft-es/lr-$arm-$LR
  say "step7 $arm lr=$LR mb=$mb start"
  $PY scripts/ft_train.py --arm $arm --data "$TRAIN" --out "$out" --max-steps $H --lr $LR \
    --micro-batch $mb --stop-at 04:35 > "$L/lr-$arm-$LR.out" 2> "$L/lr-$arm-$LR.err"
  rc=$?
  say "step7 $arm lr=$LR exit=$rc $(tail -1 "$L/lr-$arm-$LR.out")"
  [ $rc -eq 4 ] && { say "STOP: nonfinite at $LR ($arm)"; exit 4; }
  [ $rc -eq 3 ] && { say "STOP: stopped by --stop-at ($arm); resume later"; exit 3; }
  [ $rc -ne 0 ] && { say "STOP: $arm failed"; exit 5; }
  if [ "$(summary_field "$L/lr-$arm-$LR.out" diverged)" != "False" ]; then
    say "STOP: $arm diverged at $LR"; exit 7
  fi
done
say "DONE: both arms at $LR without divergence"
