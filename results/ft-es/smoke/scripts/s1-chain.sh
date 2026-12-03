#!/usr/bin/env bash
# ft-es S1 steps 3-7 on fs-l4, after the pilot generation. Stops at the first anomaly.
# Launched in tmux session ftes-chain. Logs: ~/ftes-logs/. Touch ~/ftes-logs/HOLD to stop before step 7.
set -u
cd ~/dllm-ft-es
export PYTHONWARNINGS=ignore::FutureWarning
PY=.venv/bin/python
L=~/ftes-logs
RUN=runs/ft-es-gen-pilot-nemotron-labs-diffusion-3b-ar-ar-b32-s0
DS=datasets/ft-es/prompts-pilot-v1.jsonl
TRAIN=datasets/ft-es/train-pilot-v1.jsonl
VAL=datasets/ft-es/val-pilot-v1.jsonl
STEPS=6
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L/chain.log"; }
ntrain() { local n; n=$(grep -c '"kind": "train"' "$1/log.jsonl" 2>/dev/null); echo "${n:-0}"; }
summary_field() { tail -1 "$1" | $PY -c "import json,sys; print(json.load(sys.stdin).get('$2'))" 2>/dev/null; }

nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 10 >> "$L/nvsmi.log" 2>&1 &
NVSMI=$!
trap 'kill $NVSMI 2>/dev/null' EXIT

START=${START:-3}
say "chain start $(git rev-parse --short HEAD) at step $START"
if [ "$START" -le 3 ]; then
while ! grep -q '^END ' "$L/gen-pilot.log"; do sleep 30; done
grep -q 'exit=0' "$L/gen-pilot.log" || { say "STOP: generation did not exit 0"; exit 1; }

# ---- step 3: filter (CPU)
say "step3 filter start"
$PY scripts/ft_data.py filter --run "$RUN" --dataset "$DS" --tag pilot-v1 > "$L/filter.log" 2>&1 \
  || { say "STOP: filter failed"; exit 1; }
fi
n_train=$(wc -l < "$TRAIN"); n_val=$(wc -l < "$VAL")
say "step3 train=$n_train val=$n_val"
if [ "$n_val" -lt 1 ] || [ "$n_train" -lt 1 ]; then say "STOP: an empty split"; exit 2; fi
if [ "$n_train" -lt 800 ]; then say "train < 800: HOLD before step 7 (Ciro decides top-up)"; touch "$L/HOLD"; fi

# ---- step 4: GPU acceptance tests (random adapter; record outside results/)
say "step4 gpu tests start"
FT_RECORD="$L/s1-adapter-acceptance.json" $PY -m pytest -m gpu -p no:cacheprovider -v -s \
  tests/gpu/test_ft_adapter_gpu.py tests/gpu/test_ft_losses_gpu.py > "$L/gpu-tests.log" 2>&1
rc=$?
say "step4 done exit=$rc ($(tail -1 "$L/gpu-tests.log"))"

# ---- step 5: memory and throughput smoke, M1 then M2
smoke() {
  local arm=$1 mb out rc
  for mb in 4 2 1; do
    out=artifacts/ft-es/smoke-$arm-mb$mb
    say "step5 $arm mb=$mb start"
    $PY scripts/ft_train.py --arm "$arm" --data "$TRAIN" --out "$out" --max-steps $STEPS \
      --micro-batch $mb > "$L/smoke-$arm-mb$mb.out" 2> "$L/smoke-$arm-mb$mb.err"
    rc=$?
    say "step5 $arm mb=$mb exit=$rc"
    if [ $rc -eq 0 ]; then echo $mb > "$L/mb-$arm"; return 0; fi
    if [ $rc -eq 4 ]; then say "STOP: nonfinite in smoke $arm"; exit 4; fi
    if grep -q -e 'OutOfMemoryError' -e 'CUDA out of memory' "$L/smoke-$arm-mb$mb.err"; then continue; fi
    say "STOP: smoke $arm mb=$mb failed (not OOM)"; exit 5
  done
  say "STOP: $arm out of memory at micro-batch 1"; exit 6
}
smoke m1
smoke m2

# ---- step 6: resume smoke on M1 (SIGTERM mid-accumulation of update 4, then --resume)
MB1=$(cat "$L/mb-m1")
REF=artifacts/ft-es/smoke-m1-mb$MB1
RES=artifacts/ft-es/smoke-m1-resume-mb$MB1
half=$($PY -c "
import json,statistics
w=[r['tokens']/r['tokens_per_s'] for r in map(json.loads,open('$REF/log.jsonl')) if r.get('kind')=='train' and r.get('tokens_per_s')]
print(int(statistics.median(w)/2))" 2>/dev/null)
half=${half:-20}; [ "$half" -lt 1 ] && half=1
say "step6 resume part A start (kill ${half}s after update 3)"
$PY scripts/ft_train.py --arm m1 --data "$TRAIN" --out "$RES" --max-steps $STEPS --micro-batch $MB1 \
  > "$L/resume-a.out" 2> "$L/resume-a.err" &
pid=$!
while kill -0 $pid 2>/dev/null && [ "$(ntrain "$RES")" -lt 3 ]; do sleep 2; done
sleep "$half"
say "step6 SIGTERM with $(ntrain "$RES") train records"
kill -TERM $pid; wait $pid; rc=$?
say "step6 part A exit=$rc (expect 3)"
$PY scripts/ft_train.py --arm m1 --data "$TRAIN" --out "$RES" --max-steps $STEPS --micro-batch $MB1 --resume \
  > "$L/resume-b.out" 2> "$L/resume-b.err"
rc=$?
say "step6 part B (resume) exit=$rc"

# ---- step 7: LR rule at 1e-4 (H = ceil(3 * retained / 32)); stop before the VM cap
if [ -e "$L/HOLD" ]; then say "HOLD present: stopping before step 7"; exit 0; fi
H=$(( (3 * n_train + 31) / 32 ))
say "step7 H=$H (retained=$n_train)"
for arm in m1 m2; do
  mb=$(cat "$L/mb-$arm"); out=artifacts/ft-es/lr-$arm-1e-4
  say "step7 $arm lr=1e-4 mb=$mb start"
  $PY scripts/ft_train.py --arm $arm --data "$TRAIN" --out "$out" --max-steps $H --lr 1e-4 \
    --micro-batch $mb --stop-at 04:35 > "$L/lr-$arm-1e-4.out" 2> "$L/lr-$arm-1e-4.err"
  rc=$?
  say "step7 $arm exit=$rc diverged=$(summary_field "$L/lr-$arm-1e-4.out" diverged) $(tail -1 "$L/lr-$arm-1e-4.out")"
  [ $rc -eq 4 ] && { say "STOP: nonfinite at 1e-4 ($arm)"; exit 4; }
  [ $rc -eq 3 ] && { say "STOP: stopped by --stop-at ($arm); resume later"; exit 3; }
  [ $rc -ne 0 ] && { say "STOP: $arm failed"; exit 5; }
  if [ "$(summary_field "$L/lr-$arm-1e-4.out" diverged)" != "False" ]; then
    say "STOP: $arm diverged at 1e-4: rule says rerun both at 5e-5 (ask first)"; exit 7
  fi
done
say "DONE: both arms at 1e-4 without divergence"
