#!/usr/bin/env bash
# Stops fs-l4 once the ft-es evaluation worker has finished a checkpoint and nothing else runs on the VM.
# Adapted from the runbook's autostop (vault/55-runbooks/runbook-gcp-l4.md, E6) for the ft-es root. A check
# counts as idle only if ALL of these hold; any failed probe counts as busy and resets the count:
#   - results/ft-es/checkpoint-N/RUNLOG.md has a LAUNCH END line (a launch ended; later job END lines are fine);
#   - no worker lock is alive in either checkout (~/dllm-ft-es and ~/dllm-planners, every .worker_state root);
#   - `job.sh status` for ft-es checkpoint N succeeds and shows no RUNNING job;
#   - nvidia-smi succeeds and lists no compute process (no GPU job of any root or person).
# Run as franco in its own tmux window after run.sh. AUTOSTOP_DRY_RUN=1 prints instead of stopping.
set -uo pipefail
REPO="${AUTOSTOP_REPO:-/home/franco/dllm-ft-es}"
CHECKOUTS="${AUTOSTOP_CHECKOUTS:-/home/franco/dllm-ft-es /home/franco/dllm-planners}"
N="${AUTOSTOP_CHECKPOINT:-1}"
INTERVAL="${AUTOSTOP_INTERVAL:-120}"
CONFIRM="${AUTOSTOP_CONFIRM:-3}"
DRY="${AUTOSTOP_DRY_RUN:-0}"
RUNLOG="$REPO/results/ft-es/checkpoint-$N/RUNLOG.md"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) autostop-ftes: $*"; }
idle() {
  [ -f "$RUNLOG" ] || { REASON="no $RUNLOG yet"; return 1; }
  grep -q ' LAUNCH END ' "$RUNLOG" || { REASON="no LAUNCH END in RUNLOG yet"; return 1; }
  local c lock
  for c in $CHECKOUTS; do
    for lock in "$c"/.worker_state/lock "$c"/.worker_state/*/lock; do
      [ -f "$lock" ] || continue
      if kill -0 "$(cat "$lock" 2> /dev/null)" 2> /dev/null; then
        REASON="worker lock alive: $lock"; return 1
      fi
    done
  done
  local status rc
  status="$(cd "$REPO" && WORKER_EXPERIMENT=ft-es WORKER_STATUS_CHECKPOINT="$N" bash specs/comparison_experiment/worker/job.sh status 2>&1)"
  rc=$?
  [ "$rc" -eq 0 ] || { REASON="job.sh status failed (exit $rc): $(echo "$status" | tail -n 1)"; return 1; }
  if echo "$status" | grep -q ' RUNNING '; then
    REASON="jobs RUNNING: $(echo "$status" | grep ' RUNNING ' | tr '\n' ';')"; return 1
  fi
  local gpu
  gpu="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>&1)"
  rc=$?
  [ "$rc" -eq 0 ] || { REASON="nvidia-smi failed (exit $rc)"; return 1; }
  [ -z "$(echo "$gpu" | tr -d '[:space:]')" ] || { REASON="GPU processes: $(echo "$gpu" | tr '\n' ';')"; return 1; }
  REASON="idle: $(grep ' LAUNCH END ' "$RUNLOG" | tail -n 1)"
  return 0
}
log "watching ft-es checkpoint $N ($RUNLOG), checkouts: $CHECKOUTS; every ${INTERVAL}s, $CONFIRM consecutive idle checks, dry_run=$DRY"
hits=0
while true; do
  REASON=""
  if idle; then hits=$((hits + 1)); else hits=0; fi
  log "$REASON (idle checks $hits/$CONFIRM)"
  if [ "$hits" -ge "$CONFIRM" ]; then
    if [ "$DRY" = 1 ]; then log "DRY RUN: would run 'sudo -n shutdown -h now'"; exit 0; fi
    log "stopping the VM"
    sudo -n shutdown -h now
    exit 0
  fi
  sleep "$INTERVAL"
done
