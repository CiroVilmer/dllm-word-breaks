#!/usr/bin/env bash
# Stops fs-l4 once the ft-es evaluation worker has finished a checkpoint and no job of it is still running.
# The runbook's autostop (vault/55-runbooks/runbook-gcp-l4.md, E6) with the ft-es root: repo ~/dllm-ft-es,
# results/ft-es/checkpoint-N/RUNLOG.md, the lock in .worker_state/ft-es/ and job.sh status with
# WORKER_EXPERIMENT=ft-es. Run as franco in its own tmux window after run.sh. AUTOSTOP_DRY_RUN=1 prints instead.
set -uo pipefail
REPO="${AUTOSTOP_REPO:-/home/franco/dllm-ft-es}"
N="${AUTOSTOP_CHECKPOINT:-1}"
INTERVAL="${AUTOSTOP_INTERVAL:-120}"
CONFIRM="${AUTOSTOP_CONFIRM:-3}"
DRY="${AUTOSTOP_DRY_RUN:-0}"
RUNLOG="$REPO/results/ft-es/checkpoint-$N/RUNLOG.md"
LOCK="$REPO/.worker_state/ft-es/lock"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) autostop-ftes: $*"; }
idle() {
  [ -f "$RUNLOG" ] || { REASON="no $RUNLOG yet"; return 1; }
  local last
  last="$(grep -v '^[[:space:]]*$' "$RUNLOG" | tail -n 1)"
  [[ "$last" == *" LAUNCH END "* ]] || { REASON="last RUNLOG line is not LAUNCH END"; return 1; }
  if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2> /dev/null; then
    REASON="run.sh lock pid is alive"; return 1
  fi
  local running
  running="$(cd "$REPO" && WORKER_EXPERIMENT=ft-es WORKER_STATUS_CHECKPOINT="$N" bash specs/comparison_experiment/worker/job.sh status 2> /dev/null | grep ' RUNNING ' || true)"
  [ -z "$running" ] || { REASON="jobs RUNNING: $(echo "$running" | tr '\n' ';')"; return 1; }
  REASON="idle: $last"
  return 0
}
log "watching ft-es checkpoint $N ($RUNLOG), every ${INTERVAL}s, $CONFIRM consecutive idle checks, dry_run=$DRY"
hits=0
while true; do
  REASON=""
  if idle; then hits=$((hits + 1)); else hits=0; fi
  log "$REASON (idle checks $hits/$CONFIRM)"
  if [ "$hits" -ge "$CONFIRM" ]; then
    if [ "$DRY" = 1 ]; then log "DRY RUN: would run 'sudo shutdown -h now'"; exit 0; fi
    log "stopping the VM"
    sudo -n shutdown -h now
    exit 0
  fi
  sleep "$INTERVAL"
done
