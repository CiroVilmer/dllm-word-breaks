#!/usr/bin/env bash
# Stops fs-l4 once the ft-es evaluation worker has finished a checkpoint and nothing else runs on the VM.
# Adapted from the runbook's autostop (vault/55-runbooks/runbook-gcp-l4.md, E6) for the ft-es root. A check
# counts as idle only if ALL of these hold; any failed probe counts as busy and resets the count:
#   - results/ft-es/checkpoint-N/RUNLOG.md has a LAUNCH END line (a launch ended; later job END lines are fine);
#   - no worker lock is alive in either checkout (~/dllm-ft-es and ~/dllm-planners, every .worker_state root);
#   - `job.sh status` succeeds and shows no RUNNING job in every checkpoint folder of every worker root
#     (comparison, nemotron, ft-es) of both checkouts (a detached CPU job can outlive its launcher's lock);
#   - no project script (python ... scripts/<name>.py) is running, whoever started it;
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
  # Every checkpoint folder of every worker root, in both checkouts: a detached CPU job (a report) can outlive
  # its launcher and its lock. A root a checkout's experiments.sh does not know is skipped there.
  local exp res d n status rc
  for c in $CHECKOUTS; do
    for spec in "comparison:results/comparison-final" "nemotron:results/nemotron" "ft-es:results/ft-es"; do
      exp="${spec%%:*}"; res="${spec#*:}"
      [ "$exp" = comparison ] || grep -q "^    $exp)" "$c/specs/comparison_experiment/worker/experiments.sh" 2> /dev/null || continue
      for d in "$c/$res"/checkpoint-*; do
        [ -d "$d" ] || continue
        n="${d##*checkpoint-}"
        status="$(cd "$c" && WORKER_EXPERIMENT="$([ "$exp" = comparison ] || echo "$exp")" WORKER_STATUS_CHECKPOINT="$n" bash specs/comparison_experiment/worker/job.sh status 2>&1)"
        rc=$?
        [ "$rc" -eq 0 ] || { REASON="job.sh status failed in $d (exit $rc): $(echo "$status" | tail -n 1)"; return 1; }
        if echo "$status" | grep -q ' RUNNING '; then
          REASON="jobs RUNNING in $d: $(echo "$status" | grep ' RUNNING ' | tr '\n' ';')"; return 1
        fi
      done
    done
  done
  # Any project script still running, whatever started it (a job, a person, another worker).
  # pgrep: exit 0 = a match, 1 = none, anything else (or no pgrep) = the probe failed, so busy.
  local procs
  command -v pgrep > /dev/null 2>&1 || { REASON="pgrep not found: cannot check running scripts"; return 1; }
  procs="$(pgrep -a -f 'python[0-9.]* .*scripts/[A-Za-z_]+\.py' 2>&1)"
  rc=$?
  [ "$rc" -le 1 ] || { REASON="pgrep failed (exit $rc)"; return 1; }
  [ "$rc" -eq 1 ] || { REASON="project scripts running: $(echo "$procs" | head -n 3 | tr '\n' ';')"; return 1; }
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
