#!/usr/bin/env bash
# Detached body of one job. Called by job.sh only: _job_inner.sh <job-dir> <name> <runlog>.
# Writes pid, runs the stored command, then writes `exit` atomically (exit.tmp then mv), `end` and the END line.
# A TERM/INT trap records exit=143, so a stop or a preemption notice still leaves a final line when it can.
# A GPU job (marker file `gpu`) first takes the VM-wide GPU reservation (_gpu_lock.sh) and writes its pid only after that, so the
# launcher's wait for the pid file confirms the reservation. It holds it until it exits: with flock the command inherits the
# lock fd, so the kernel frees it when the last process of the job is gone; with the mkdir fallback the EXIT trap removes it.
# If it cannot take it (a bug: the launcher checked), it writes `lockfail`, records exit=75 and never starts the command.
set -u
D="$1"; NAME="$2"; RUNLOG="$3"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_LOCK="${WORKER_GPU_LOCK:-${HOME:-/tmp}/.dllm_worker_gpu.lock}"
# shellcheck source=_gpu_lock.sh
. "$HERE/_gpu_lock.sh"
HOLDING=0
release() { if [ "$HOLDING" = 1 ]; then HOLDING=0; res_release "$$"; fi; }
trap release EXIT
START="$(cat "$D/start_epoch")"
CHILD=""
FINISHED=0
finish() {
  [ "$FINISHED" = 1 ] && return
  FINISHED=1
  local code="$1" now
  now="$(date +%s)"
  echo "$now" > "$D/end_epoch"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$D/end"
  echo "$code" > "$D/exit.tmp" && mv "$D/exit.tmp" "$D/exit"
  printf -- '- %s END %s exit=%s elapsed=%ss\n' "$(cat "$D/end")" "$NAME" "$code" "$((now - START))" >> "$RUNLOG"
}
on_signal() {
  [ -n "$CHILD" ] && kill "$CHILD" 2>/dev/null
  finish 143
  exit 143
}
trap on_signal TERM INT
BOOT_FILE="${WORKER_BOOT_ID_FILE:-/proc/sys/kernel/random/boot_id}"
[ -r "$BOOT_FILE" ] && cp "$BOOT_FILE" "$D/boot_id"
if [ -f "$D/gpu" ]; then
  case "$D" in /*) JOBREC="$D" ;; *) JOBREC="$PWD/$D" ;; esac   # the holder record names the job by absolute path
  if res_take "$$" "$JOBREC"; then
    HOLDING=1
  else
    echo "another GPU job holds the reservation $GPU_LOCK" > "$D/lockfail"
    finish 75
    exit 75
  fi
fi
echo $$ > "$D/pid"
bash -c "$(cat "$D/cmd")" >> "$D/log" 2>&1 < /dev/null &
CHILD=$!
wait "$CHILD"
finish "$?"
