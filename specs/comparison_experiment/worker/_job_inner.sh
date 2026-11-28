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
# True when this process leads its own process group (setsid path): then the whole job is one group we can signal. With the
# nohup path (no setsid) the group is the launcher's, so only the command's own process is signalled.
group_mode() {
  local pg
  pg="$(ps -o pgid= -p $$ 2> /dev/null | tr -d '[:space:]')"
  if [ -z "$pg" ]; then [ "$(cat "$D/launcher" 2> /dev/null)" = setsid ]; else [ "$pg" = "$$" ]; fi
}
# True while a process of the job other than this wrapper still holds the GPU reservation (flock mode only: the command and its
# descendants inherited fd 9). Closes our own fd 9 first, so only descendants can keep it busy.
descendants_hold_lock() {
  [ "$HOLDING" = 1 ] && [ "$HAVE_FLOCK" = 1 ] || return 1
  exec 9>&-
  res_busy
}
# TERM/INT: stop the whole job (command and every descendant), and only then record exit=143 and let the reservation go, so a
# job that reads as ended no longer occupies the GPU. TERM first, KILL after 10 s of grace.
on_signal() {
  trap '' TERM INT
  local grp=0 i
  if group_mode; then grp=1; kill -TERM -- "-$$" 2> /dev/null || grp=0; fi
  if [ "$grp" = 0 ] && [ -n "$CHILD" ]; then kill "$CHILD" 2> /dev/null; fi
  [ -z "$CHILD" ] || wait "$CHILD" 2> /dev/null
  for i in $(seq 1 100); do descendants_hold_lock || break; sleep 0.1; done
  if descendants_hold_lock; then
    if [ "$grp" = 1 ]; then
      local p   # every other member of the group: a group KILL would take this wrapper down before it records the exit
      for p in $(pgrep -g "$$" 2> /dev/null); do [ "$p" = "$$" ] || kill -KILL "$p" 2> /dev/null; done
    fi
    for i in $(seq 1 50); do descendants_hold_lock || break; sleep 0.1; done
  fi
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
