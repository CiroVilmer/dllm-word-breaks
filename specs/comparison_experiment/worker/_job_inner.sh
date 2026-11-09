#!/usr/bin/env bash
# Detached body of one job. Called by job.sh only: _job_inner.sh <job-dir> <name> <runlog>.
# Writes pid, runs the stored command, then writes `exit` atomically (exit.tmp then mv), `end` and the END line.
# A TERM/INT trap records exit=143, so a stop or a preemption notice still leaves a final line when it can.
set -u
D="$1"; NAME="$2"; RUNLOG="$3"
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
echo $$ > "$D/pid"
bash -c "$(cat "$D/cmd")" >> "$D/log" 2>&1 < /dev/null &
CHILD=$!
wait "$CHILD"
finish "$?"
