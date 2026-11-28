#!/usr/bin/env bash
# Writes one PROGRESS.md line every TICK_SECONDS (default 900), independent of the model, so it keeps writing
# if the worker hangs. Started and killed by run.sh; it also exits by itself when run.sh is gone.
#   HH:MM done: <jobs finished since the last tick, or -> / next: <last note, or running jobs, or ->
# Jobs already finished at start-up are the baseline, so a relaunch does not re-report them.
set -u
PARENT="$PPID"
trap 'exit 0' TERM INT HUP
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
# The experiment root (WORKER_EXPERIMENT, exported by run.sh; unset = experiment 1).
# shellcheck source=experiments.sh
. "$HERE/experiments.sh"
worker_experiment || exit 1
N="$(tr -d '[:space:]' < "$EXP_STATE/checkpoint")"
CK="$EXP_RESULTS/checkpoint-$N"
JOBS="$CK/jobs"
TICK="${TICK_SECONDS:-900}"
mkdir -p "$CK"
SEEN=" "
ended() {
  local d n
  for d in "$JOBS"/*/; do
    [ -d "$d" ] || continue
    n="${d%/}"; n="${n##*/}"
    case "$n" in _*) continue ;; esac
    [ -f "$d/exit" ] && echo "$n"
  done
  return 0
}
for n in $(ended); do SEEN="$SEEN$n "; done
while :; do
  # sleep in 1 s slices so the ticker notices when run.sh is gone and does not outlive it
  for ((t = 0; t < TICK; t++)); do
    kill -0 "$PARENT" 2> /dev/null || exit 0
    sleep 1
  done
  kill -0 "$PARENT" 2> /dev/null || exit 0
  done_list=""
  for n in $(ended); do
    case "$SEEN" in
      *" $n "*) ;;
      *) SEEN="$SEEN$n "; done_list="$done_list${done_list:+, }$n:exit=$(tr -d '[:space:]' < "$JOBS/$n/exit")" ;;
    esac
  done
  next=""
  [ -s "$CK/note" ] && next="$(head -n 1 "$CK/note")"
  if [ -z "$next" ]; then
    for d in "$JOBS"/*/; do
      [ -d "$d" ] || continue
      n="${d%/}"; n="${n##*/}"
      case "$n" in _*) continue ;; esac
      if [ ! -f "$d/exit" ] && [ -f "$d/pid" ] && kill -0 "$(cat "$d/pid")" 2>/dev/null; then
        next="$next${next:+, }$n"
      fi
    done
  fi
  printf '%s done: %s / next: %s\n' "$(date -u +%H:%M)" "${done_list:--}" "${next:--}" >> "$CK/PROGRESS.md"
done
