#!/usr/bin/env bash
# Job wrapper for the comparison worker: every GPU command and every long command goes through here, so
# RUNLOG.md is written by the wrapper, not by the model.
#   job.sh start <name> [--gpu] [--rerun] -- <cmd...>   launch detached, exit 0. GPU commands (speed_dllm, speed_ar, check_env,
#                                                       download_models, `bench.py run`, `pytest -m gpu`) need --gpu, and only one
#                                                       --gpu job runs at a time on the VM, whichever experiment root starts it (a
#                                                       LOST one does not count); the scan for a running GPU job and the launch
#                                                       happen under one lock (see GPU_LOCK)
#   job.sh wait <name>|--any [--max SECS]               exit 0 ended OK, 1 ended with failure/LOST, 10 still running
#   job.sh status [<name>]                              one line per job: name state elapsed exit (RUNNING|DONE|FAILED|LOST)
#   job.sh stop <name>                                  stop a RUNNING job: TERM to the job wrapper, which stops the whole job
#                                                       (process group, KILL after 10 s), records exit=143 and the END line and
#                                                       releases the GPU reservation, like any other TERM; the stop itself is
#                                                       logged as a STOP line in RUNLOG.md; exit 0 once the job has ended (also
#                                                       when it was not running), 1 if it did not end within 60 s
#   job.sh note "<text>"                                the "next:" text of the ticker
#   job.sh list                                         status lines plus the command, for resuming after a relaunch
# State: <results root>/checkpoint-N/jobs/<name>/{cmd,start,start_epoch,pid,end,end_epoch,exit,log}.
# The experiment root comes from WORKER_EXPERIMENT (experiments.sh; unset = experiment 1: results/comparison-final,
# .worker_state/checkpoint), which run.sh exports. N is read from <state dir>/checkpoint, which only run.sh writes; the
# agent cannot choose it.
# GPU reservation: one per VM and user, across every checkout and worktree ($HOME/.dllm_worker_gpu.lock; flock, or where flock
# is missing, e.g. Git Bash, an atomic mkdir of <lock>.d with the owner's pid; see _gpu_lock.sh). The detached --gpu job itself
# takes it before it writes its pid file and holds it until it exits for any reason, so a second --gpu start is refused
# while it runs, whichever checkout started it (the message names the holder when it is a job). `start --gpu` also holds a short
# start mutex (<lock>.start) from the scan for a running GPU job until the job confirmed the reservation (its pid file exists),
# so two starts cannot both pass. Non-GPU jobs take neither.
# Test hooks (not used in production): JOB_POLL_SECONDS (whole seconds, default 20), WORKER_NO_SETSID=1 (force the nohup
# path), WORKER_BOOT_ID_FILE (default /proc/sys/kernel/random/boot_id), WORKER_GPU_LOCK (the reservation file) and
# WORKER_GPU_LOCK_WAIT (whole seconds to wait for the start mutex and for a reservation not held by a job, default 60). WORKER_STATUS_CHECKPOINT=N (read by run.sh) makes
# `status` and `list` read another checkpoint's jobs; start, wait and note always use <state dir>/checkpoint.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
POLL="${JOB_POLL_SECONDS:-20}"
NAME_RE='^[a-z0-9][a-z0-9._-]{0,63}$'
GPU_LOCK="${WORKER_GPU_LOCK:-${HOME:-/tmp}/.dllm_worker_gpu.lock}"
GPU_LOCK_WAIT="${WORKER_GPU_LOCK_WAIT:-60}"
# shellcheck source=_gpu_lock.sh
. "$HERE/_gpu_lock.sh"

die() { echo "job.sh: $1" >&2; exit "${2:-2}"; }
now_iso() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# shellcheck source=experiments.sh
. "$HERE/experiments.sh"
worker_experiment 2> /dev/null || die "unknown WORKER_EXPERIMENT '${WORKER_EXPERIMENT:-}'"
# The only env prefix allowed, if any: the experiment's GPU parity command (experiment 1: the v2-7B test, which reads
# DLLM_PARITY_MODEL; ft-es: the trained adapters' acceptance gate, `FT_REQUIRE_KEYS=1 ... uv run pytest -m gpu ...`).
PARITY_CMD="$EXP_PARITY_CMD"
PARITY_RE="${PARITY_CMD//./\.}"
# GPU tests: only these exact files, optionally with -rA and nothing else (no --basetemp, --junitxml, -k, ...): pytest deletes an
# existing --basetemp directory, so a free argument list could wipe runs/ or results/.
GPU_TESTS_RE='uv run pytest -m gpu tests/gpu/('"$EXP_GPU_TESTS"')\.py( -rA)?$'
CMD_ALLOW_RE='^(uv run python scripts/('"$EXP_SCRIPTS"')\.py( |$)|'"$GPU_TESTS_RE"
if [ -n "$PARITY_CMD" ]; then CMD_ALLOW_RE="$CMD_ALLOW_RE"'|'"$PARITY_RE"'( -rA)?$'; fi
CMD_ALLOW_RE="$CMD_ALLOW_RE)"
GPU_SCRIPTS="$EXP_GPU_SCRIPTS"
# The root's job environment (experiments.sh EXP_JOB_ENV), inherited by the detached job.
for kv in $EXP_JOB_ENV; do export "$kv"; done

if [ -n "${WORKER_STATUS_CHECKPOINT:-}" ] && { [ "${1:-}" = status ] || [ "${1:-}" = list ]; }; then
  N="$WORKER_STATUS_CHECKPOINT"
else
  [ -f "$EXP_STATE/checkpoint" ] || die "no $EXP_STATE/checkpoint: start the worker with specs/comparison_experiment/worker/run.sh"
  N="$(tr -d '[:space:]' < "$EXP_STATE/checkpoint")"
fi
[[ "$N" =~ ^[0-9]+$ ]] || die "bad checkpoint number '$N' in $EXP_STATE/checkpoint"
case " $EXP_CHECKPOINTS " in *" $N "*) ;; *) die "bad checkpoint number '$N' in $EXP_STATE/checkpoint" ;; esac
CK="$EXP_RESULTS/checkpoint-$N"
JOBS="$CK/jobs"
RUNLOG="$CK/RUNLOG.md"

check_name() { [[ "$1" =~ $NAME_RE ]] || die "invalid job name '$1' (allowed: $NAME_RE)"; }
BOOT_FILE="${WORKER_BOOT_ID_FILE:-/proc/sys/kernel/random/boot_id}"
# A job recorded under another boot id survived a reboot only on paper: its pid may belong to something else now.
other_boot() { [ -f "$1/boot_id" ] && [ -r "$BOOT_FILE" ] && [ "$(cat "$1/boot_id")" != "$(cat "$BOOT_FILE")" ]; }
alive() { [ -f "$1/pid" ] && kill -0 "$(cat "$1/pid")" 2>/dev/null; }

# Prints "STATE exit elapsed" for the job directory $1.
job_state() {
  local d="$1" st en el code
  st="$(cat "$d/start_epoch" 2>/dev/null || date +%s)"
  if [ -f "$d/exit" ]; then
    code="$(tr -d '[:space:]' < "$d/exit")"
    en="$(cat "$d/end_epoch" 2>/dev/null || date +%s)"
    el=$((en - st))
    if [ "$code" = 0 ]; then echo "DONE $code $el"; else echo "FAILED $code $el"; fi
  elif other_boot "$d"; then
    echo "LOST - $(( $(date +%s) - st ))"
  elif alive "$d"; then
    echo "RUNNING - $(( $(date +%s) - st ))"
  elif [ ! -f "$d/pid" ] && [ $(( $(date +%s) - st )) -lt 10 ]; then
    echo "RUNNING - $(( $(date +%s) - st ))"   # launched a moment ago, pid file not written yet
  else
    echo "LOST - $(( $(date +%s) - st ))"
  fi
}

job_names() {
  local d
  [ -d "$JOBS" ] || return 0
  for d in "$JOBS"/*/; do
    [ -d "$d" ] || continue
    d="${d%/}"; d="${d##*/}"
    case "$d" in _*) continue ;; esac
    echo "$d"
  done
}

# True when the (already allowlisted) command needs the GPU: a GPU script, `bench.py run`, or `pytest -m gpu`.
needs_gpu() {
  local t
  # the experiment's env-prefixed GPU command (its `VAR=x ...` form does not start with `env`)
  if [ -n "$PARITY_CMD" ] && [[ "$1" =~ ^${PARITY_RE}( -rA)?$ ]]; then return 0; fi
  read -ra t <<< "$1"   # whitespace-split, so extra spaces cannot hide the subcommand
  case "${t[0]:-}" in
    env) return 0 ;;   # the only env prefix is the GPU parity test
    uv)
      if [ "${t[1]:-}" = pytest ]; then return 0; fi
      if [ "${t[1]:-}" = run ] && [ "${t[2]:-}" = pytest ]; then return 0; fi
      if [ "${t[1]:-}" = run ] && [ "${t[2]:-}" = python ]; then
        local script="${t[3]:-}"
        script="${script##*/}"; script="${script%.py}"
        case "$GPU_SCRIPTS" in *" $script "*) return 0 ;; esac
        if [ "$script" = bench ] && [ "${t[4]:-}" = run ]; then return 0; fi
      fi ;;
  esac
  return 1
}

# Takes the start mutex (see the header) and releases it on `gpu_unlock` or when this script exits. Waits GPU_LOCK_WAIT seconds.
gpu_lock() {
  [[ "$GPU_LOCK_WAIT" =~ ^[0-9]+$ ]] || die "WORKER_GPU_LOCK_WAIT needs whole seconds"
  trap gpu_unlock EXIT
  start_lock "$GPU_LOCK_WAIT" || die "could not take the GPU lock $GPU_LOCK.start within ${GPU_LOCK_WAIT}s: another worker is starting a GPU job; retry"
}
gpu_unlock() {
  trap - EXIT
  start_unlock
}

# Waits until the VM-wide reservation is free. A live GPU job holding it (from any checkout) is refused at once; a holder that
# is not a job (a start in progress elsewhere) is waited for, up to GPU_LOCK_WAIT seconds.
wait_gpu_reservation() {
  local i=0 h
  while res_busy; do
    if h="$(res_holder)"; then
      die "GPU job '${h#* }' is still holding the GPU reservation (pid ${h%% *}): one GPU job at a time on the VM (job.sh wait, then start this one)"
    fi
    i=$((i + 1))
    [ "$i" -le $((GPU_LOCK_WAIT * 10)) ] || die "could not take the GPU lock $GPU_LOCK within ${GPU_LOCK_WAIT}s: it is held by another process (holder unknown)"
    sleep 0.1
  done
}

# Prints the full job path (<results root>/checkpoint-N/jobs/<name>) of a RUNNING job with the gpu marker in any checkpoint of
# any experiment root (WORKER_GPU_ROOTS: one GPU per VM, whichever worker started the job; a LOST one does not count), if
# there is one. The path, not the name: the same name in another root is another job.
running_gpu_job() {
  local d s r
  for r in $WORKER_GPU_ROOTS; do
  for d in "$r"/checkpoint-*/jobs/*/; do
    [ -d "$d" ] || continue
    d="${d%/}"
    case "${d##*/}" in _*) continue ;; esac
    [ -f "$d/gpu" ] || continue
    s="$(job_state "$d" | cut -d' ' -f1)"
    if [ "$s" = RUNNING ]; then echo "$d"; return 0; fi
  done
  done
  return 1
}

# name state elapsed exit
status_line() {
  local s_state s_code s_el
  read -r s_state s_code s_el <<< "$(job_state "$JOBS/$1")"
  echo "$1 $s_state ${s_el}s $s_code"
}

cmd_start() {
  local name="${1:-}" gpu=0 rerun=0
  [ -n "$name" ] || die "usage: job.sh start <name> [--gpu] [--rerun] -- <cmd...>"
  shift
  check_name "$name"
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do
    case "$1" in --gpu) gpu=1 ;; --rerun) rerun=1 ;; *) die "unknown option '$1'" ;; esac
    shift
  done
  [ "${1:-}" = "--" ] || die "missing '--' before the command"
  shift
  [ $# -gt 0 ] || die "empty command"
  local cmd="$*"
  case "$cmd" in
    *$'\n'*|*$'\r'*) die "command contains a newline" ;;
    *\;*|*\&*|*\|*|*\`*|*\$\(*|*\$\{*|*\>*|*\<*) die "command contains a shell operator: one simple command only" ;;
  esac
  [[ "$cmd" =~ $CMD_ALLOW_RE ]] || die "command not allowed through job.sh: $cmd"
  if needs_gpu "$cmd" && [ "$gpu" != 1 ]; then die "this command uses the GPU: start it with --gpu ($cmd)"; fi
  if [ "$gpu" = 1 ]; then
    local other
    gpu_lock
    # the same job (same path) running again is refused below as "already running"
    if other="$(running_gpu_job)" && [ "$other" != "$JOBS/$name" ]; then
      die "GPU job '${other##*/}' ($other) is still running: one GPU job at a time (job.sh wait ${other##*/}, then start this one)"
    fi
    # restarting a job that still runs is "already running", not a reservation conflict with itself
    local rd="$JOBS/$name"
    if [ -d "$rd" ] && [ ! -f "$rd/exit" ] && alive "$rd" && ! other_boot "$rd"; then die "job '$name' is already running"; fi
    wait_gpu_reservation
  fi
  local d="$JOBS/$name"
  if [ -d "$d" ]; then
    if [ ! -f "$d/exit" ] && alive "$d" && ! other_boot "$d"; then die "job '$name' is already running"; fi
    [ "$rerun" = 1 ] || die "job '$name' already exists (state: $(job_state "$d" | cut -d' ' -f1)); use --rerun or a new name"
    mkdir -p "$JOBS/_old"
    mv "$d" "$JOBS/_old/$name-$(date +%s)"
  fi
  mkdir -p "$d"
  printf '%s\n' "$cmd" > "$d/cmd"
  if [ "$gpu" = 1 ]; then : > "$d/gpu"; fi
  now_iso > "$d/start"
  date +%s > "$d/start_epoch"
  printf -- '- %s START %s :: %s\n' "$(cat "$d/start")" "$name" "$cmd" >> "$RUNLOG"
  local jpid
  if [ "${WORKER_NO_SETSID:-0}" != 1 ] && command -v setsid > /dev/null 2>&1; then
    echo setsid > "$d/launcher"
    setsid nohup bash "$HERE/_job_inner.sh" "$d" "$name" "$RUNLOG" > /dev/null 2>&1 < /dev/null 8>&- 9>&- &
  else
    echo nohup > "$d/launcher"
    nohup bash "$HERE/_job_inner.sh" "$d" "$name" "$RUNLOG" > /dev/null 2>&1 < /dev/null 8>&- 9>&- &
  fi
  jpid=$!
  local i
  if [ "$gpu" = 1 ]; then
    # the job writes its pid file only after it took the reservation (or lockfail when it could not): wait for either
    for i in $(seq 1 600); do
      [ -f "$d/pid" ] && break
      if [ -f "$d/lockfail" ]; then die "job '$name' could not take the GPU reservation: another GPU job holds it (see $d/lockfail; use --rerun or a new name after it ends)"; fi
      sleep 0.1
    done
    if [ ! -f "$d/pid" ]; then
      kill "$jpid" 2> /dev/null || true
      die "job '$name' did not confirm the GPU reservation within 60s; it was stopped (see $d)"
    fi
    gpu_unlock
  else
    for i in $(seq 1 50); do
      [ -f "$d/pid" ] && break
      sleep 0.1
    done
  fi
  echo "started $name (log: $d/log)"
}

cmd_wait() {
  local target="${1:-}" max=840
  [ -n "$target" ] || die "usage: job.sh wait <name>|--any [--max SECS]"
  shift
  if [ "${1:-}" = "--max" ]; then
    max="${2:-}"
    shift 2 || true
  fi
  [[ "$max" =~ ^[0-9]+$ ]] || die "--max needs whole seconds"
  if [ -n "${BASH_MAX_TIMEOUT_MS:-}" ]; then
    local cap=$(( BASH_MAX_TIMEOUT_MS / 1000 - 60 ))
    if [ "$cap" -gt 0 ] && [ "$max" -gt "$cap" ]; then max="$cap"; fi
  fi
  local names=() n s code
  if [ "$target" = "--any" ]; then
    for n in $(job_names); do
      s="$(job_state "$JOBS/$n" | cut -d' ' -f1)"
      if [ "$s" = RUNNING ]; then names+=("$n"); fi
    done
    if [ ${#names[@]} -eq 0 ]; then echo "no running jobs"; exit 0; fi
  else
    check_name "$target"
    [ -d "$JOBS/$target" ] || die "no such job '$target'"
    names=("$target")
  fi
  local waited=0 step
  while :; do
    for n in "${names[@]}"; do
      read -r s code _ <<< "$(job_state "$JOBS/$n")"
      if [ "$s" != RUNNING ]; then
        status_line "$n"
        if [ "$s" = DONE ]; then exit 0; fi
        exit 1
      fi
    done
    if [ "$waited" -ge "$max" ]; then
      for n in "${names[@]}"; do
        printf '%s last_log="%s"\n' "$(status_line "$n")" "$(tail -n 1 "$JOBS/$n/log" 2>/dev/null | tr -d '\r' | cut -c1-160)"
      done
      exit 10
    fi
    step="$POLL"
    if [ $((max - waited)) -lt "$step" ]; then step=$((max - waited)); fi
    sleep "$step"
    waited=$((waited + step))
  done
}

cmd_status() {
  local n
  if [ -n "${1:-}" ]; then
    check_name "$1"
    [ -d "$JOBS/$1" ] || die "no such job '$1'"
    status_line "$1"
  else
    for n in $(job_names); do status_line "$n"; done
  fi
}

cmd_list() {
  local n
  for n in $(job_names); do echo "$(status_line "$n") :: $(cat "$JOBS/$n/cmd")"; done
}

# Stops a running job through its wrapper (_job_inner.sh traps TERM: it stops the process group, writes exit=143 and the END line,
# and releases the GPU reservation). The pid in the job dir is the wrapper's. Only a job of this root and checkpoint, by name.
cmd_stop() {
  local name="${1:-}" d state i
  [ -n "$name" ] || die "usage: job.sh stop <name>"
  check_name "$name"
  d="$JOBS/$name"
  [ -d "$d" ] || die "no such job '$name'"
  state="$(job_state "$d" | cut -d' ' -f1)"
  if [ "$state" != RUNNING ]; then
    echo "job '$name' is not running (state: $state): nothing to stop"
    exit 0
  fi
  [ -f "$d/pid" ] || die "job '$name' has no pid file yet: retry in a moment"
  printf -- '- %s STOP %s :: requested by job.sh stop\n' "$(now_iso)" "$name" >> "$RUNLOG"
  kill -TERM "$(cat "$d/pid")" 2> /dev/null || true
  # the wrapper records the exit after the whole job is gone (TERM, then KILL after 10 s)
  for i in $(seq 1 600); do
    [ -f "$d/exit" ] && break
    sleep 0.1
  done
  [ -f "$d/exit" ] || die "job '$name' did not record its exit within 60s after TERM (see $d)" 1
  echo "stopped $name: $(status_line "$name")"
}

cmd_note() {
  [ $# -gt 0 ] || die "usage: job.sh note \"<text>\""
  local text="$*"
  text="${text//$'\n'/ }"
  mkdir -p "$CK"
  printf '%s\n' "$text" > "$CK/note"
  printf -- '- %s %s\n' "$(now_iso)" "$text" >> "$CK/notes.log"
  echo "noted"
}

sub="${1:-}"
if [ $# -gt 0 ]; then shift; fi
case "$sub" in
  start) cmd_start "$@" ;;
  wait) cmd_wait "$@" ;;
  status) cmd_status "$@" ;;
  stop) cmd_stop "$@" ;;
  note) cmd_note "$@" ;;
  list) cmd_list ;;
  *) die "usage: job.sh start|wait|status|stop|note|list" ;;
esac
