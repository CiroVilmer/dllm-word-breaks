#!/usr/bin/env bash
# Detached body of one job. Called by job.sh only: _job_inner.sh <job-dir> <name> <runlog>.
# Writes pid, runs the stored command, then writes `exit` atomically (exit.tmp then mv), `end` and the END line.
# On TERM/INT the whole job is stopped first (TERM, KILL after 10 s) and exit=143 is recorded only after it is gone: the process
# group on the setsid path, the descendant tree (parent-pid walk) on the nohup fallback.
# Known limit: on the nohup fallback (no setsid), a descendant that ignores TERM can be reparented away from the tree by the TERM
# pass and outlive the sweep; the exit is then recorded while it still holds the GPU reservation, and a new GPU start is refused
# until it exits. Production runs under setsid, where the group KILL covers it. A TERM/INT trap records exit=143, so a stop or a preemption notice still leaves a final line when it can.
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
# Fills MEMBERS with the live processes of the job other than this wrapper: every process of our process group (setsid path), or
# every descendant found by walking parent pids (nohup path: a process reparented away from the tree is not found). PS_OK=0 when
# `ps` cannot list processes (Git Bash): then only the command's own pid is known.
MEMBERS=(); PS_OK=0; GRP=0
job_members() {
  local tmp="$D/.ps.$$" pid ppid pg st comm p n
  local -A par pgd stt cmm
  MEMBERS=(); PS_OK=0
  ps -e -o pid=,ppid=,pgid=,stat=,comm= > "$tmp" 2> /dev/null || { rm -f "$tmp"; return 0; }
  while read -r pid ppid pg st comm; do par[$pid]="$ppid"; pgd[$pid]="$pg"; stt[$pid]="$st"; cmm[$pid]="$comm"; done < "$tmp"
  rm -f "$tmp"
  [ "${#par[@]}" -gt 0 ] || return 0
  PS_OK=1
  for pid in "${!par[@]}"; do
    [ "$pid" = "$$" ] && continue
    [ "${cmm[$pid]}" = ps ] && continue           # our own listing
    case "${stt[$pid]}" in Z*) continue ;; esac   # zombies are gone
    if [ "$GRP" = 1 ]; then
      [ "${pgd[$pid]}" = "$$" ] && MEMBERS+=("$pid")
    else
      p="${par[$pid]}"; n=0
      while [ -n "$p" ] && [ "$p" != 0 ] && [ "$p" != 1 ] && [ "$n" -lt 64 ]; do
        if [ "$p" = "$$" ]; then MEMBERS+=("$pid"); break; fi
        p="${par[$p]:-}"; n=$((n + 1))
      done
    fi
  done
  return 0
}
# True when the command and everything it started are gone and no descendant holds the reservation.
job_gone() {
  job_members
  if [ "$PS_OK" = 1 ]; then
    [ "${#MEMBERS[@]}" -eq 0 ] || return 1
  elif [ -n "$CHILD" ] && kill -0 "$CHILD" 2> /dev/null; then
    return 1
  fi
  ! descendants_hold_lock
}
# signal_job <SIG>: TERM goes to the whole group on the setsid path (a group KILL would take this wrapper down before it records
# the exit); everything else goes to the command plus every member found.
signal_job() {
  local sig="$1" p
  if [ "$sig" = TERM ] && [ "$GRP" = 1 ]; then
    if kill -TERM -- "-$$" 2> /dev/null; then return 0; fi
    GRP=0
  fi
  job_members
  # the command's pid only when it is listed as a member (or `ps` cannot list): never a pid that was reaped and reused
  if [ "$PS_OK" = 0 ] && [ -n "$CHILD" ]; then MEMBERS+=("$CHILD"); fi
  for p in "${MEMBERS[@]}"; do
    kill -"$sig" "$p" 2> /dev/null || true
  done
  return 0
}
# TERM/INT: stop the whole job (command and every descendant), and only then record exit=143 and let the reservation go, so a
# job that reads as ended no longer occupies the GPU. TERM first; whatever is still alive after 10 s gets KILL (a command that
# ignores TERM included), so the exit is recorded after ~15 s, up to ~17 s when an escaped process keeps the lock (see the header).
on_signal() {
  trap '' TERM INT
  local i
  if group_mode; then GRP=1; fi
  signal_job TERM
  for i in $(seq 1 100); do job_gone && break; sleep 0.1; done
  if ! job_gone; then
    signal_job KILL
    for i in $(seq 1 50); do job_gone && break; sleep 0.1; done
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
