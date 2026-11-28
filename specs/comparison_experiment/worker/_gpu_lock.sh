#!/usr/bin/env bash
# Sourced by job.sh and _job_inner.sh (never run on its own): the VM-wide GPU reservation and the launch mutex.
# GPU_LOCK is the reservation file ($HOME/.dllm_worker_gpu.lock, set by job.sh; WORKER_GPU_LOCK overrides it).
#   Reservation  = flock on $GPU_LOCK, held by the detached job (fd 9, inherited by its command) until it exits, so the kernel
#                  frees it however the job ends. Where flock is missing (Git Bash), an atomic mkdir of $GPU_LOCK.d holding the
#                  owner's pid (+ the job dir in `job`), removed by the job's EXIT trap; a dead owner pid frees it.
#   Start mutex  = $GPU_LOCK.start (flock, fd 8) or $GPU_LOCK.start.d: held only by `job.sh start --gpu`, from the scan until the
#                  job confirmed it holds the reservation.
# Holder record (flock mode): $GPU_LOCK.holder = "<job pid> <job dir>", written by the job after it took the reservation.

HAVE_FLOCK=0
if command -v flock > /dev/null 2>&1; then HAVE_FLOCK=1; fi

# dir_take <dir> <owner pid>: atomic mkdir lock. 0 = taken, 1 = held by a live owner. A dead owner is cleared under a one-shot
# "<dir>.clearing" mkdir and re-read there, so two waiters can neither both clear nor wipe a lock somebody just took. An owner
# pid still missing after ~5 s of retries (the taker died between mkdir and the pid write) counts as dead.
dir_take() {
  local d="$1" me="$2" holder i=0 j=0
  while :; do
    if mkdir "$d" 2> /dev/null; then echo "$me" > "$d/pid"; return 0; fi
    holder="$(cat "$d/pid" 2> /dev/null || true)"
    if [ -n "$holder" ] && kill -0 "$holder" 2> /dev/null; then return 1; fi
    if [ -z "$holder" ] && [ ! -d "$d" ]; then continue; fi   # released meanwhile
    if [ -z "$holder" ]; then
      i=$((i + 1))
      if [ "$i" -le 50 ]; then sleep 0.1; continue; fi
    fi
    if mkdir "$d.clearing" 2> /dev/null; then
      if [ "$(cat "$d/pid" 2> /dev/null || true)" = "$holder" ]; then rm -rf "$d"; fi
      rmdir "$d.clearing" 2> /dev/null || true
    else
      j=$((j + 1))
      if [ "$j" -gt 100 ]; then rm -rf "$d.clearing"; j=0; fi   # a clearer that died
      sleep 0.1
    fi
  done
}
# dir_drop <dir> <owner pid>: removes the lock only when it is still ours.
dir_drop() {
  if [ "$(cat "$1/pid" 2> /dev/null || true)" = "$2" ]; then rm -rf "$1"; fi
}

# Reservation, job side. res_take <pid> <job dir>: 0 = held from now on (until exit), 1 = someone else has it.
res_take() {
  local me="$1" jobdir="$2"
  mkdir -p "$(dirname "$GPU_LOCK")"
  if [ "$HAVE_FLOCK" = 1 ]; then
    exec 9>> "$GPU_LOCK"
    flock -n 9 || { exec 9>&-; return 1; }
    printf '%s %s\n' "$me" "$jobdir" > "$GPU_LOCK.holder"
  else
    dir_take "$GPU_LOCK.d" "$me" || return 1
    printf '%s\n' "$jobdir" > "$GPU_LOCK.d/job"
  fi
}
res_release() {
  local me="$1"
  if [ "$HAVE_FLOCK" = 1 ]; then
    exec 9>&-
    # keep the record while descendants of the job still hold the lock: diagnostic only (it shows which job last held it;
    # res_holder ignores it once its pid is dead)
    if ! res_busy; then
      case "$(cat "$GPU_LOCK.holder" 2> /dev/null || true)" in "$me "*) rm -f "$GPU_LOCK.holder" ;; esac
    fi
  else
    dir_drop "$GPU_LOCK.d" "$me"
  fi
}
# Launcher side: 0 when the reservation is held right now (a stale record of a dead owner is not).
res_busy() {
  if [ "$HAVE_FLOCK" = 1 ]; then
    ( exec 7>> "$GPU_LOCK"; ! flock -n 7 )
  else
    local holder
    [ -d "$GPU_LOCK.d" ] || return 1
    holder="$(cat "$GPU_LOCK.d/pid" 2> /dev/null || true)"
    [ -z "$holder" ] || kill -0 "$holder" 2> /dev/null
  fi
}
# Prints "<pid> <job dir>" of a live job holding the reservation; returns 1 when there is none (a holder that is not a job,
# or a record whose pid is dead).
res_holder() {
  local rec pid job
  if [ "$HAVE_FLOCK" = 1 ]; then
    rec="$(cat "$GPU_LOCK.holder" 2> /dev/null || true)"
    pid="${rec%% *}"; job="${rec#* }"
  else
    pid="$(cat "$GPU_LOCK.d/pid" 2> /dev/null || true)"
    job="$(cat "$GPU_LOCK.d/job" 2> /dev/null || true)"
  fi
  if [ -n "$pid" ] && [ -n "$job" ] && [ "$pid" != "$job" ] && kill -0 "$pid" 2> /dev/null; then
    echo "$pid $job"
  else
    return 1
  fi
}

# Start mutex, launcher side: waits up to $1 seconds; 0 = taken, 1 = timeout. Release with start_unlock.
start_lock() {
  local wait="$1" i=0
  mkdir -p "$(dirname "$GPU_LOCK")"
  if [ "$HAVE_FLOCK" = 1 ]; then
    exec 8>> "$GPU_LOCK.start"
    flock -w "$wait" 8 || { exec 8>&-; return 1; }
  else
    until dir_take "$GPU_LOCK.start.d" "$$"; do
      i=$((i + 1))
      [ "$i" -le $((wait * 10)) ] || return 1
      sleep 0.1
    done
  fi
}
start_unlock() {
  if [ "$HAVE_FLOCK" = 1 ]; then exec 8>&-; else dir_drop "$GPU_LOCK.start.d" "$$"; fi
}
