#!/usr/bin/env bash
# Paper gap GPU runs (H2, H4) on one L4 VM: specs/paper_gaps/preregistration.md, run plan
# vault/30-experiments/2026-12-09-paper-gap-runs-plan.md. HUMAN-RUN, only after Ciro approved the launch.
#
# For each spec in GAPS_SPECS, in order, one at a time:
#   1. bench.py plan --check-prompts (stop unless it prints "no problems");
#   2. bench.py run --max-hours <cap of that spec> --no-report (the stop rule: the session stops
#      after the sample in progress once it has run that long; no automatic rerun);
#   3. bench.py status must report every sample done (a session stopped by --max-hours, or a cell
#      skipped after an out-of-memory error, exits 0 but leaves samples missing): otherwise stop;
#   4. the CPU reports: bench.py report, score (Zipf tau 1.5 and 2.0) and aggregate with broken_words@2, rows.
# A failed step stops the script (exit 1) and is logged; nothing is retried. Every step is logged with
# its UTC start, end and exit code in $GAPS_OUT/RUNLOG.md; a failed write to the log also stops it.
# A real launch first removes an old $GAPS_OUT/GPU_DONE; the marker is written again (atomically) only
# when every spec is done and reported. With GAPS_SHUTDOWN=1 it then stops the VM, but only if
# nvidia-smi answers and lists no compute process (another person's job keeps the VM up).
#
# Usage, on the VM, from the repo root, inside tmux:
#   GAPS_SPECS="gap-h2-mgsm:0.6 gap-h4-nemo-mgsm5:2.5" GAPS_SHUTDOWN=1 bash specs/paper_gaps/run_gpu.sh
# Each entry is <spec name under configs/experiments>:<max hours of its bench run>.
# GAPS_DRY_RUN=1 prints the commands instead of running them (no GPU, no model).
set -uo pipefail

SPECS="${GAPS_SPECS:?set GAPS_SPECS, e.g. \"gap-h2-mgsm:0.6 gap-h4-nemo-mgsm5:2.5\"}"
OUT="${GAPS_OUT:-results/paper-gaps}"
DRY="${GAPS_DRY_RUN:-0}"
SHUTDOWN="${GAPS_SHUTDOWN:-0}"
export PATH="$HOME/.local/bin:$PATH"

RUNLOG="$OUT/RUNLOG.md"
if [ "$DRY" != 1 ]; then
  mkdir -p "$OUT" || exit 1
  # First thing of a real launch: an old completion marker must never outlive a failed pre-flight.
  rm -f "$OUT/GPU_DONE" || { echo "cannot remove an old $OUT/GPU_DONE" >&2; exit 1; }
  if [ ! -f "$RUNLOG" ]; then
    printf '# RUNLOG: paper gap GPU runs\n\nWritten by specs/paper_gaps/run_gpu.sh, not by a person.\n\n' > "$RUNLOG" \
      || { echo "cannot write $RUNLOG" >&2; exit 1; }
  fi
fi

now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
# log <text>: print it and append it to the log; a failed append stops the script.
log() {
  echo "$(now) run_gpu: $*"
  if [ "$DRY" != 1 ] && ! echo "- $(now) $*" >> "$RUNLOG"; then
    echo "$(now) run_gpu: cannot write $RUNLOG: stopping" >&2
    exit 1
  fi
}
# log_block <text>: append a fenced block to the log; a failed append stops the script.
log_block() {
  if ! printf '\n```\n%s\n```\n\n' "$1" >> "$RUNLOG"; then
    echo "$(now) run_gpu: cannot write $RUNLOG: stopping" >&2
    exit 1
  fi
}
fail() { log "STOP: $*"; exit 1; }

# gpu_state: prints "idle" only if nvidia-smi answers and lists no compute process, "busy" if it lists
# one, "unknown" if the query fails. Only "idle" lets the script start work or stop the VM.
gpu_state() {
  local out
  if ! out="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>&1)"; then
    echo unknown
  elif [ -n "$out" ]; then
    echo busy
  else
    echo idle
  fi
}

# step <label> <command...>: run (or print) one command, log START/END and its exit code.
step() {
  local label="$1"; shift
  if [ "$DRY" = 1 ]; then echo "DRY RUN [$label]: $*"; return 0; fi
  log "START $label: $*"
  local t0=$SECONDS
  "$@"
  local rc=$?
  log "END $label exit=$rc elapsed=$((SECONDS - t0))s"
  return "$rc"
}

# Pre-flight: the GPU answers and is free; an old completion marker is removed.
if [ "$DRY" != 1 ]; then
  gpu_info="$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1)" \
    || fail "nvidia-smi failed (see the runbook: kernel without its NVIDIA module): $gpu_info"
  log "gpu: $gpu_info"
  state="$(gpu_state)"
  [ "$state" = idle ] || fail "GPU state is '$state' (a compute process, or a failed query): not starting"
  log "launch: commit $(git rev-parse HEAD), dirty=$(git status --porcelain --untracked-files=no | wc -l), free disk $(df -h . | awk 'NR == 2 {print $4}')"
fi

for entry in $SPECS; do
  name="${entry%%:*}"
  hours="${entry#*:}"
  [ "$name" != "$entry" ] && [ -n "$hours" ] || fail "bad GAPS_SPECS entry '$entry' (want <spec>:<max hours>)"
  spec="configs/experiments/$name.yaml"
  [ -f "$spec" ] || fail "missing $spec"

  if [ "$DRY" = 1 ]; then
    echo "DRY RUN [$name plan]: uv run python scripts/bench.py plan $spec --check-prompts"
  else
    log "START $name plan"
    plan_out="$(uv run python scripts/bench.py plan "$spec" --check-prompts 2>&1)"
    rc=$?
    log_block "$plan_out"
    [ "$rc" = 0 ] && grep -q '^no problems' <<< "$plan_out" || fail "$name: plan did not end with 'no problems' (exit $rc)"
    log "END $name plan exit=0"
  fi

  step "$name run" uv run python scripts/bench.py run "$spec" --max-hours "$hours" --no-report \
    || fail "$name: bench run failed"

  if [ "$DRY" = 1 ]; then
    echo "DRY RUN [$name status]: uv run python scripts/bench.py status $spec (every sample done, else stop)"
  else
    status_out="$(uv run python scripts/bench.py status "$spec" 2>&1)"
    rc=$?
    log_block "$status_out"
    [ "$rc" = 0 ] || fail "$name: bench status failed (exit $rc)"
    totals="$(tail -n 1 <<< "$status_out")"
    re='^done ([0-9]+)/([0-9]+) samples$'
    if ! [[ "$totals" =~ $re ]] || [ "${BASH_REMATCH[1]}" != "${BASH_REMATCH[2]}" ] || [ "${BASH_REMATCH[2]}" = 0 ]; then
      fail "$name: incomplete decode ('$totals'): no report is written"
    fi
    log "$name: every sample done ($totals)"
  fi

  step "$name report" uv run python scripts/bench.py report "$spec" || fail "$name: report failed"
  step "$name bw-score" uv run python scripts/bench.py score "$spec" --metric broken_words@2 --taus 1.5,2.0 \
    || fail "$name: broken_words@2 scoring failed"
  step "$name bw-aggregate" uv run python scripts/bench.py aggregate "$spec" --metric broken_words@2 \
    || fail "$name: broken_words@2 aggregate failed"
  step "$name rows" uv run python scripts/bench.py rows "$spec" || fail "$name: rows failed"
done

if [ "$DRY" = 1 ]; then echo "DRY RUN: would write $OUT/GPU_DONE"; exit 0; fi
log "GPU_DONE: every spec ran and was reported"
{ date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/GPU_DONE.tmp" && mv -f "$OUT/GPU_DONE.tmp" "$OUT/GPU_DONE"; } \
  || fail "cannot write $OUT/GPU_DONE"

if [ "$SHUTDOWN" = 1 ]; then
  state="$(gpu_state)"
  if [ "$state" != idle ]; then
    log "not stopping the VM: GPU state is '$state'"
  else
    log "stopping the VM"
    sudo shutdown -h now
  fi
fi
