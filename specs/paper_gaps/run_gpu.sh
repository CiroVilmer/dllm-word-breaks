#!/usr/bin/env bash
# Paper gap GPU runs (H2, H4) on one L4 VM: specs/paper_gaps/preregistration.md, run plan
# vault/30-experiments/2026-12-09-paper-gap-runs-plan.md. HUMAN-RUN, only after Ciro approved the launch.
#
# For each spec in GAPS_SPECS, in order, one at a time:
#   1. bench.py plan --check-prompts (stop unless it prints "no problems");
#   2. bench.py run --max-hours <cap of that spec> --no-report (the stop rule: the session stops
#      after the sample in progress once it has run that long; no automatic rerun);
#   3. the CPU reports: bench.py report, score and aggregate with broken_words@2, rows.
# A failed step stops the script (exit 1) and is logged; nothing is retried. Every step is logged with
# its UTC start, end and exit code in $GAPS_OUT/RUNLOG.md. When every spec is done, writes
# $GAPS_OUT/GPU_DONE. With GAPS_SHUTDOWN=1 it then stops the VM, but only if nvidia-smi lists no
# compute process (another person's job keeps the VM up).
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
  mkdir -p "$OUT"
  [ -f "$RUNLOG" ] || printf '# RUNLOG: paper gap GPU runs\n\nWritten by specs/paper_gaps/run_gpu.sh, not by a person.\n\n' > "$RUNLOG"
fi

now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
log() {
  [ "$DRY" = 1 ] || echo "- $(now) $*" >> "$RUNLOG"
  echo "$(now) run_gpu: $*"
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

fail() { log "STOP: $*"; exit 1; }

# Pre-flight: the GPU is visible and free, and the disk has room for the run directories.
if [ "$DRY" != 1 ]; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader >> "$RUNLOG" 2>&1 \
    || fail "nvidia-smi failed (see the runbook: kernel without its NVIDIA module)"
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2> /dev/null)" ]; then
    fail "the GPU already runs a compute process: not starting"
  fi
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
    printf '\n```\n%s\n```\n\n' "$plan_out" >> "$RUNLOG"
    [ "$rc" = 0 ] && grep -q '^no problems' <<< "$plan_out" || fail "$name: plan did not end with 'no problems' (exit $rc)"
    log "END $name plan exit=0"
  fi

  step "$name run" uv run python scripts/bench.py run "$spec" --max-hours "$hours" --no-report \
    || fail "$name: bench run failed"
  if [ "$DRY" != 1 ]; then
    status_out="$(uv run python scripts/bench.py status "$spec" 2>&1)"
    printf '\n```\n%s\n```\n\n' "$status_out" >> "$RUNLOG"
  fi
  step "$name report" uv run python scripts/bench.py report "$spec" || fail "$name: report failed"
  step "$name bw-score" uv run python scripts/bench.py score "$spec" --metric broken_words@2 \
    || fail "$name: broken_words@2 scoring failed"
  step "$name bw-aggregate" uv run python scripts/bench.py aggregate "$spec" --metric broken_words@2 \
    || fail "$name: broken_words@2 aggregate failed"
  step "$name rows" uv run python scripts/bench.py rows "$spec" || fail "$name: rows failed"
done

if [ "$DRY" = 1 ]; then echo "DRY RUN: would write $OUT/GPU_DONE"; exit 0; fi
log "GPU_DONE: every spec ran and was reported"
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/GPU_DONE"

if [ "$SHUTDOWN" = 1 ]; then
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2> /dev/null)" ]; then
    log "not stopping the VM: another compute process is on the GPU"
  else
    log "stopping the VM"
    sudo shutdown -h now
  fi
fi
