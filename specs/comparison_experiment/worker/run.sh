#!/usr/bin/env bash
# Launcher of the autonomous comparison worker (run it on the L4 VM, in tmux, from a plain terminal):
#   bash specs/comparison_experiment/worker/run.sh                              experiment 1 (Fast-dLLM v2, checkpoints 0..4)
#   WORKER_EXPERIMENT=nemotron bash specs/comparison_experiment/worker/run.sh   experiment 2 (Nemotron, checkpoints 1..2)
# The experiment roots (results root, prompt, checkpoint list, allowlist, gates) are in experiments.sh.
# It picks the first checkpoint of the root without DONE, enforces the HUMAN_APPROVED gate of the previous one, checks the
# environment, records launch-env.txt and starts `claude -p` with the root's prompt. Runbook: vault/55-runbooks/runbook-gcp-l4.md.
# Pinned (ADR / launch-readiness decision 9, 2026-11-08): model claude-opus-5-5, effort xhigh, no fallback model.
# Auth is ANTHROPIC_API_KEY (required). Test hooks: WORKER_CLAUDE_BIN (stub claude), WORKER_MIN_DISK_GB (default 40).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
W=specs/comparison_experiment/worker
# shellcheck source=experiments.sh
. "$HERE/experiments.sh"
worker_experiment || exit 1
# claude, the agent's Bash calls, job.sh and the ticker inherit the root.
WORKER_EXPERIMENT="$EXP_NAME"
export WORKER_EXPERIMENT
MODEL=claude-opus-5-5
EFFORT=xhigh
CLAUDE_BIN="${WORKER_CLAUDE_BIN:-claude}"
# 40 GB: about 77 GB were free on the VM before the Qwen download (measured 2026-11-09), and ~15 GB more went since.
MIN_DISK_GB="${WORKER_MIN_DISK_GB:-40}"

# uv installs to ~/.local/bin, which a non-interactive shell does not have on PATH.
export PATH="$HOME/.local/bin:$PATH"
# Subprocess credential scrubbing stays OFF on purpose. With CLAUDE_CODE_SUBPROCESS_ENV_SCRUB=1, Claude Code 2.1.319 requires
# bubblewrap + socat, forces the permission mode to default and runs every Bash call in a sandbox (measured on the VM,
# 2026-11-09 canary); the detached GPU jobs of job.sh, the uv and HF caches and the GPU itself would then sit inside that
# sandbox, which was never tested. The key is protected instead by: a key file outside the repo (chmod 600), deny rules on
# reading it, .env, env and printenv, and a spend-capped key that is rotated after the run.
export CLAUDE_CODE_SUBPROCESS_ENV_SCRUB=0
# Optional spend cap for the claude session (API billing): WORKER_MAX_BUDGET_USD=<dollars>.
BUDGET_ARGS=()
if [ -n "${WORKER_MAX_BUDGET_USD:-}" ]; then BUDGET_ARGS=(--max-budget-usd "$WORKER_MAX_BUDGET_USD"); fi

[ -z "${CLAUDECODE:-}" ] || { echo "Run this from a plain terminal, not from inside Claude Code."; exit 1; }
# The key lives outside the repo (WORKER_KEY_FILE, default ~/.config/dllm-worker/anthropic.env, chmod 600), so no command
# run inside the checkout reads it by accident; the repo .env is a fallback only.
KEY_FILE="${WORKER_KEY_FILE:-$HOME/.config/dllm-worker/anthropic.env}"
for f in "$KEY_FILE" .env; do
  if [ -z "${ANTHROPIC_API_KEY:-}" ] && [ -f "$f" ]; then
    # Only this one variable is read: the launcher does not source the whole file.
    ANTHROPIC_API_KEY="$(grep -E '^ANTHROPIC_API_KEY=' "$f" | tail -n 1 | cut -d= -f2- | tr -d "\"'\r" || true)"
    export ANTHROPIC_API_KEY
  fi
done
[ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "ANTHROPIC_API_KEY is not set: the worker authenticates with it (export it or put it in .env)."; exit 1; }

# Checkpoint: the first of the root's list without DONE; PREV_N is the one before it in the list.
N=""
PREV_N=""
for i in $EXP_CHECKPOINTS; do
  if [ ! -f "$EXP_RESULTS/checkpoint-$i/DONE" ]; then N="$i"; break; fi
  PREV_N="$i"
done
if [ -z "$N" ]; then
  if [ "$EXP_NAME" = comparison ]; then echo "All checkpoints (0..4) are DONE: nothing to launch."
  else echo "All checkpoints ($EXP_CHECKPOINTS) of experiment $EXP_NAME are DONE: nothing to launch."; fi
  exit 0
fi
# Files a human fills before any launch of this root (placeholders of the prompt, the preregistration's open fields).
for f in $EXP_FILLED; do
  [ -f "$f" ] || { echo "Launch refused: $f is missing."; exit 1; }
  for marker in HUMAN-FILL TO-CONFIRM; do
    if grep -q "$marker" "$f"; then
      echo "Launch refused: $f still contains $marker placeholders; a human fills them before the first launch."
      exit 1
    fi
  done
done
if [ -z "$PREV_N" ] && [ -n "$EXP_FIRST_GATE" ] && [ ! -f "$EXP_FIRST_GATE" ]; then
  echo "Checkpoint $N refused: $EXP_FIRST_GATE does not exist (a human creates it after reviewing the smoke)."
  exit 1
fi
if [ -n "$PREV_N" ]; then
  PREV="$EXP_RESULTS/checkpoint-$PREV_N"
  if [ ! -f "$PREV/HUMAN_APPROVED" ]; then
    echo "Checkpoint $N is waiting: $PREV/HUMAN_APPROVED does not exist (a human creates it after review)."
    exit 0
  fi
  # The worker cannot write HUMAN_APPROVED with Write/Edit, but allowed commands take output flags (--json, --out-csv, ...).
  # So the file counts only if it is newer than the end of the previous launch and of every job of that checkpoint, and no
  # job of that checkpoint is still running (a job that ends after the launch could write it).
  mtime_of() { stat -c %Y "$1" 2> /dev/null || stat -f %m "$1"; }
  APPROVED_AT="$(mtime_of "$PREV/HUMAN_APPROVED")"
  LAUNCH_END_TS="$(grep -E ' LAUNCH END ' "$PREV/RUNLOG.md" 2> /dev/null | tail -n 1 | awk '{print $2}' || true)"
  if [ -z "$LAUNCH_END_TS" ]; then
    echo "Checkpoint $N refused: $PREV/RUNLOG.md has no 'LAUNCH END' line, so HUMAN_APPROVED cannot be dated against the launch. Check the previous launch, append '- <ISO UTC> LAUNCH END exit=manual' to RUNLOG.md and re-create HUMAN_APPROVED."
    exit 1
  fi
  LAUNCH_END_EPOCH="$(date -u -d "$LAUNCH_END_TS" +%s)"
  LATEST="$LAUNCH_END_EPOCH"
  for e in "$PREV"/jobs/*/end_epoch; do
    [ -f "$e" ] || continue
    [ "$(cat "$e")" -le "$LATEST" ] || LATEST="$(cat "$e")"
  done
  if [ "$APPROVED_AT" -le "$LATEST" ]; then
    echo "Checkpoint $N refused: $PREV/HUMAN_APPROVED is not newer than the end of that checkpoint's last launch or job ($(date -u -d "@$LATEST" +%Y-%m-%dT%H:%M:%SZ)); a human must create it after reading the results."
    exit 1
  fi
  # Other human files of the previous checkpoint (experiment 2: L2R_DECISION.md), dated the same way.
  for f in $EXP_PREV_FILES; do
    if [ ! -f "$PREV/$f" ]; then
      echo "Checkpoint $N refused: $PREV/$f does not exist (a human writes it after reading the results)."
      exit 1
    fi
    if [ "$(mtime_of "$PREV/$f")" -le "$LATEST" ]; then
      echo "Checkpoint $N refused: $PREV/$f is not newer than the end of that checkpoint's last launch or job ($(date -u -d "@$LATEST" +%Y-%m-%dT%H:%M:%SZ)); a human must write it after reading the results."
      exit 1
    fi
    # A decision file holds exactly one directive line `<key>: <value>` (experiment 2: `l2r: run` or `l2r: skip`): both
    # directives, none, or one with another value or spelling is refused, not guessed. Every line that starts with the key counts.
    if [ -n "$EXP_DECISION_FILE" ] && [ "$f" = "$EXP_DECISION_FILE" ]; then
      DIRECTIVES="$(tr -d '\r' < "$PREV/$f" | grep -Ei "^[[:space:]]*${EXP_DECISION_KEY}[[:space:]]*:" || true)"
      N_DIRECTIVES=0
      [ -z "$DIRECTIVES" ] || N_DIRECTIVES="$(printf '%s\n' "$DIRECTIVES" | wc -l | tr -d '[:space:]')"
      if [ "$N_DIRECTIVES" -ne 1 ] || ! printf '%s\n' "$DIRECTIVES" | grep -Eq "^${EXP_DECISION_KEY}: (${EXP_DECISION_VALUES})$"; then
        echo "Checkpoint $N refused: $PREV/$f must hold exactly one directive line '${EXP_DECISION_KEY}: <value>' with value one of ${EXP_DECISION_VALUES}, alone on its line, lowercase (found $N_DIRECTIVES line(s) starting with '${EXP_DECISION_KEY}:', or its value is not valid). A human fixes the file."
        exit 1
      fi
    fi
  done
  PREV_RUNNING="$(WORKER_STATUS_CHECKPOINT=$PREV_N bash "$W/job.sh" status 2> /dev/null | grep ' RUNNING ' || true)"
  if [ -n "$PREV_RUNNING" ]; then
    echo "Checkpoint $N refused: jobs of checkpoint $PREV_N are still running: $PREV_RUNNING"
    exit 1
  fi
fi
CK="$EXP_RESULTS/checkpoint-$N"

# Environment.
command -v "$CLAUDE_BIN" > /dev/null 2>&1 || { echo "claude binary not found ($CLAUDE_BIN)."; exit 1; }
command -v nvidia-smi > /dev/null 2>&1 && nvidia-smi > /dev/null 2>&1 || { echo "nvidia-smi is missing or fails: no GPU."; exit 1; }
command -v uv > /dev/null 2>&1 || { echo "uv not found."; exit 1; }
FREE_GB=$(( $(df -Pk . | awk 'NR==2 {print $4}') / 1048576 ))
[ "$FREE_GB" -ge "$MIN_DISK_GB" ] || { echo "Free disk is ${FREE_GB} GB, need at least ${MIN_DISK_GB} GB."; exit 1; }
# The files this checkpoint needs on disk (experiments.sh: exp_required_files; experiment 1: the gated FLORES+ file).
for req in $(exp_required_files "$N"); do
  # shellcheck disable=SC2086  # the entries are globs on purpose
  ls $req > /dev/null 2>&1 && continue
  case "$req" in
    datasets/gated/flores-plus-devtest-v1*)
      echo "$req is missing. Put HF_TOKEN (with FLORES+ access) in .env and run: set -a; . ./.env; set +a; uv run python scripts/build_benchmarks.py build flores-plus-devtest" ;;
    datasets/ft-es/*|artifacts/*)
      echo "$req is missing (checkpoint $N needs it). Copy it from the training machine after S3 (artifacts/ft-es/, and datasets/ft-es/val-v1.jsonl with its .sha256 sidecar)." ;;
    datasets/*) echo "$req is missing (checkpoint $N needs it). Build it with: uv run python scripts/build_benchmarks.py build" ;;
    *) echo "$req is missing (checkpoint $N needs it; it comes from the earlier checkpoint's items rows: uv run python scripts/bench.py rows <spec>)." ;;
  esac
  exit 1
done
[ -n "$(find .cache/hunspell -type f 2> /dev/null | head -n 1)" ] || {
  echo ".cache/hunspell has no dictionaries. Run: uv run python scripts/fetch_dictionaries.py"
  exit 1
}

# Lock: one worker per checkout and experiment root (experiment 1: .worker_state/lock).
mkdir -p "$EXP_STATE"
if [ -f "$EXP_STATE/lock" ] && kill -0 "$(cat "$EXP_STATE/lock")" 2> /dev/null; then
  echo "Another worker is running (pid $(cat "$EXP_STATE/lock"))."
  exit 1
fi
echo $$ > "$EXP_STATE/lock"
echo "$N" > "$EXP_STATE/checkpoint"
mkdir -p "$CK"

new_uuid() {
  if [ -r /proc/sys/kernel/random/uuid ]; then cat /proc/sys/kernel/random/uuid
  elif command -v uuidgen > /dev/null 2>&1; then uuidgen | tr 'A-Z' 'a-z'
  elif command -v python3 > /dev/null 2>&1; then python3 -c "import uuid; print(uuid.uuid4())"
  elif command -v python > /dev/null 2>&1; then python -c "import uuid; print(uuid.uuid4())"
  else uv run --no-project python -I -c "import uuid; print(uuid.uuid4())"
  fi
}
sha_of() { if command -v sha256sum > /dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }

TS="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_TAG=""
[ "$EXP_NAME" = comparison ] || RUN_TAG="$EXP_NAME-"
OUT="runs/worker/$TS-${RUN_TAG}ckpt-$N"
mkdir -p "$OUT"
SID="$(new_uuid)"
DIRTY=false
[ -z "$(git status --porcelain 2> /dev/null)" ] || DIRTY=true
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  [ "$EXP_NAME" = comparison ] || echo "experiment: $EXP_NAME"
  echo "checkpoint: $N"
  echo "commit: $(git rev-parse HEAD 2> /dev/null || echo unknown)"
  echo "dirty: $DIRTY"
  echo "claude_version: $("$CLAUDE_BIN" --version 2> /dev/null || echo unknown)"
  echo "uv: $(command -v uv)"
  echo "model: $MODEL"
  echo "effort: $EFFORT"
  echo "max_budget_usd: ${WORKER_MAX_BUDGET_USD:-none}"
  echo "settings_sha256: $(sha_of "$EXP_DIR/settings.json")"
  echo "session_id: $SID"
  echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2> /dev/null | head -n 1)"
} | tee -a "$CK/launch-env.txt"

TPID=""
CPID=""
cleanup() {
  local code="$1"
  [ -z "$TPID" ] || kill "$TPID" 2> /dev/null || true
  printf -- '- %s LAUNCH END exit=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$code" >> "$CK/RUNLOG.md"
  mkdir -p "$OUT/trace"
  cp -r "$HOME"/.claude/projects/*/"$SID".jsonl "$HOME"/.claude/projects/*/"$SID" "$OUT/trace/" 2> /dev/null || true
  echo "Launch ended with exit $code. Session: $OUT/session.jsonl"
  local running
  running="$(bash "$W/job.sh" status 2> /dev/null | grep ' RUNNING ' || true)"
  [ -z "$running" ] || { echo "Jobs still running (not killed):"; echo "$running"; }
  rm -f "$EXP_STATE/lock"
}
on_signal() { [ -z "$CPID" ] || kill "$CPID" 2> /dev/null || true; cleanup 143; exit 143; }
trap on_signal TERM INT HUP

bash "$W/ticker.sh" > /dev/null 2>&1 &
TPID=$!

APPEND="$(tr -d '\r' < "$W/append-system-prompt.md")
This launch runs checkpoint $N; output folder $CK/"
PROMPT="$(tr -d '\r' < "$EXP_PROMPT")"

set +e
# BASH_DEFAULT_TIMEOUT_MS matters: without it a Bash call is cut at 120 s, before `job.sh wait` (840 s) returns.
BASH_DEFAULT_TIMEOUT_MS=1200000 BASH_MAX_TIMEOUT_MS=1200000 "$CLAUDE_BIN" -p \
  --settings "$EXP_DIR/settings.json" \
  --setting-sources project --strict-mcp-config \
  --agents "$EXP_DIR/agent.json" --agent experiment-worker \
  --model "$MODEL" --effort "$EFFORT" \
  --permission-mode dontAsk   "${BUDGET_ARGS[@]}" \
  --session-id "$SID" \
  --output-format stream-json --verbose \
  --append-system-prompt "$APPEND" \
  "$PROMPT" < /dev/null > "$OUT/session.jsonl" 2> "$OUT/stderr.log" &
CPID=$!
wait "$CPID"
CODE=$?
set -e
cleanup "$CODE"
exit "$CODE"
