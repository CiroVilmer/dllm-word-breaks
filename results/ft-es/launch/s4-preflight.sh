#!/usr/bin/env bash
# Read-only preflight of the ft-es evaluation worker on fs-l4: the checks run.sh makes before checkpoint 1
# (specs/comparison_experiment/worker/run.sh, experiments.sh), without launching anything and without writing
# under results/, plus `bench.py plan` on every ft-es spec (preregistration §9). Run as franco in ~/dllm-ft-es.
# Prints PASS / FAIL / INFO per check and exits 1 if any check fails. MIN_DISK_GB (default 40, run.sh's default)
# is the floor the launch will use (WORKER_MIN_DISK_GB). CKPT (default 1) is the checkpoint to launch; for
# CKPT > 1 it also checks the previous checkpoint's DONE and its HUMAN_APPROVED, newer than its LAUNCH END.
set -u
cd /home/franco/dllm-ft-es || exit 1
export PATH="$HOME/.local/bin:$PATH"
MIN_DISK_GB="${MIN_DISK_GB:-40}"
CKPT="${CKPT:-1}"
fail=0
ok() { echo "PASS $*"; }
bad() { echo "FAIL $*"; fail=1; }
info() { echo "INFO $*"; }
export WORKER_EXPERIMENT=ft-es
# shellcheck source=/dev/null
. specs/comparison_experiment/worker/experiments.sh
worker_experiment || { echo "FAIL worker_experiment ft-es"; exit 1; }
info "checkout $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD), dirty lines $(git status --porcelain --untracked-files=no | wc -l)"
for f in $EXP_FILLED; do
  if [ ! -f "$f" ]; then bad "missing $f"
  elif grep -q -e HUMAN-FILL -e TO-CONFIRM "$f"; then bad "$f still has HUMAN-FILL or TO-CONFIRM"
  else ok "$f has no placeholders"; fi
done
[ -f "$EXP_FIRST_GATE" ] && ok "$EXP_FIRST_GATE exists" || bad "$EXP_FIRST_GATE is missing (a human creates it)"
CK="$EXP_RESULTS/checkpoint-$CKPT"
[ -e "$CK/DONE" ] && bad "$CK/DONE already exists" || ok "checkpoint-$CKPT not done"
[ -e "$CK/RUNLOG.md" ] && info "checkpoint-$CKPT RUNLOG.md exists: $(wc -l < "$CK/RUNLOG.md") lines" || info "no checkpoint-$CKPT RUNLOG.md yet"
if [ "$CKPT" -gt 1 ]; then
  PREV="$EXP_RESULTS/checkpoint-$((CKPT - 1))"
  [ -f "$PREV/DONE" ] && ok "$PREV/DONE exists" || bad "$PREV/DONE is missing"
  le=$(grep -E ' LAUNCH END ' "$PREV/RUNLOG.md" 2> /dev/null | tail -n 1 | awk '{print $2}')
  if [ ! -f "$PREV/HUMAN_APPROVED" ]; then bad "$PREV/HUMAN_APPROVED is missing (a human creates it)"
  elif [ -z "$le" ]; then bad "$PREV/RUNLOG.md has no LAUNCH END"
  elif [ "$(stat -c %Y "$PREV/HUMAN_APPROVED")" -gt "$(date -u -d "$le" +%s)" ]; then ok "$PREV/HUMAN_APPROVED is newer than its LAUNCH END ($le)"
  else bad "$PREV/HUMAN_APPROVED is not newer than its LAUNCH END ($le)"; fi
fi
for req in $(exp_required_files "$CKPT"); do
  # shellcheck disable=SC2086
  ls $req > /dev/null 2>&1 && ok "required $req" || bad "required $req is missing"
done
for s in datasets/ft-es/val-v1.jsonl; do
  want=$(cut -d' ' -f1 "$s.sha256" 2> /dev/null); have=$(sha256sum "$s" | cut -d' ' -f1)
  [ -n "$want" ] && [ "$want" = "$have" ] && ok "$s matches its sidecar" || bad "$s does not match its sidecar"
done
[ -n "$(find .cache/hunspell -type f 2> /dev/null | head -n 1)" ] && ok ".cache/hunspell has dictionaries" || bad ".cache/hunspell is empty"
command -v claude > /dev/null 2>&1 && ok "claude $(claude --version 2>&1 | head -n 1)" || bad "claude not on PATH"
command -v uv > /dev/null 2>&1 && ok "uv $(command -v uv)" || bad "uv not on PATH"
nvidia-smi > /dev/null 2>&1 && ok "nvidia-smi: $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)" || bad "nvidia-smi fails"
# The launcher's precedence (run.sh): the environment, then WORKER_KEY_FILE (default
# ~/.config/dllm-worker/anthropic.env), then the repo .env; quotes and CR stripped; must be non-empty.
key_src=""
if [ -n "${ANTHROPIC_API_KEY:-}" ]; then key_src="environment"
else
  for f in "${WORKER_KEY_FILE:-$HOME/.config/dllm-worker/anthropic.env}" .env; do
    [ -f "$f" ] || continue
    v="$(grep -E '^ANTHROPIC_API_KEY=' "$f" | tail -n 1 | cut -d= -f2- | tr -d "\"'\r" || true)"
    if [ -n "$v" ]; then key_src="$f"; break; fi
  done
  unset v
fi
[ -n "$key_src" ] && ok "ANTHROPIC_API_KEY found (from $key_src; value not printed)" || bad "no non-empty ANTHROPIC_API_KEY where run.sh looks"
FREE_GB=$(( $(df -Pk . | awk 'NR==2 {print $4}') / 1048576 ))
[ "$FREE_GB" -ge "$MIN_DISK_GB" ] && ok "free disk ${FREE_GB} GB >= ${MIN_DISK_GB}" || bad "free disk ${FREE_GB} GB < ${MIN_DISK_GB} (run.sh refuses unless WORKER_MIN_DISK_GB is lowered)"
if [ -f "$EXP_STATE/lock" ] && kill -0 "$(cat "$EXP_STATE/lock")" 2> /dev/null; then bad "a worker holds $EXP_STATE/lock"; else ok "no live worker lock"; fi
snap=$(ls -d "$HOME"/.cache/huggingface/hub/models--nvidia--Nemotron-Labs-Diffusion-3B/snapshots/0d51902d* 2> /dev/null | head -n 1)
[ -n "$snap" ] && ok "pinned Nemotron snapshot in the HF cache" || bad "pinned Nemotron snapshot missing (jobs run with HF_HUB_OFFLINE=1)"
export PYTHONWARNINGS=ignore::FutureWarning
for spec in configs/experiments/ft-es-*.yaml; do
  out=$(HF_HUB_OFFLINE=1 .venv/bin/python scripts/bench.py plan "$spec" 2>&1)
  if echo "$out" | grep -q '^no problems'; then ok "bench plan $spec: $(echo "$out" | grep -E '^cells ' | head -n 1)"
  else bad "bench plan $spec:"; echo "$out" | grep -v -E '^ *$' | tail -n 8 | sed 's/^/    /'; fi
done
echo "preflight: $([ $fail -eq 0 ] && echo ALL PASS || echo FAILURES)"
exit $fail
