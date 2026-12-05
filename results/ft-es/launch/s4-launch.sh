#!/usr/bin/env bash
# Launch the ft-es evaluation worker on fs-l4 (run as franco, after s4-update.sh and a passing
# s4-preflight.sh). Starts two tmux sessions: `ftes-worker` (run.sh with WORKER_EXPERIMENT=ft-es)
# and `ftes-autostop` (autostop-ftes.sh for the checkpoint run.sh picks). Ciro approved the launch on
# 2026-12-04 with WORKER_MAX_BUDGET_USD and WORKER_MIN_DISK_GB below (passed in by the caller).
set -euo pipefail
: "${WORKER_MAX_BUDGET_USD:?set WORKER_MAX_BUDGET_USD}"
: "${WORKER_MIN_DISK_GB:?set WORKER_MIN_DISK_GB}"
CKPT="${AUTOSTOP_CHECKPOINT:-1}"
REPO=/home/franco/dllm-ft-es
L=/home/franco/ftes-logs
mkdir -p "$L"
cd "$REPO"
if tmux has-session -t ftes-worker 2> /dev/null; then echo "tmux session ftes-worker exists: not launching"; exit 1; fi
tmux new -d -s ftes-worker "cd $REPO && export PATH=\$HOME/.local/bin:\$PATH WORKER_EXPERIMENT=ft-es WORKER_MAX_BUDGET_USD=$WORKER_MAX_BUDGET_USD WORKER_MIN_DISK_GB=$WORKER_MIN_DISK_GB && bash specs/comparison_experiment/worker/run.sh 2>&1 | tee -a $L/s4-run.out"
sleep 20
tmux has-session -t ftes-autostop 2> /dev/null || tmux new -d -s ftes-autostop "AUTOSTOP_CHECKPOINT=$CKPT bash $REPO/results/ft-es/launch/autostop-ftes.sh 2>&1 | tee -a $L/s4-autostop.log"
echo "launched at $(date -u +%FT%TZ): budget ${WORKER_MAX_BUDGET_USD} USD, min disk ${WORKER_MIN_DISK_GB} GB, autostop checkpoint $CKPT"
tmux ls
tail -n 20 "$L/s4-run.out" || true
