#!/usr/bin/env bash
# ft-es S2 CPU prep on fs-l4 (run as franco). Updates the worktree to main, installs the full
# prompt set, plans the generation spec and runs `ft_data.py audit` once on the pilot run.
set -u
L=/home/franco/ftes-logs
mkdir -p "$L"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L/s2-prep.log"; }
cd /home/franco/dllm-planners || exit 1
say "franco checkout HEAD $(git rev-parse --short HEAD), status lines: $(git status --porcelain --untracked-files=no | wc -l)"
git fetch /tmp/ftes.bundle cv/exp-ft-es-data:refs/remotes/bundle/ftes-data 2>&1 | tail -2
cd /home/franco/dllm-ft-es || exit 1
say "worktree before: $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD), dirty lines: $(git status --porcelain --untracked-files=no | wc -l)"
OLD=$(git rev-parse HEAD)
git checkout -b cv/exp-ft-es-data refs/remotes/bundle/ftes-data 2>&1 | tail -1
say "worktree after: $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
if git diff --quiet "$OLD" HEAD -- uv.lock pyproject.toml; then
  say "uv.lock and pyproject unchanged since $OLD: no uv sync"
else
  say "uv.lock or pyproject changed: uv sync --locked"
  /home/franco/.local/bin/uv sync --locked 2>&1 | tail -3
fi
mkdir -p datasets/ft-es
cp /tmp/prompts-v1.jsonl /tmp/prompts-v1.counts.json datasets/ft-es/
say "prompts-v1 sha256 $(sha256sum datasets/ft-es/prompts-v1.jsonl | cut -d' ' -f1) lines $(wc -l < datasets/ft-es/prompts-v1.jsonl)"
git check-ignore -q datasets/ft-es/prompts-v1.jsonl && say "datasets/ft-es is gitignored" || say "WARNING: datasets/ft-es not ignored"
export PYTHONWARNINGS=ignore::FutureWarning
PY=.venv/bin/python
say "bench plan --check-prompts"
$PY scripts/bench.py plan configs/experiments/ft-es-gen.yaml --check-prompts > "$L/s2-plan.txt" 2>&1
say "plan exit=$?"
say "pilot audit export"
rm -rf datasets/ft-es/audit-pilot-v1 datasets/ft-es/audit-pilot-v1-key
$PY scripts/ft_data.py audit --run runs/ft-es-gen-pilot-nemotron-labs-diffusion-3b-ar-ar-b32-s0 \
  --dataset datasets/ft-es/prompts-pilot-v1.jsonl --out-dir datasets/ft-es/audit-pilot-v1 \
  --key-dir datasets/ft-es/audit-pilot-v1-key > "$L/s2-audit-pilot.txt" 2>&1
say "pilot audit exit=$?"
say "disk: $(df -h /home/franco | tail -1)"
say "gpu: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader)"
say "prep done"
