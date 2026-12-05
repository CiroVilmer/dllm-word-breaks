#!/usr/bin/env bash
# Put the ft-es worktree on fs-l4 (~/dllm-ft-es) on the main branch brought by /tmp/main.bundle, for the
# evaluation worker (S4). Run as franco. Franco's checkout ~/dllm-planners only gets a new remote ref.
# The worktree cannot check out `main` itself while another worktree has it, so it uses cv/ftes-eval.
# Moves the untracked S1 probe spec out of configs/experiments/ (it is recorded in results/ft-es/smoke/).
# Any failed step stops the script with a non-zero exit; it ends by checking HEAD against the bundle.
set -euo pipefail
L=/home/franco/ftes-logs
mkdir -p "$L"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L/s4-update.log"; }
trap 'say "FAILED at line $LINENO (exit $?)"' ERR
[ -f /tmp/main.bundle ] || { say "FAILED: /tmp/main.bundle is missing"; exit 1; }
cd /home/franco/dllm-planners
git bundle verify /tmp/main.bundle > /dev/null
git fetch /tmp/main.bundle +main:refs/remotes/bundle/main-s4
WANT=$(git rev-parse refs/remotes/bundle/main-s4)
cd /home/franco/dllm-ft-es
say "before: $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD), dirty lines $(git status --porcelain --untracked-files=no | wc -l)"
OLD=$(git rev-parse HEAD)
git checkout -B cv/ftes-eval refs/remotes/bundle/main-s4
HAVE=$(git rev-parse HEAD)
[ "$HAVE" = "$WANT" ] || { say "FAILED: HEAD $HAVE is not the bundle's main $WANT"; exit 1; }
say "after: $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) (= bundle main)"
if git diff --quiet "$OLD" HEAD -- uv.lock pyproject.toml; then
  say "uv.lock and pyproject unchanged since $OLD"
else
  say "uv.lock or pyproject changed since $OLD"
fi
# Always: idempotent, and a retry after a failed sync (HEAD already moved) must not skip it.
/home/franco/.local/bin/uv sync --locked
say "uv sync --locked done"
if [ -f configs/experiments/ft-es-probe-960.yaml ] && ! git ls-files --error-unmatch configs/experiments/ft-es-probe-960.yaml > /dev/null 2>&1; then
  mv configs/experiments/ft-es-probe-960.yaml "$L/ft-es-probe-960.yaml"
  say "moved the untracked S1 probe spec to $L"
fi
[ "$(git status --porcelain --untracked-files=no | wc -l)" -eq 0 ] || { say "FAILED: tracked files are modified"; exit 1; }
say "untracked outside the ignored folders: $(git status --porcelain | grep -c '^??' || true)"
say "update done"
