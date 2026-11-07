#!/usr/bin/env bash
# One-shot spec-writer run for issue #14 (Claude). Run it from a plain terminal, not from inside Claude Code.
#   bash specs/comparison_experiment/run.sh            # the one-shot: needs a clean tree, writes spec-claude/ and run.json
#   bash specs/comparison_experiment/run.sh --dry-run  # harness check with the same flags and dry-run-prompt.md, writes runs/spec-dryrun/ (gitignored)
# Settings (decided 2026-11-02, spec session; see README "Fairness and harness notes"): project settings only, no MCP
# servers, and an explicit allowlist of the read-only shell commands that prompt.md grants. In -p mode nobody can
# approve a permission prompt, so anything not allowed here is denied.
# Auth: it uses your Claude Code login. ANTHROPIC_API_KEY, if set, takes precedence; if that key has no credit, run:
#   env -u ANTHROPIC_API_KEY bash specs/comparison_experiment/run.sh
# A failed run is a valid result (issue #14): do not edit prompt.md and rerun until it passes.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
D=specs/comparison_experiment
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
[ -z "${CLAUDECODE:-}" ] || { echo "Run this from a plain terminal, not from inside Claude Code."; exit 1; }
[ -z "${ANTHROPIC_API_KEY:-}" ] || echo "warning: ANTHROPIC_API_KEY is set and is used instead of your Claude login."
ls literature/pdfs/*.pdf > /dev/null 2>&1 || { echo "literature/pdfs/ has no PDFs: run 'uv run python scripts/fetch_literature.py' first."; exit 1; }
COMMIT=$(git rev-parse HEAD)
if [ "$DRY" = 1 ]; then
  OUT=runs/spec-dryrun; PROMPT_FILE="$D/dry-run-prompt.md"; RUN_JSON="$OUT/run.json"; ENV_FILE="$OUT/run-env.txt"
else
  git diff --quiet && git diff --cached --quiet || { echo "Working tree is dirty: commit first, so the run reads a frozen commit."; exit 1; }
  OUT="$D/spec-claude"; PROMPT_FILE="$D/prompt.md"; RUN_JSON="$D/run.json"; ENV_FILE="$D/run-env.txt"
fi
mkdir -p "$OUT"
PROMPT="$(tr -d '\r' < "$PROMPT_FILE" | sed -e "s#{{OUTPUT_DIR}}#$OUT#" -e "s#{{COMMIT}}#$COMMIT#")"
# Read-only shell commands that prompt.md §4 allows, plus python -c for small calculations.
ALLOWED='Bash(pdftotext *),Bash(cat *),Bash(ls *),Bash(grep *),Bash(head *),Bash(tail *),Bash(wc *),Bash(sed -n *),Bash(python -c *),Bash(python3 -c *)'
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "frozen_commit: $COMMIT"
  echo "claude_version: $(claude --version)"
  echo "dry_run: $DRY"
  echo "allowed_tools: $ALLOWED"
} | tee "$ENV_FILE"
# --allowedTools takes several values, so it must not be the last option before the prompt.
claude -p \
  --allowedTools "$ALLOWED" \
  --agents "$D/agent.json" --agent spec-writer \
  --model claude-opus-5-5 --effort xhigh \
  --setting-sources project --strict-mcp-config \
  --permission-mode acceptEdits \
  --output-format json \
  "$PROMPT" < /dev/null > "$RUN_JSON"
SID=$(uv run --no-project python -c "import json,sys; print(json.load(open(sys.argv[1]))['session_id'])" "$RUN_JSON")
echo "session_id=$SID" | tee -a "$ENV_FILE"
echo "trace: $(ls ~/.claude/projects/*/"$SID".jsonl 2>/dev/null || echo 'not found')"
