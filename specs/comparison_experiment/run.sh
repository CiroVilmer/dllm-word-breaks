#!/usr/bin/env bash
# One-shot spec-writer run for issue #14 (Claude). Run it from a plain terminal, not from inside Claude Code.
# It uses the runner's normal Claude Code configuration (Ciro's decision, 2026-11-02): no restriction on
# settings, MCP servers, skills or tools. The prompt tells the agent which outside instructions do not apply.
# Auth: it uses your Claude Code login. If an ANTHROPIC_API_KEY without credit is set in your shell, run:
#   env -u ANTHROPIC_API_KEY bash specs/comparison_experiment/run.sh
# A failed run is a valid result (issue #14): do not edit prompt.md and rerun until it passes.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git diff --quiet && git diff --cached --quiet || { echo "Working tree is dirty: commit first, so the run reads a frozen commit."; exit 1; }
D=specs/comparison_experiment
OUT="$D/spec-claude"
COMMIT=$(git rev-parse HEAD)
mkdir -p "$OUT"
PROMPT="$(tr -d '' < "$D/prompt.md" | sed -e "s#{{OUTPUT_DIR}}#$OUT#" -e "s#{{COMMIT}}#$COMMIT#")"
echo "frozen commit: $COMMIT"
claude -p   --agents "$D/agent.json" --agent spec-writer   --model claude-opus-5-5 --effort xhigh   --output-format json   --permission-mode acceptEdits   "$PROMPT" < /dev/null > "$D/run.json"
SID=$(uv run python -c "import json; print(json.load(open('$D/run.json'))['session_id'])")
echo "session_id=$SID"
echo "trace: $(ls ~/.claude/projects/*/"$SID".jsonl 2>/dev/null || echo 'not found')"
