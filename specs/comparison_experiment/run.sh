#!/usr/bin/env bash
# One-shot spec-writer run for issue #14 (Claude). Run it from a plain terminal, not from inside Claude Code.
# Auth: it uses your Claude Code login. If an ANTHROPIC_API_KEY without credit is set in your shell, run:
#   env -u ANTHROPIC_API_KEY bash specs/comparison_experiment/run.sh
# A failed run is a valid result (issue #14): do not edit prompt.md and rerun until it passes.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
D=specs/comparison_experiment
OUT="$D/spec-claude"
mkdir -p "$OUT"
PROMPT="$(sed "s#{{OUTPUT_DIR}}#$OUT#" "$D/prompt.md")"
claude -p \
  --agents "$D/agent.json" --agent spec-writer \
  --model claude-opus-5-5 --effort xhigh \
  --output-format json \
  --setting-sources project --strict-mcp-config --disable-slash-commands \
  --tools "Read,Glob,Grep,Write,Edit" --permission-mode acceptEdits \
  "$PROMPT" < /dev/null > "$D/run.json"
SID=$(python -c "import json; print(json.load(open('$D/run.json'))['session_id'])")
echo "session_id=$SID"
echo "trace: $(ls ~/.claude/projects/*/"$SID".jsonl 2>/dev/null || echo 'not found')"
