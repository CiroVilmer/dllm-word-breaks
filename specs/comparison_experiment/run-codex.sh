#!/usr/bin/env bash
# Same task with an OpenAI model (issue #14, Juan's comment). Codex does not read agent.json, so the
# agent's role line is the first line of prompt.md: both runs get the same instructions.
# Flags are from Juan's comment (codex-cli 0.153.4, "not run"). We have not run this either.
# --sandbox workspace-write is added so Codex can write OUTPUT_DIR; [unverified]: confirm the flag name
# and default with `codex exec --help` on your version, and note the result here.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git diff --quiet && git diff --cached --quiet || { echo "Working tree is dirty: commit first, so the run reads a frozen commit."; exit 1; }
D=specs/comparison_experiment
OUT="$D/spec-codex"
COMMIT=$(git rev-parse HEAD)
mkdir -p "$OUT"
PROMPT="$(tr -d '' < "$D/prompt.md" | sed -e "s#{{OUTPUT_DIR}}#$OUT#" -e "s#{{COMMIT}}#$COMMIT#")"
echo "frozen commit: $COMMIT"
codex exec -m gpt-5.6-sol -c model_reasoning_effort=xhigh --sandbox workspace-write --json "$PROMPT" < /dev/null > "$D/run-codex.jsonl"
