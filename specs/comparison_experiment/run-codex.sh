#!/usr/bin/env bash
# Same task with an OpenAI model (issue #14, Juan's comment). Codex does not read agent.json, so the
# agent's role line is the first line of prompt.md: both runs get the same instructions.
# Flags are from Juan's comment (codex-cli 0.153.4, "not run"). We have not run this either.
# Codex must be able to write to OUTPUT_DIR: check `codex exec --help` for the sandbox option of your version.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
D=specs/comparison_experiment
OUT="$D/spec-codex"
mkdir -p "$OUT"
PROMPT="$(sed "s#{{OUTPUT_DIR}}#$OUT#" "$D/prompt.md")"
codex exec -m gpt-5.6-sol -c model_reasoning_effort=xhigh --json "$PROMPT" < /dev/null > "$D/run-codex.jsonl"
