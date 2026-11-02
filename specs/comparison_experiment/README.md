# Comparison experiment spec (issue #14)

The measurement spec for Stage 1 and Stage 2 of the project: dLLMs vs AR models, and planners, in Spanish vs English, measuring quality, speed and cost. Issue #14 asks for it to be written in one shot by a subagent (`claude -p`), with an orchestrator session preparing all the context. This folder holds that context, the prompt, the agent config, the run scripts and the outputs.

## Layout

| Path | What it is |
|---|---|
| `decisions/01-05` | Decisions taken in the orchestrator session with Ciro (2026-10-31 to 2026-11-02). Each item is marked [decided], [proposed], [pending] or [agent's call]. These files are what the spec-writer must follow. |
| `drafts/` | History: question drafts v1 and v3, and two independent reviews of v1. Superseded wherever they conflict with `decisions/`. |
| `inputs/` | The text of issues #12, #13 and #14 with comments, as fetched on 2026-11-02. |
| `prompt.md` | The spec-writer's full instructions. The same text goes to every model; `{{OUTPUT_DIR}}` is filled in by the run script. |
| `agent.json` | Claude Code agent definition (`spec-writer`). |
| `run.sh` | The Claude one-shot command. Pinned model `claude-opus-5-5`, effort `xhigh`. |
| `run-codex.sh` | The same prompt for Codex (`gpt-5.6-sol`, xhigh), ready for Juan. Not run by us. |
| `spec-claude/`, `spec-codex/` | Outputs of each run. Created by the scripts. |
| `run.json`, `run-codex.jsonl` | Run metadata and traces. The Claude session trace is `~/.claude/projects/<cwd-folder>/<session_id>.jsonl`; `run.sh` prints its path. |

The research behind the decisions is in:
- `vault/10-research/investigations/2026-10-31-experiment-spec-research.md`
- `vault/10-research/investigations/2026-11-02-comparison-metrics.md`
- `vault/10-research/investigations/2026-11-02-comparison-models.md`

## Frozen inputs

- **Commit the spec-writer reads:** `run.sh` and `run-codex.sh` refuse to run on a dirty tree. They inject `git rev-parse HEAD` into the prompt as `FROZEN_COMMIT` and print it; copy that SHA here after a run.
- **Papers:** `literature/pdfs/` is gitignored; fetch the PDFs with `uv run python scripts/fetch_literature.py` before running.

## Fairness and harness notes

- **Claude run settings:** the runner's normal Claude Code configuration (decided by Ciro, 2026-11-02). It loads the runner's settings, MCP servers, skills and hooks; only edits are auto-accepted (`--permission-mode acceptEdits`).
  - An earlier version restricted the run to project settings and to the Read/Glob/Grep/Write/Edit tools, for fairness with Codex and reproducibility across machines. That was dropped.
  - The trade-off: the run depends on the runner's setup. Record which plugins, MCP servers and CLAUDE.md files were loaded; the trace shows them.
- **Codex** has a shell by default and none of the runner's Claude configuration. That difference in context and tools goes in the comparison of the two runs.
- **2026-11-02 dry run:** with a trivial prompt and the same flags, the run failed with "Credit balance is too low". The cause was an `ANTHROPIC_API_KEY` without credit in the shell, which takes precedence over the claude.ai login. That is a harness issue on our side, not a model failure.
- **Before committing a trace:** give it a quick pass for API keys and personal data, as issue #14 asks.

## If a run fails

Issue #14 says to first rule out our side:
- **harness:** entrypoint, config, repo setup;
- **context:** the prompt, the papers folder and the repo were all available;
- **tools:** the needed tools and permissions were given;
- **fairness:** both models got the same context and tools.

If all of that holds, the failure is the model's. That counts as a finding: keep the trace and stop. Do not keep editing `prompt.md` until it passes.
