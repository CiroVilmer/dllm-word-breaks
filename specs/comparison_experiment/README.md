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
| `run.sh` | The Claude one-shot command. Pinned model `claude-opus-5-5`, effort `xhigh`. `run.sh --dry-run` runs the same command with `dry-run-prompt.md` into `runs/spec-dryrun/` (gitignored), to check auth, permissions and context before the one-shot. |
| `dry-run-prompt.md` | The harness-check prompt for `run.sh --dry-run`. |
| `run-env.txt` | Written by `run.sh`: date, frozen commit, Claude Code version, allowed tools, session id. |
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

- **Claude run settings** [decided: Ciro, 2026-11-02, spec session, on the agent's recommendation]: project settings only (`--setting-sources project`), no MCP servers (`--strict-mcp-config`), edits auto-accepted (`--permission-mode acceptEdits`), and an explicit `--allowedTools` list of the read-only shell commands that `prompt.md` §4 grants.
  - **History:** earlier the same day the run used the runner's normal Claude Code configuration. It was changed for four reasons.
    - The trace is committed to a shared repo. With the normal configuration it would carry the runner's personal context: the global CLAUDE.md with other projects, memory files, the account email, and plugin and hook texts.
    - Anyone can rerun the command with the same context, as issue #14 asks of the entrypoint.
    - It is closer to the Codex run, which sees none of the runner's Claude configuration.
    - It removes plugin hooks that push the model to brainstorm and ask the human, which a one-shot cannot do.
  - **Why `--allowedTools`:** in `-p` mode a tool call that needs approval is denied. The runner's allowlist lived in a gitignored `settings.local.json`, so on another machine or in a worktree the agent had no shell at all.
  - **Not removable with these flags:** some of the runner's context still loads. `--bare` would skip it, but it only accepts API-key auth.
  - **Dry run, 2026-11-02** [measured: `run.sh --dry-run`, session `82126b09`, frozen commit `9a5a844`; outputs in `runs/spec-dryrun/`, gitignored]:
    - **Passed:** all four steps, with no permission denials. `pdftotext` and `python -c` work. No MCP tools, hooks or plugin texts loaded.
    - **Still loaded:** the runner's global `~/.claude/CLAUDE.md`, the auto-memory index `MEMORY.md` of this repo's Claude project, an organization instructions block, and a `userEmail` block.
    - **Consequences:** a rerun on another machine sees a different version of that context, so record the difference. Redact the global CLAUDE.md and the email from the committed trace.
- **Reading papers:** on Ciro's machine the Read tool opens a whole PDF but fails on page ranges, because `pdftoppm` (poppler) is missing [measured: 2026-11-02]. `pdftotext` works and is allowed.
- **Codex** has a shell by default and none of the runner's Claude configuration. That difference in context and tools goes in the comparison of the two runs.
- **2026-11-02 dry run:** with a trivial prompt and the same flags, the run failed with "Credit balance is too low". The cause was an `ANTHROPIC_API_KEY` without credit in the shell, which takes precedence over the claude.ai login. That is a harness issue on our side, not a model failure.
- **Before committing a trace:** give it a quick pass for API keys and personal data, as issue #14 asks. Keep the raw trace locally and commit the redacted copy, listing what was redacted.
- **Failure classification, fixed before the one-shot** [decided: Ciro, 2026-11-02]:
  - If the run ends without the seven files, for example on a question to the human, it is a model failure.
  - It is our side instead if the trace shows a permission denial, an auth or network error, or a missing input file. The same holds if the run stopped on a plan usage limit or because the process was killed (window closed, machine asleep). Those are fixed and the run is repeated, with the reason recorded here.
  - If the process dies before `run.json` is written, recover the session id from the newest `.jsonl` in the worktree's folder under `~/.claude/projects/`.
  - Subagent transcripts, if any, are stored apart from the top-level `<session_id>.jsonl`, in that session's folder. Collect and redact all of them.

## If a run fails

Issue #14 says to first rule out our side:
- **harness:** entrypoint, config, repo setup;
- **context:** the prompt, the papers folder and the repo were all available;
- **tools:** the needed tools and permissions were given;
- **fairness:** both models got the same context and tools.

If all of that holds, the failure is the model's. That counts as a finding: keep the trace and stop. Do not keep editing `prompt.md` until it passes.
