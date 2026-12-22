@AGENTS.md

## Claude Code only

- Use the `research-first` skill before changing a metric, a planner, a dependency or an experiment design.
- Use the `paper-researcher` subagent for literature lookups (read-only: it returns a draft note; you save it to `vault/10-research/papers/`).
- At the end of a session (or when context is nearly full) run the `session-wrapup` skill: it writes the log, the handoff prompt if needed, and commits the vault changes.
- Personal overrides go in `CLAUDE.local.md` (gitignored), never here.
