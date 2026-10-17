@AGENTS.md

## Claude Code only

- Use the `research-first` skill before any non-trivial implementation.
- Use the `paper-researcher` subagent for literature lookups (read-only: it returns a draft note; you save it to `vault/10-research/papers/`).
- At the end of a session (or when context is nearly full) run the `session-wrapup` skill: it writes the log, the handoff prompt if needed, and commits the vault changes.
- Prefer subagents for broad searches or reading many files, to keep the main context small.
- Personal overrides go in `CLAUDE.local.md` (gitignored), never here.
