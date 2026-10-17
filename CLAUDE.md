@AGENTS.md

## Claude Code only

- Use the `research-first` skill before any non-trivial implementation.
- Use the `paper-researcher` subagent for literature lookups (read-only: it returns a draft note; you save it to `vault/10-literature/`).
- Prefer subagents for broad searches or reading many files, to keep the main context small.
- Personal overrides go in `CLAUDE.local.md` (gitignored), never here.
