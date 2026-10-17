# .claude/

Shared Claude Code configuration, committed to git.

- `settings.json` - shared permissions (allow / ask / deny). No hooks, no model pinned. An optional `ruff format` PostToolUse hook may be added later.
- `skills/` - project skills. `research-first/` is the research-before-doing procedure (ADR-0004).
- `skills/session-wrapup/` writes the session log and handoff prompt in the vault and commits them (ADR-0006).
- `agents/` - project subagents. `paper-researcher` is a read-only literature reader.

## Personal, not shared

Gitignored; put personal overrides here:

- `.claude/settings.local.json`
- `CLAUDE.local.md` (repo root)

## Adding a skill or agent

1. Branch `<initials>/chore-<slug>`.
2. Skill: `.claude/skills/<name>/SKILL.md` with `name` and `description` frontmatter. Agent: `.claude/agents/<name>.md` with `name`, `description`, `tools`, `model`.
3. Write in English, keep it short, and do the research-first step (an existing skill or built-in may already cover it).
4. Open a PR; at least one human review.
