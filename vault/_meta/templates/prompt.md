---
type: prompt
status: open   # open | consumed
created: {{date}}
updated: {{date}}
author: # ciro | baltasar | lorenzo | franco
written_by: # human | claude-code | codex | cursor | other
tags: [prompt]
stage: # 1 | 2 | both
log: ""           # log de la sesión que originó este prompt, ej. "[[2026-10-20-ciro-slug]]"
consumed_by: ""   # log de la sesión que lo consumió (vacío mientras status sea open)
related: []
---

# {{date}} {{title}}

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

One or two sentences: what this work must achieve.

### Current state

Where things stand right now, including anything half-done or broken.

### Branch and files

- Branch: `<initials>/<type>-<slug>` (run `git pull` before starting)
- Files touched or to touch:

### Done so far

- 

### Next steps

1. 

### Constraints

- Follow `AGENTS.md`. No AI co-author trailers. Do not edit accepted ADRs or other people's conclusions.
- (task-specific limits: GPU use, dependencies, files not to touch)

### Read first

- Vault notes: `[[note-name]]`
- Origin session log: `[[YYYY-MM-DD-author-topic]]`

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
