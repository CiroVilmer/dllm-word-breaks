---
name: session-wrapup
description: End-of-session wrap-up for this repo. Use when a session is ending, context is getting full, or the human asks to wrap up, hand off or close the session. Writes the session log in vault/60-logs/, a handoff prompt in vault/70-prompts/ if work is unfinished, marks a consumed prompt, updates affected vault notes, and commits the vault changes.
---

# Session wrap-up

Conventions: ADR-0006 (`vault/40-decisions/ADR-0006-vault-structure.md`), `vault/60-logs/README.md`, `vault/70-prompts/README.md`, `vault/_meta/frontmatter.md`. Reply to the human in the language they use; vault note content is Spanish (technical terms stay English), file names and frontmatter are English. The handoff prompt body is English.

## 0. Gather facts

- [ ] Author: first name, lowercase, one of `ciro|baltasar|lorenzo|franco`. Check `git config user.name` as a hint; if unsure, ask the human. Never guess.
- [ ] Run `git branch --show-current`, `git status --short`, `git log --oneline` (this session's commits), and note any PR.
- [ ] Topic: short kebab-case slug for the session (e.g. `harness-research`).
- [ ] Date: today, `YYYY-MM-DD`. Run `git pull` first if the branch has an upstream, then list `vault/60-logs/` and `vault/70-prompts/` to avoid a name collision.

## 1. Write the session log

- [ ] Create `vault/60-logs/YYYY-MM-DD-<author>-<topic>.md` from `vault/_meta/templates/log.md`. Replace `{{date}}` and `{{title}}`, fill `author`, `written_by` (`claude-code`), `stage`, `branch`.
- [ ] Fill every section: Objetivo de la sesión, Qué se hizo, Decisiones (one line each, with reason), Hallazgos (link notes with `[[wikilinks]]`), Archivos y ramas tocados (branch, commits, PR), Problemas / bloqueos, Próximos pasos.
- [ ] Label claims `[medido]`, `[fuente: ...]` or `[hipótesis]` and list which conclusions no human has reviewed yet (rule: "Claims and evidence" in `AGENTS.md`). Set `status: active` once complete.
- [ ] Never edit another person's log.

## 2. Handoff prompt (only if work is unfinished)

- [ ] Create `vault/70-prompts/YYYY-MM-DD-<author>-<topic>.md` from `vault/_meta/templates/prompt.md` with `status: open`.
- [ ] The body must be self-contained and ready to paste: goal, current state, exact branch and files, what is done, what is next, constraints, vault notes to read first. No reliance on this conversation.
- [ ] Link both ways: `log: "[[<log name>]]"` in the prompt, `prompt: "[[<prompt name>]]"` in the log.

## 3. Consumed prompt

- [ ] If this session started from a prompt in `vault/70-prompts/`, set its `status: consumed`, `consumed_by: "[[<this log name>]]"`, and bump `updated`. Mention the prompt in this log's context.

## 4. Update vault notes whose knowledge changed

- [ ] Hypotheses and experiments you own: update `status` and results when the evidence supports it. New findings go in the matching note (search before creating; update, do not duplicate). Papers are summarized only in `vault/10-research/papers/`; link, do not re-summarize.
- [ ] Decisions: log them under "Decisiones". Do NOT create an ADR by default. Only if one decision is team-wide, costly to reverse and will prompt "why?" later (`vault/_meta/conventions.md`, "Cuándo escribir un ADR"), propose it to the human in your report and write it only after they approve. Accepted ADRs are never edited; supersede them.
- [ ] Never change another person's conclusions or note status. Leave a comment in your log instead and tell the human.
- [ ] Bump `updated` on notes you touched; add new notes to the right map in `vault/50-maps/`.

## 5. Check and commit

- [ ] Check that every `[[wikilink]]` you wrote resolves to an existing note and that frontmatter follows `vault/_meta/frontmatter.md`.
- [ ] Stage only vault files from this session (`git add vault/...`), never `git add -A` blindly; other changes stay out.
- [ ] Commit on the CURRENT branch (never `main`) with a Conventional Commit: `docs(vault): <what changed>`. NO `Co-Authored-By` or other AI trailers, no "Generated with" lines (see AGENTS.md).
- [ ] Do not push unless the human asks.

## 6. Report

Tell the human, briefly: log path, prompt path (if any), notes updated, commit hash, and what the next session should do.
