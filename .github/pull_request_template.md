## What

<!-- One or two sentences on the change. -->

## Why

<!-- Motivation; link the issue or hypothesis if any. -->

## Research note

<!-- Required unless the change is trivial (typo, rename, trivial fix). -->
Link: `vault/10-research/investigations/YYYY-MM-DD-<slug>.md`

## How verified

<!-- Commands you ran and their output. -->
```
uv run pytest
uv run ruff check .
```

## Vault updated?

- [ ] Yes: <!-- notes changed -->
- [ ] No, no knowledge changed

## Checklist

- [ ] Research note linked (or marked trivial)
- [ ] Tests and ruff pass
- [ ] No weights, HF cache, `.env`, `runs/` or large data committed
- [ ] No accepted ADR edited
- [ ] Claims are labeled measured / sourced / hypothesis; unreviewed conclusions flagged
- [ ] Branch named `<initials>/<type>-<slug>`, conventional commits
- [ ] Does not touch files another open branch is changing
