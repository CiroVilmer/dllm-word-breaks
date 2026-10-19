# dllm-planners

Research project at Universidad de San Andrés (UDESA): unmasking **planners** for masked diffusion language models (LLaDA, Dream, Fast-dLLM) in high-fertility languages such as Spanish.

When a dLLM reveals several tokens in one step, they are sampled independently, so correlated tokens (for example the pieces of one word) could, theoretically, be revealed inconsistently — how often this happens in practice is unmeasured, and measuring it is the goal of Stage 1. We study which tokens planners reveal together and design better ones.

## Stages

1. **Investigation**: observe how models and published planners reveal tokens in Spanish vs English; measure; form hypotheses.
2. **Efficient planners**: compare planners on speed, quality and robustness at matched real compute, and design a better one.

Inference only; one RTX 4090 (24 GB).

## Quickstart

Clone to a plain local folder such as `C:\dev`. Never clone into OneDrive (git corruption risk).

```
git clone https://github.com/CiroVilmer/dllm-planners.git C:\dev\dllm-planners
cd C:\dev\dllm-planners
uv sync
uv run pre-commit install
uv run pytest
```

Status: harness core implemented (decode loop, Fast-dLLM v2 adapter, trace v0, scripts/run.py); other models, planners and metrics are planned.

## Repo map

See `ARCHITECTURE.md` for the codemap and design intent. `web/` holds the Next.js trace viewer scaffold (see `web/AGENTS.md`). Agent rules are in `AGENTS.md` (Claude Code reads `CLAUDE.md`, which imports it).

## Vault (Obsidian)

All project knowledge (literature, concepts, hypotheses, decisions, experiments) lives in `vault/`. In Obsidian choose "Open folder as vault" and select the `vault/` folder (not the repo root). Start at `vault/README.md` and `vault/50-maps/project-overview.md`. Notes are in Spanish.

## Team

Ciro Vilmer, Baltasar Oostdijk, Lorenzo Door, Franco Sandri.

## Docs

- `vault/50-maps/project-overview.md`: project entry point
- `vault/40-decisions/`: decisions (ADRs)
- Source PDFs in `vault/90-attachments/`
- `.github/pull_request_template.md`: PR checklist (research note link required)
