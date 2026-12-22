# AGENTS.md

Canonical instructions for every coding agent (Claude Code, Codex, Cursor, Gemini) working in this repo.
Keep it short. Knowledge lives in `vault/`, not here.

## Project

UDESA NLP research on **planners** (which positions to unmask at each step) of masked diffusion language models (dLLMs: LLaDA, Dream, Fast-dLLM) in high-fertility languages such as Spanish.
Stage 1 observes how dLLMs and published planners reveal tokens in Spanish vs English. Stage 2 compares planners at matched real compute (quality vs forward passes) and designs a better one.
Inference only, one shared RTX 4090 (24 GB). Entry note: `vault/50-maps/project-overview.md`.

## Research before doing

Before adding or changing a **metric**, a **planner** (the decode loop and the trace schema included), a **dependency** or an **experiment design**, research first and write the note before the code: these decide what we measure and claim. Other work needs no note.
Full procedure: `.claude/skills/research-first/SKILL.md`. If you cannot load skills, do this:

1. Read `ARCHITECTURE.md` and the relevant notes in `vault/50-maps/`, `vault/40-decisions/`, `vault/10-research/investigations/`.
2. Search the repo for existing code that already does it.
3. Research outside: official docs, reference implementations (ML-GSAI/LLaDA, NVlabs/Fast-dLLM, HKUNLP/Dream, ZHZisZZ/dllm), papers, package registries.
4. Write `vault/10-research/investigations/YYYY-MM-DD-<slug>.md` BEFORE code: sources with URLs, what exists, reuse vs build, chosen approach, open questions.
5. Link that note in the PR, or in the commit message if there is no PR.

## Claims and evidence

IMPORTANT: do not assert what we have not measured or thought through. Applies to code docs, vault notes, PRs, logs and replies. Rationale and examples: `vault/40-decisions/ADR-0007-claims-and-evidence.md`.

- Every factual claim is exactly one of: **measured** (by us; link the experiment or run), **sourced** (paper + section/page that you read yourself; never from memory or secondhand), or **hypothesis** (worded as expected / theoretical / unverified). Never present a hypothesis or an untested expectation as fact.
- Numbers from papers or old project docs are "reported by X", not our results, until we reproduce them.
- If unsure, say so and add it to `vault/50-maps/open-questions.md` instead of guessing. "Unknown" is an acceptable answer.
- Flag in your reply, PR or log which conclusions no human has reviewed yet. Humans review them before they feed decisions or the paper.
- Do not overclaim our own results: state n, conditions, and what would refute them.
- Inline markers in vault notes (Spanish): `[medido]`, `[fuente: ...]`, `[hipótesis]`. Details: `vault/_meta/conventions.md`.

## Commands

If a command fails or is missing, say so instead of inventing a replacement.

```
uv sync                       # setup
uv run pytest                 # tests
uv run ruff check .; uv run ruff format .   # lint; format
uv run pre-commit install     # once per clone
uv run python scripts/check_env.py [--forward <model-id>]   # env report; --forward loads a model on GPU
uv run python scripts/run.py --model <key> --prompt TEXT [--chat] --planner threshold|topk ...   # decodes on GPU, writes runs/<run_id>/
uv run python scripts/bench.py plan|status <spec.yaml>   # validate a spec and estimate hours; done / total samples. No model
uv run python scripts/bench.py run <spec.yaml>   # decodes on GPU
uv run python scripts/bench.py score|aggregate|report|rows <spec.yaml>   # metrics and results/<exp>/ from stored runs; no GPU
uv run python scripts/serve.py   # read-only API on 127.0.0.1 for web/; loads no model
uv run python scripts/export_openapi.py   # after an API change, then pnpm --dir web gen:types
pnpm --dir web test   # web pure-module tests (Node >= 22.18)
uv run python scripts/speed_ar.py --model <ar-key>   # AR-only wall clock, on GPU
```

Every other command and every flag: `scripts/README.md`, "Command reference", or `--help`. Read the entry before running one of those scripts.

- **Whatever loads weights or decodes on the GPU is human-run: ask first.** That covers `run.py`, `bench.py run`, `pytest -m gpu`, `speed_ar.py`, `speed_dllm.py`, `serve.py --chat-model`, `agent.py`, `personas.py run`, `nemotron_smoke.py`, `ft_train.py`, `ft_diagnostics.py` and `fwd_bench.py`. `specs/comparison_experiment/worker/run.sh` runs on the L4 VM only, and never run its `job.sh` by hand.
- `bench.py report` and `run` refuse to overwrite committed results from a partial clone. Do not pass `--allow-shrink` to get past it without asking.
- A `key.csv` un-blinds an annotation sheet: never share or commit it.

## Where things live

- `ARCHITECTURE.md`: codemap, data flow, invariants (the harness core, the read-only trace API and the AR baselines are built; the AR baselines ran on real weights on Ciro's laptop on 2026-10-28 (GPU parity passed for `qwen3-0.6b-ar` and `qwen2.5-1.5b-instruct-ar`; the 7B and 8B have no AR parity and no L4 timing yet; the batched Fast-dLLM v2 GPU test passed on the L4 VM on 2026-11-09 [measured: vault/30-experiments/2026-11-09-vm-prelaunch-checks.md, not reviewed by a human]; see ARCHITECTURE.md Status) [measured: vault/30-experiments/2026-10-28-ar-laptop-smoke.md, not reviewed by a human]; Nemotron-Labs-Diffusion-3B (`nemotron-labs-diffusion-3b` and `-ar`): L4 smoke 2026-11-28 (AR parity 32/32, diffusion 30/32 in bf16 and 4/4 in fp32; batching proposed padded B = 32, pending Ciro) [measured: vault/30-experiments/2026-11-28-nemotron-smoke.md, not reviewed by a human]; the rest is marked planned).
- `vault/README.md`: how to use the vault (Spanish).
- `vault/40-decisions/`: ADRs (read before changing a convention).
- `vault/_meta/conventions.md`: note naming, frontmatter, templates.
- `web/`: Next.js app (trace viewer + Benchmarks pages) + local FastAPI in `src/dllm_planners/api/` (ADR-0012; read scope widened by ADR-0013, proposed; read-only API and pages built, pending human review); own rules in `web/AGENTS.md`.
- `literature/`: dLLM paper index (`README.md`, start here for literature); PDFs gitignored, fetch with `uv run python scripts/fetch_literature.py`.
- `src/dllm_planners/`: package; `configs/`, `scripts/`, `tests/` (see `tests/README.md`), `notebooks/`, `runs/` (gitignored), `results/`, `paper-acl/` (the paper), `reports/`, `poster/`.

## Stack

Python (see `.python-version`), PyTorch with SDPA attention, Hugging Face transformers, uv, ruff, pytest, pre-commit. Plain YAML configs + dataclasses (no Hydra). Flat-file run tracking in `runs/<run_id>/` (no W&B/MLflow/DVC). Scoring of stored outputs: lm-eval 0.4.13 + sacrebleu + spylls (dependency group `scoring`, installed by default).

## Boundaries

Always:
- Work on a branch when you can; run `uv run pytest` and `uv run ruff check .` before pushing or merging.
- Search before creating (code and vault); update instead of duplicating.
- Label every claim measured / sourced / hypothesis (see "Claims and evidence").

Ask first:
- Downloading a model larger than 2 GB.
- Launching a long GPU job (the 4090 is shared by four people).
- Adding a dependency; changing a public interface; renaming vault notes others link to.

Never:
- Commit model weights, HF cache, `.env`, secrets, `runs/`, or large data.
- Edit an accepted ADR (write a new ADR that supersedes it).
- Create an ADR on your own. ADRs are rare (team-wide, costly to reverse): propose one to the human and write it only if they agree. Everything else goes under "Decisiones" in the session log. Test and details: `vault/_meta/conventions.md`.
- Force-push or rewrite history on `main`.
- Change another person's conclusions or note status without leaving a comment.

## Research-code conventions

- Seed everything (python, numpy, torch) and record the seed; decoding must be reproducible.
- Count NFE (forward passes) in the single decode loop, never by formula. With KV cache also report wall-clock / FLOP-weighted cost.
- Every run writes a manifest: git SHA, dirty flag, model id + revision SHA, config, seed, versions.
- Planner = count rule x grouping rule (ADR-0001, provisional). Count: `top-k`, `threshold`, `factor`. Grouping: `co-reveal`, `one-per-word`, `word-serial`, `word-gated`, `random-paced`. Never name planners with letters (A/B/C/D). Classes: `TopK`, `WordSerial`, ...
- Mapping of published planners to grouping families is unverified; check the paper before asserting it.
- AR baselines (`paradigm: autoregressive`) are planner `top-k` with k = 1. Their co-reveal is zero by construction, so it is a control, never a measured effect. Their wall clock comes only from `scripts/speed_ar.py`, never from the trace loop.

## Git and concurrency

- Branch: `<initials>/<type>-<slug>`; types feat, fix, refactor, docs, test, chore, perf, ci, exp.
- Conventional Commits (`feat: ...`).
- PRs only for big changes: a new subsystem, a shared contract (planner interface, trace schema, model registry), changes to these rules or `vault/_meta/`, large refactors. Those get one human review. Everything else: merge your branch into `main` yourself (`git pull --rebase`, tests pass, then push). Several small commits on one branch beat many tiny PRs.
- No AI attribution: never add `Co-Authored-By: Claude` (or any AI/agent co-author) trailers to commits, nor "Generated with ..." lines to PRs. The human who opens the PR is the author.
- `git pull` before starting. Do not edit files another open branch is changing.
- Task coordination mechanism (GitHub Issues vs vault) is TBD by the team.

## Language

English: code, comments, commits, PRs, issues, these root docs, vault folder/file names, frontmatter keys and values. Exception: `README.md` is in English (the default); `README.es.md` is its Spanish version. Keep both in sync whenever either changes. Spanish: vault note content (technical terms stay English). Reply to the human in the language they use.

## Vault writing

Summary: one file per thing, ascii kebab-case names, required frontmatter, dated notes `YYYY-MM-DD-slug.md`, numbered `H-NNN-`/`ADR-NNNN-`. Details and templates: `vault/_meta/conventions.md`.

## Definition of done

- `uv run pytest` and `uv run ruff check .` pass.
- Where "Research before doing" applies, the research note exists and is linked in the PR or commit.
- Vault updated if knowledge changed (new finding, decision, open question).
- At session end, write a log in `vault/60-logs/` (and a handoff prompt in `vault/70-prompts/` if work is unfinished). Claude Code: run skill `session-wrapup`. Other agents: follow `vault/60-logs/README.md` and `vault/70-prompts/README.md`.
- To continue earlier work, start from an `open` prompt in `vault/70-prompts/` and mark it `consumed` when done.

## Maintaining this file

Edit only via PR. Keep it under 150 lines. Add a rule only when an agent made a mistake without it; move knowledge to the vault.
