# AGENTS.md

Canonical instructions for every coding agent (Claude Code, Codex, Cursor, Gemini) working in this repo.
Keep it short. Knowledge lives in `vault/`, not here.

## Project

UDESA NLP research on **planners** (which positions to unmask at each step) of masked diffusion language models (dLLMs: LLaDA, Dream, Fast-dLLM) in high-fertility languages such as Spanish.
Stage 1 observes how dLLMs and published planners reveal tokens in Spanish vs English. Stage 2 compares planners at matched real compute (quality vs forward passes) and designs a better one.
Inference only, one shared RTX 4090 (24 GB). Entry note: `vault/50-maps/project-overview.md`.

## RESEARCH BEFORE DOING

IMPORTANT: before building anything non-trivial, research first. Exempt: typos, renames, trivial fixes.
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
uv run python scripts/download_models.py <model-id>...   # weights only, ids from configs/models.yaml
uv run python scripts/check_env.py [--forward <model-id>]   # env report; --forward loads a model on GPU
uv run python scripts/run.py --model <key> --prompt TEXT [--chat] --planner threshold|topk ...   # decodes on GPU, writes runs/<run_id>/
uv run python scripts/bench.py plan <spec.yaml> [--check-prompts]   # validate a configs/experiments spec, estimate hours; loads no model. Spec keys include group `conf_scale: <s>` (Nemotron diffusion, engine batched), group `grouping:` (rate kind topk, Fast-dLLM v2: one-per-word|random-paced|no-adjacent-pair|shifted-boundary) and rate kind `threshold-prefix` (PARD, `tau: [...]`); rate key `batching: padded|length-bucketed` (engine batched, Nemotron) and top-level `langs: [...]` (dataset languages)
uv run python scripts/bench.py run <spec.yaml> [--only-model KEY] [--limit N] [--max-hours H] [--allow-provenance-change] [--no-report] [--allow-shrink]   # decodes on GPU: human-run, ask first; engine hf-generate (AR) and batched (Fast-dLLM v2) cells run in canonical batches; then scores+aggregates into results/<exp>/ unless --no-report
uv run python scripts/bench.py status <spec.yaml>   # done / total samples per cell
uv run python scripts/bench.py score|aggregate|report <spec.yaml> [--allow-shrink: report only]   # metric rows, then results/<exp>/summary.csv, paired.csv and report.json (report = score + aggregate); no GPU. report/run refuse (exit 1) to overwrite committed results when local runs/ cover fewer scored cells or samples than the existing report.json (fresh/partial clone) unless --allow-shrink; a failed or refused finalize keeps report.json and writes results/<exp>/finalize_failed.json (the API shows it as stale)
uv run python scripts/bench.py export-annotation <spec.yaml> --flagged N --random N   # blinded sheet + key; no GPU
# score|aggregate|export-annotation also take [--metric broken_words@1|broken_words@2]; v2: score [--tau T --taus T1,T2], export-annotation [--lang es|en --tau T]; score|aggregate also take --metric language_fidelity@1|grammar@1 (opt-in; fidelity reads IFEval docs from the HF cache)
uv run python scripts/build_benchmarks.py build [NAME ...] [--offline] [--check] | lengths [NAME ...] [--json PATH]   # benchmark datasets from frozen revisions (FLORES+ to gitignored datasets/gated/; `mgsm11-cot-0shot` = MGSM in 11 languages, Nemotron experiment); lengths loads tokenizers only
uv run python scripts/fetch_dictionaries.py [--lang es|en|de|fr|ru|sw|te]   # Hunspell dictionaries for broken_words@2 into .cache/ (sha256-checked); no GPU; bn has none (wordfreq only)
uv run python scripts/fetch_lid.py; uv run python scripts/fetch_languagetool.py   # into .cache/ (sha256-checked, no GPU): fastText lid.176.bin for language_fidelity@1; LanguageTool 6.8 for grammar@1 (running it needs Java >= 17)
uv run python scripts/bench.py rows <spec.yaml> [--allow-shrink] [--datasets-dir DIR]   # per-item rows, results/<exp>/items.csv (gitignored); refuses missing/partial cells or a shrinking file; no GPU
uv run python scripts/serve.py [--runs-dir PATH] [--results-dir PATH] [--configs-dir PATH] [--datasets-dir PATH] [--chat-dir runs/chat] [--agent-sessions-dir DIR] [--persona-sessions-dir DIR] [--port 8000]   # read-only API on 127.0.0.1 (runs/, results/, configs/experiments/, datasets/; the chat store and the agent and persona sessions, default under <runs-dir>, for the Chat, Agentes, Personas and Conceptos pages); loads no model
uv run python scripts/serve.py --chat-model <key> | --chat-stub [--chat-dir runs/chat] [--chat-max-batch 8]   # also /api/chat (ADR-0015, proposed): loads the model on the first chat request, so on GPU ask the group first; generations under <chat-dir>/runs/; --chat-stub: CPU stand-in with no weights (noise text, store runs/chat-stub), for trying the web page; refuses the Nemotron keys
uv run python scripts/mcp_server.py [--base-url http://127.0.0.1:8000] [--log runs/agent-tools/calls.jsonl] [--max-generations 20] [--max-gpu-s 600]   # MCP server (stdio) over the agent tools; needs serve.py --chat-model running; register in Claude Code: claude mcp add dllm-tools -- uv run python scripts/mcp_server.py; only the generate tool decodes (budget enforced in code)
uv run python scripts/agent.py run --task TEXT | eval [--only ID] [--model qwen2.5-7b-instruct-ar] [--free-generations 3] [--yes | --approve-via cli|web]   # our agent loop (spec phase 4) on a local instruct model: loads it on GPU, human-run, ask first; loads from the local HF cache only unless --allow-download (weights > 2 GB: ask first); tasks that generate need serve.py --chat-model; sessions in runs/agent-sessions/ (transcript, tool log, answer); eval grades configs/agent_eval/tasks.yaml
uv run python scripts/personas.py run [--personas configs/personas/starter.yaml] [--persona-model qwen2.5-1.5b-instruct-ar] [--max-rounds N] [--swap-models] [--server-max-new-tokens N] | load <session>   # simulated users (spec phase 5, never paper data): persona agents chat with serve.py --chat-model in rounds; run loads the persona model on GPU, human-run, ask first; --swap-models: persona and server models take turns on the GPU each round, for two 7B on 24 GB; local HF cache only unless --allow-download; sessions in runs/persona-sessions/ (personas.jsonl, run.json, load.json); load recomputes load.json, no GPU
uv run python scripts/export_openapi.py   # rewrites web/openapi.json after an API change (then pnpm --dir web gen:types)
pnpm --dir web test   # web pure-module tests (Node >= 22.18)
uv run python scripts/ar_gate.py compare --margin M --a RUN... --b RUN... [--rep-a RUN... --rep-b RUN...] [--allow-partial] [--dataset FILE... --score --metric PREFIX=KEY ...]   # AR gate decision from stored outputs; no GPU; refuses runs with different items unless --allow-partial (never ACCEPT)
uv run pytest -m gpu   # loads weights on GPU: human-run only, ask first (Nemotron: `uv run pytest -m gpu tests/gpu/test_nemotron_gpu.py`, 4 tests on the real 3B; AR parity: tests/gpu/test_parity_ar_gpu.py; passed on Ciro's laptop 2026-10-28; ft-es adapter gate: tests/gpu/test_ft_adapter_gpu.py, with FT_REQUIRE_KEYS, FT_ADAPTER_KEYS and FT_RECORD (the worker's S4 gate sets them; see the README); batched Fast-dLLM v2: tests/gpu/test_batch_v2_gpu.py, passed 2 of 2 on the L4 VM 2026-11-09 [measured: vault/30-experiments/2026-11-09-vm-prelaunch-checks.md, not reviewed by a human])
uv run python scripts/speed_ar.py --model <ar-key> [--pairs-with <dllm-key>] [--spec <spec.yaml>] [--limit N] [--max-new-tokens N] [--dtype auto|fp16|bf16] [--fixed-length] [--max-batch N | --batch N] [--lang es|en] [--require-full-batches] [--dataset F] [--warmup N] [--repeats N] [--memory-check] [--seed N] [--out-dir DIR]   # AR-only wall clock (scope ar-only, no dLLM numbers; canonical batches, never cycled; --memory-check: 16 longest prompts, min_new_tokens = 1280, peak memory): decodes on GPU, human-run, ask first; writes runs/speed/ (gitignored)
uv run python scripts/speed_dllm.py --model <fast-dllm-v2-key> [--spec <spec.yaml>] [--limit N] [--max-new-tokens N] [--batch N] [--lang es|en] [--require-full-batches] [--dataset F] [--no-block-cache] [--tau F] [--finished-rows keep|drop] [--warmup N] [--repeats N] [--memory-check] [--seed N] [--out-dir DIR]   # batched Fast-dLLM v2 wall clock (scope dllm-batched, no AR numbers; --memory-check: 16 longest prompts, stop suppressed, 1280 tokens, peak memory): decodes on GPU, human-run, ask first; writes runs/speed/ (gitignored)
uv run python scripts/batch_agreement.py --reference <speed.json|run_dir> --other <speed.json|run_dir> [--json OUT] [--keep-vs-drop | --replicate] [--intersect]   # check d (first difference: token, block, sub-block; --intersect: shared items only, excluded ids listed): token identity of B > 1 vs B = 1 for the same decoder (batched loop vs batched loop, HF generate vs HF generate); refuses loop-engine runs, dLLM vs AR, different models, token-determining settings or item sets; no GPU. `--keep-vs-drop` is a separate mode (labelled `comparison: keep-vs-drop`, never check d): --reference a `finished_rows: keep` dLLM batched side, --other a `drop` one, same realized batch size and all other compared settings equal, else refused. `--replicate` is another separate mode (`comparison: replicate`): two runs of the same decoder, settings, items and batch size (other spec names or SHAs allowed)
uv run python scripts/word_rule_agreement.py --runs RUN_DIR... [--json OUT] [--datasets-dir DIR]   # R3 masked-word rule vs the final output's \p{L}+ words under prediction noise, per model and language; loads the tokenizer only, no GPU
uv run python scripts/fertility.py --out-dir DIR [--datasets-dir DIR] [--n-resamples N] [--seed S]   # table 35: tokens per word and % multi-token words on the FLORES+ references (1012 sentences per language); loads tokenizers only, no GPU
uv run python scripts/annotation_sheet.py --specs SPEC... --lang es|en --out-dir DIR [--tau T] [--seed S] [--top-up]   # table 36 sheet, key (it un-blinds: never share it) and second-labeller file; no GPU
uv run python scripts/table37.py power|table --items FILE... --out-dir DIR [--tau 1.5|2.0] [--draw-sizes mgsm=200,flores=962,ifeval=491] [--validation FILE]   # table 37 and the power recompute (SDE at m = 1 and 5, No reach); no GPU
uv run python scripts/smoke_ratio.py literature|table|memory ...   # tables 40 and 43 (literature range written before timing, smoke ratio, memory batch); no GPU
uv run python scripts/checkpoint4.py --pard-ifeval cp3|cp4 [--results-dir results] [--out-dir DIR] [--allow-missing]   # checkpoint 4 tables (L2R vs PARD Q1/Q2, §6 readings, decomposition, dose, sensitivities, square, lengths) from items.csv; no GPU
uv run python scripts/token_cost.py --out-dir DIR [--n-resamples N] [--seed S]; uv run --with matplotlib python scripts/nemotron_report.py --out-dir DIR --items RUN_ITEMS... [--ref-items REF_ITEMS...] --token-cost DIR/token_cost.csv [--tokenizer KEY] [--no-figures]   # per-language token cost, then Nemotron tables T1-T6 and figures A1-A3, B1-B3 (--no-figures: no matplotlib); no GPU
uv run python scripts/extractor_eval.py export --cells RUN_DIR... --items ITEMS_CSV... --out-dir DIR | score --sheet DIR/sheet.csv --key DIR/key.csv [--out F]   # blinded answer-extractor sheet: label sheet.csv only; key.csv un-blinds it (never share or commit it); no GPU
uv run python scripts/nemotron_smoke.py --out-dir DIR [--stub] [--sections parity,padding,memory,quality,agreement,saturation] [--batch-sizes 16,32,64] [--max-new-tokens N] [--seed S]   # Nemotron smoke: decodes on GPU, human-run, ask first; --stub is CPU (tiny random-weight model, mechanics only)
uv run python scripts/ft_data.py prompts --out OUT [--pilot] [--offline] | filter --run RUN --dataset PROMPTS [--tag TAG] [--allow-partial] | audit --run RUN --dataset PROMPTS --out-dir DIR --key-dir KEYDIR [--n N] [--seed S]   # ft-es data, no GPU. The other ft-es scripts are listed here, not chained: ft_train.py --arm m1|m2 --data TRAIN --out OUT [--lr F] [--max-steps N] [--micro-batch N] [--stop-at HH:MM] [--resume] (GPU: human-run, ask first); ft_diagnostics.py commits --runs RUN... --out CSV [--ar-teacher] (GPU only with --ar-teacher), argmax-compare --a KEY --b KEY --data VAL.jsonl --n-blocks N|all --seed S --out CSV and timing --spec SPEC (--models KEY... | --config CFG [--config CFG ...]) [--passes P] [--batch-size N] [--limit N] --out CSV, CFG = KEY[,lora_impl=IMPL][,decode_rows=all|active][,finished_rows=keep|drop] (--config: round-trip passes, per-item JSONL and a manifest with provenance next to the CSV; --limit N = first N sorted Spanish ids) (GPU: human-run, ask first); ft_report.py --items ITEMS... --runs-dir RUNS --out-dir DIR [--audit-out DIR] [--audit-labels SHEET --audit-key KEY] (no GPU); fwd_bench.py --spec SPEC --model ADAPTER_KEY --base-model BASE_KEY [--impls ...] [--batch-sizes ...] [--ctx ...] [--profile] --out DIR (speed microbenchmark on real PARD states: one denoise forward per LoRA impl and B, PARD-decision fidelity, compacted vs full; GPU: human-run, ask first; --device cpu for tests); speed_report.py --timing CSV --dataset DATASET --out-dir DIR [--reference-config ID] [--pair A B] [--reference-run RUN_DIR] (reads timing --config outputs: speed, accuracy, tokens per forward, NFE, output identity, paired CIs; loads the tokenizer only, no GPU); the data decode is bench.py run configs/experiments/ft-es-gen-pilot.yaml or ft-es-gen.yaml (GPU)
bash specs/comparison_experiment/worker/run.sh   # HUMAN-RUN on the L4 VM only: the autonomous checkpoint worker (claude-opus-5-5, xhigh; needs ANTHROPIC_API_KEY); job.sh is its GPU wrapper, never run it by hand. Experiment 2 (Nemotron): `WORKER_EXPERIMENT=nemotron bash ...` (checkpoints 1-2; refused while its specs have HUMAN-FILL/TO-CONFIRM or before results/nemotron/smoke/HUMAN_APPROVED). Experiment 3 (ft-es): `WORKER_EXPERIMENT=ft-es bash ...` (checkpoints 1-3; refused while `HUMAN-FILL` remains in its filled files or before `results/ft-es/smoke/HUMAN_APPROVED`; checkpoints 2 and 3 also need the previous checkpoint's `HUMAN_APPROVED`)
```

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
- Research note exists and is linked in the PR or commit (unless trivial).
- Vault updated if knowledge changed (new finding, decision, open question).
- At session end, write a log in `vault/60-logs/` (and a handoff prompt in `vault/70-prompts/` if work is unfinished). Claude Code: run skill `session-wrapup`. Other agents: follow `vault/60-logs/README.md` and `vault/70-prompts/README.md`.
- To continue earlier work, start from an `open` prompt in `vault/70-prompts/` and mark it `consumed` when done.

## Maintaining this file

Edit only via PR. Keep it under 150 lines. Add a rule only when an agent made a mistake without it; move knowledge to the vault.
