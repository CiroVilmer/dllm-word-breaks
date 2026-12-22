# scripts/

Thin command-line entry points (run with `uv run python scripts/<name>.py`). Logic lives in
`src/dllm_planners/`; scripts only parse arguments, call the library and write outputs.

## Local setup

1. `uv sync`, then copy `.env.example` to `.env` (gitignored) and set `HF_HOME` to a fast local,
   non-OneDrive folder. The scripts load `.env` themselves.
2. Download weights (no model is loaded; revisions come from `configs/models.yaml`):

   ```
   uv run python scripts/download_models.py fast-dllm-v2-1.5b qwen3-0.6b-mdlm
   ```

3. Check the environment (OS, torch/transformers, GPU, dtype, which snapshots are present):

   ```
   uv run python scripts/check_env.py
   ```

4. Run one forward pass of a model on the GPU (loads weights, prints logits shape, peak VRAM, time):

   ```
   uv run python scripts/check_env.py --forward fast-dllm-v2-1.5b
   uv run python scripts/check_env.py --forward qwen3-0.6b-mdlm
   ```

5. Decode one prompt and write a trace (loads weights on the GPU):

   ```
   uv run python scripts/run.py --model fast-dllm-v2-1.5b --prompt "Hola" --chat --planner threshold --tau 0.9 --max-new-tokens 64
   ```

   `--planner threshold` takes `--tau`, `--planner topk` takes `--k`; `--prompt-file` replaces
   `--prompt`; `--max-new-tokens` is a multiple of 32 for Fast-dLLM v2 and at least 1 for
   `qwen3-0.6b-mdlm`, which also takes `--planner topk --steps N` (official step schedule, instead of
   `--k`), for example `--model qwen3-0.6b-mdlm --chat --planner topk --steps 128 --max-new-tokens 128`.
   `qwen3-0.6b-mdlm` also takes `--block-size N` (default 32, the dLLM authors' chat recipe): blocks of
   `N` tokens decoded left to right, the `--steps` schedule restarting in each block
   (`ceil(steps / blocks)` per block, no divisibility needed). A single block (`N >= --max-new-tokens`)
   fills the tail with `<|endoftext|>`. With `--planner threshold` or `--planner topk --k` the blocks
   only restrict the candidates to the current block; `--tau` and `--k` apply per step unchanged.
   The run goes to `runs/<run_id>/` (see below);
   a colliding run id gets a `-2`, `-3`, ... suffix. Needs CUDA.

6. GPU tests (load weights on the GPU; excluded from the default `uv run pytest`). Human-run only,
   ask first because the GPU is shared:

   ```
   uv run pytest -m gpu tests/gpu
   ```

7. Read-only trace API for the viewer in `web/`: bound to `127.0.0.1`, one process, reads `runs/`,
   loads no model and needs no GPU. The web app reaches it through the Next.js rewrite `/api/:path*`.
   Options: `--runs-dir PATH`, `--port N` (default 8000).

   ```
   uv run python scripts/serve.py
   ```

8. After any change to an API route or to a response model, regenerate the OpenAPI document
   (`web/openapi.json`; no server, no GPU), then the web types with `pnpm --dir web gen:types`:

   ```
   uv run python scripts/export_openapi.py
   ```

9. AR wall clock: `speed_ar.py` (GPU, human-run; run once on Ciro's laptop on 2026-10-28 for `qwen3-0.6b-ar`, batch 1 to 8; not run on L4). It times `model.generate` for one
   autoregressive model and never a dLLM (every output says `"scope": "ar-only"`). The prompts, the
   `max_new_tokens` and the dtype come from the paired bench cell in the spec (default
   `configs/experiments/h001-smoke.yaml`); the stop ids come from the registry pair. Ask before a run on
   the shared GPU; the L4 is the planned machine.

   ```
   uv run python scripts/speed_ar.py --model qwen3-0.6b-ar --pairs-with qwen3-0.6b-mdlm --max-batch 8 --warmup 2 --repeats 3
   ```

   `--spec PATH` picks another bench spec. `--limit N`, `--max-new-tokens N` and `--dtype` override the
   bench values, and each override that differs is printed as a warning and recorded in the output.
   `--fixed-length` forces exactly N new tokens. `--max-batch` sweeps batch 1, 2, 4, ... up to that value
   and stops at the first OOM. `--warmup` and `--repeats` set the warmup generates and the timed
   repeats (defaults 2 and 3); `--seed` (default 0) and `--out-dir` (default `runs/speed/`) are the
   other options. Each batch size writes `runs/speed/<UTC>-<model>-b<batch>.json` (gitignored; nothing
   goes to `results/`). Before quoting a number, read `scope`, `bench_alignment` (`matches_bench`),
   `latency_unit` and `tokens_per_s_definition` in the file.

   The AR run path, `scripts/run.py`, takes the same `--pairs-with` (optional when the model has one pair)
   and rejects `--tau`, `--k`, `--steps` and `--block-size` for an AR model: it decodes one token per forward.

10. Benchmark datasets (no GPU, no weights): `build_benchmarks.py` downloads the frozen revisions
    of MGSM, IFEval / IFEval_es, MMLU-ProX-Lite and FLORES+ (gated: needs an HF token with access)
    and writes the datasets, their splits and `<name>-v1.meta.json` under `datasets/`
    (`datasets/README.md`). FLORES+ text goes to the gitignored `datasets/gated/`.

    ```
    uv run python scripts/build_benchmarks.py build [NAME ...] [--offline]   # write the files
    uv run python scripts/build_benchmarks.py build --check                 # verify the recorded sha256
    uv run python scripts/build_benchmarks.py lengths [NAME ...] [--json PATH]   # prompt tokens per model
    ```

    `lengths` loads tokenizers only and reports median / p95 / max prompt tokens with the chat
    template, per model x benchmark x language, and the items whose prompt + cap exceed the context.

11. Broken words v2 and contrasts (no GPU, no weights):

    ```
    uv run python scripts/fetch_dictionaries.py [--lang LANG ...]   # Hunspell dictionaries into .cache/ (sha256-checked); no --lang = every language of broken_words@2 (es, en, de, fr, ru, sw, te; bn has none)
    uv run python scripts/broken_words_floor.py [--model KEY]   # clean-text false-positive floor of v1/v2 on MGSM; tokenizer only
    uv run python scripts/broken_words_probes.py [--spec <spec.yaml> --runs-dir DIR]   # v2 smoke probes: synthetic truncations, enclitics, empty-text pieces
    uv run python scripts/time_contrasts.py   # CPU wall clock of analysis.contrasts.bootstrap_contrast on synthetic data; writes nothing
    uv run python scripts/fetch_lid.py   # fastText lid.176.bin for language_fidelity@1 into .cache/ (sha256-checked)
    uv run python scripts/fetch_languagetool.py   # LanguageTool 6.8 for grammar@1 into .cache/ (sha256 + stamp); running it needs Java >= 17
    uv run python scripts/language_metrics_smoke.py [--no-grammar] [--no-requested]   # sanity check on prompts + hand-made strings
    ```

    `bench.py score|aggregate --metric language_fidelity@1|grammar@1` are opt-in (no export-annotation for them). `bench.py rows <spec.yaml>` writes the per-item rows `results/<exp>/items.csv`.

## Run layout (gitignored `runs/`)

```
runs/<run_id>/
├── manifest.json                  # schema trace/0: git SHA + dirty, model revision, dtype, planner, versions
└── samples/<sample_id>/
    ├── steps.jsonl                # one line per forward (prefill, decode, commit)
    └── result.json                # per-token table (reveal forward, confidence, word ids) and totals
```

Only small aggregates derived from runs are committed, under `results/`.

## Command reference

Every command with its flags and what it needs. It moved here from `AGENTS.md`, which keeps the daily ones.
Whatever loads weights or decodes on the GPU is human-run: ask first.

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
