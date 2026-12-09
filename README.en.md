# dllm-planners

[Español](README.md) | **English**

## Overview

Research project at Universidad de San Andrés (UDESA) on **planners** for masked diffusion language models (dLLMs such as LLaDA, Dream and Fast-dLLM). A dLLM fills a sequence by revealing several tokens per denoising step, and a planner decides which positions to reveal at each step.

**The question.** Tokens revealed in the same step are sampled independently, so tokens that depend on each other, such as the pieces of one word, could in theory be revealed inconsistently. How often this happens, and what it costs, is unmeasured. Measuring it is the goal of Stage 1. We then ask which planner reveals tokens together in a better way.

**Why Spanish.** Spanish is a high-fertility language: a word is more likely to be split into several tokens than in English, so the effect, if it exists, should be larger. The project material reports this for LLaDA's tokenizer, but we have not re-measured it yet (see `vault/50-maps/open-questions.md`).

**Two stages.**

1. **Investigation**: observe how models and published planners reveal tokens in Spanish vs English, measure, and form hypotheses.
2. **Efficient planners**: compare planners on speed, quality and robustness at matched real compute, and design a better one.

**What the repo contains.**

- A **harness** (`src/dllm_planners/`): one decode loop, model adapters, pluggable planners and per-step traces.
- A **vault** (`vault/`): an Obsidian vault with literature, concepts, hypotheses, decisions and logs.
- A **trace viewer** (`web/`): a Next.js app backed by a read-only local Python API (FastAPI, `src/dllm_planners/api/`), per ADR-0012. The API, the trace logic and the viewer pages (runs list, single run viewer, comparator) are built (stage 1, on `main` since 2026-10-21). The Benchmarks section (experiments list, an experiment view with rates, intervals and paired differences, and a prompt view across every cell) and the viewer's sample selector are built too, pending human review; the API also reads `results/`, `configs/experiments/` and `datasets/` (ADR-0013, proposed), and every metric is shown as provisional. To run it: `uv run python scripts/serve.py` and `pnpm --dir web dev`, then open http://localhost:3000 (details in `web/README.md`). For the course engineering project there are also the Chat page (requests to the dLLM server, the reply replayed in the viewer; needs `serve.py --chat-model`, on GPU) and the Agentes, Personas and Conceptos pages (agent sessions with each event tagged by the agentic-AI concept it shows), built and tested on CPU only, not reviewed by a human.

## Plan

To be defined. The team has not discussed the plan yet and will define it together; open questions live in `vault/50-maps/open-questions.md`.

## Installation

Windows first (the team's setup); Linux differences are noted inline.

**1. Prerequisites**

- `git` and [`uv`](https://docs.astral.sh/uv/) (uv installs the Python version pinned in `.python-version`, 3.11).
- An NVIDIA GPU and driver. `pyproject.toml` pulls torch from the cu128 index and notes a driver >= 570.65 (Windows) / 570.26 (Linux). `scripts/run.py` requires CUDA.
- Turing GPUs (for example the RTX 2060) have no native bf16: `--dtype auto` picks fp16 there and bf16 on compute capability 8.0 or newer.

**2. Clone into a local folder outside OneDrive/Dropbox** (synced drives risk git corruption):

```powershell
git clone https://github.com/CiroVilmer/dllm-planners.git dllm-planners
cd dllm-planners
```

**3. Install dependencies and the git hook**

```powershell
uv sync
uv run pre-commit install
```

`uv sync` installs the `dev` and `api` groups by default (FastAPI and uvicorn, for the local API).

**4. Configure `.env`** (gitignored; the scripts load it themselves)

```powershell
copy .env.example .env      # Linux/macOS: cp .env.example .env
```

Uncomment `HF_HOME` and set it to a fast local folder outside any synced drive, for example `<drive>:\hf-cache` on Windows or `/home/<user>/hf-cache` on Linux. If it stays unset, Hugging Face uses its default cache in your user folder. Leave `HF_TOKEN` empty unless a gated model needs it.

**5. Download weights** (no model is loaded; revisions are pinned in `configs/models.yaml`; the script prints the folder and its size when done)

```powershell
uv run python scripts/download_models.py fast-dllm-v2-1.5b
```

`AGENTS.md` asks to check with the team before downloading anything larger than 2 GB. The vault estimates the 16-bit weights of Fast-dLLM v2 1.5B at about 3.1 GB (computed from the parameter count, not a measured download size). Registry models use `trust_remote_code: true`; the code that runs is pinned by revision SHA.

**6. Check the environment** (prints OS, torch, GPU, chosen dtype and which snapshots are present; loads no model)

```powershell
uv run python scripts/check_env.py
```

`--forward <key>` additionally loads that model on the GPU for one forward pass.

**7. First run** (loads weights on the GPU)

```powershell
uv run python scripts/run.py --model fast-dllm-v2-1.5b --prompt "Hola" --chat --planner threshold --tau 0.9 --max-new-tokens 64
```

| Flag | Meaning |
|---|---|
| `--model` | registry key; `fast-dllm-v2-1.5b`, `fast-dllm-v2-7b`, `qwen3-0.6b-mdlm`, `llada-8b-instruct` and `dream-7b-instruct` have an adapter |
| `--prompt TEXT` or `--prompt-file PATH` | exactly one is required |
| `--chat` | wrap the prompt in the chat template |
| `--planner threshold\|topk` | default `threshold`, which needs `--tau` (strict `>`, plus the best token). `topk` needs `--k`; on `qwen3-0.6b-mdlm` it accepts `--steps N` instead of `--k`. The flag that does not apply is rejected |
| `--steps N` | `qwen3-0.6b-mdlm` with `--planner topk` only: the step schedule of the official dLLM sampler for `--max-new-tokens` masks (`top-k-schedule`; NFE is the number of non-empty steps, at most `N`). Mutually exclusive with `--k` |
| `--block-size N` | `qwen3-0.6b-mdlm` only (default **32**, the dLLM authors' `chat.py` recipe): decode in semi-autoregressive blocks of `N` tokens, left to right, with the `--steps` schedule restarted in every block (`ceil(steps / blocks)` steps per block). A single block (`N >= --max-new-tokens`) fills the tail with `<\|endoftext\|>` and the answers stay a few words long. No divisibility is required: the last block may be partial. It also applies to `--planner threshold` and `--planner topk --k` (blocks of 32 by default), but only restricts the candidates to the current block: `--tau` and `--k` are unchanged and apply per step inside the block. That combination has no official oracle (the dLLM sampler only has the `--steps` schedule) |
| `--max-new-tokens N` | Fast-dLLM v2: multiple of 32, at least 32; `qwen3-0.6b-mdlm`: at least 1 (default 128) |
| `--dtype auto\|fp16\|bf16` | default `auto` |
| `--pairs-with KEY` | autoregressive models only: the dLLM they control; fixes the stop set and where the prompt comes from. Optional when the model has one pair, required when it has more than one |
| `--seed`, `--runs-dir` | default `0` and `runs/` |

Qwen3-0.6B MDLM with the default recipe (blocks of 32, 128 steps in total):

```powershell
uv run python scripts/run.py --model qwen3-0.6b-mdlm --prompt "Why is the sky blue?" --chat --planner topk --steps 128 --max-new-tokens 128
```

With a single block the model fills the tail with `<|endoftext|>` before writing content (with the official sampler: 10 content tokens on average against 111 with blocks of 32). `--block-size` equal to `--max-new-tokens` reproduces that single-block behaviour.

The command prints the run directory, token counts, NFE by role, the stop reason and the decoded text. Output lands in `runs/<run_id>/` (gitignored); a colliding run id gets a `-2`, `-3`, ... suffix. Layout: topic 5 under [Harness explained](#harness-explained).

**8. Tests**

```powershell
uv run pytest                # CPU only; tests that need a cached tokenizer skip if it is missing
uv run ruff check .
uv run pytest -m gpu         # loads weights on the GPU: human-run only
```

Ask the team before `uv run pytest -m gpu` on the shared 4090.

## Status

The harness core is implemented: one decode loop, adapters for Fast-dLLM v2 (block diffusion) and Qwen3-0.6B MDLM (full diffusion), the `top-k`, `top-k-schedule` (the dLLM sampler schedule) and `threshold` count rules with the `co-reveal` grouping rule, trace v0, and `scripts/run.py`.

| Model key (`configs/models.yaml`) | In the registry | Adapter: runs end to end with `scripts/run.py` |
|---|---|---|
| `fast-dllm-v2-1.5b` | yes | **yes** |
| `fast-dllm-v2-7b` | yes | **yes** (same code as the 1.5B; GPU parity: 15 of 15 on an L4, bf16) |
| `qwen3-0.6b-mdlm` | yes | **yes** (CPU oracle and GPU parity: 38 cases on an RTX 2060, fp16) |
| `llada-8b-instruct` | yes | **yes** (generalised MDLM adapter; CPU oracle against the dLLM sampler; GPU parity: 14 of 14 on an L4, bf16) |
| `dream-7b-instruct` | yes | **yes** (own adapter with sampling; needs `--planner topk --steps N`; CPU oracles against the official `generate`; GPU parity: 14 of 14 on an L4, bf16) |
| `qwen3-0.6b-ar` | yes | **yes, with real weights on the laptop** (2026-10-28: smoke, GPU parity and speed; see `vault/30-experiments/2026-10-28-ar-laptop-smoke.md`, not reviewed by a human) |
| `qwen2.5-1.5b-instruct-ar` | yes | **yes, with real weights on the laptop** (2026-10-28: smoke and GPU parity; same note) |
| `qwen2.5-7b-instruct-ar` | yes | not tested: weights not downloaded on Ciro's laptop, 2026-10-27 (only tokenizer and config in the cache) |
| `llama-3-8b-instruct-ar` | yes (gated) | not tested with weights: access approved 2026-10-27; weights not downloaded; stop ids and template verified 2026-10-31 at the pinned revision (no weights) |
| `nemotron-labs-diffusion-3b` | yes | **partial**: diffusion adapter with GPU token parity against the remote `generate` (tau 0.9; 30/32 prompts in bf16, 4/4 in fp32, 512 tokens, on an L4, 2026-11-28; measured, not reviewed by a human: `vault/30-experiments/2026-11-28-nemotron-smoke.md`). Not verified end to end with `scripts/run.py`; batching proposed (padded, B = 32), pending approval |
| `nemotron-labs-diffusion-3b-ar` | yes | **partial**: same weights in AR mode, with GPU token parity against the remote `ar_generate` (32/32 prompts, 512 tokens, on an L4, 2026-11-28; measured, not reviewed by a human). Batching proposed (padded, B = 32), pending approval |

Autoregressive baselines (`paradigm: autoregressive`, plan in `docs/plans/2026-10-27-ar-baselines.md`): an AR adapter inside the same loop, one token per forward and no mask. Its co-reveal is zero by construction: it is a control, not a measured effect. The comparison experiment adds paired dLLM-vs-AR contrasts (planned, `specs/comparison_experiment/`). In an experiment it is declared with `rate: {kind: autoregressive}` and `pairs_with`. For wall clock there is `scripts/speed_ar.py`: AR only, runs on GPU and is run by a person; it gives no dLLM numbers, because the trace loop is instrumented. On real weights, Ciro's laptop ran on 2026-10-28 the smoke of `qwen3-0.6b-ar` and `qwen2.5-1.5b-instruct-ar`, the GPU parity (3 of 3 test functions) and the speed of `qwen3-0.6b-ar` (batch 1 to 8) [measured: `vault/30-experiments/2026-10-28-ar-laptop-smoke.md`, not reviewed by a human]. Pending: the L4 timing and the 7B and 8B models. How to run them: `vault/55-runbooks/runbook-ar-baselines.md`.

Other grouping rules, metrics and analysis are planned, not implemented. Measured checks: parity with the official `generate()` of Fast-dLLM v2 1.5B (14 generation cases on an RTX 2060, fp16, Windows; see topic 6 under [Harness explained](#harness-explained)) and, on 2026-10-24 on an NVIDIA L4 in bf16, of Fast-dLLM v2 7B (15 of 15) and LLaDA-8B-Instruct (14 of 14), run by Ciro (`vault/10-research/investigations/2026-10-24-large-model-adapters.md`). Those conclusions are not yet reviewed by another team member. The Qwen3-0.6B MDLM adapter is checked against a verbatim transcription of the dLLM sampler on a CPU stub (`tests/oracle/test_qwen3_mdlm_stub.py`), and on GPU with the real weights (`tests/gpu/test_parity_qwen3_mdlm_gpu.py`): 38 of 38 cases identical in tokens and NFE, on an RTX 2060, fp16, Windows (see `vault/60-logs/2026-10-20-ciro-qwen3-mdlm-gpu-parity.md` and `vault/60-logs/2026-10-20-ciro-qwen3-mdlm-blocks.md`).

## Experiment 1 raw data

The generations, per-step traces (`runs/`), `items.csv` files, per-word scoring rows (`metrics/`) and worker traces of checkpoints 0 to 3 are not in git because of their size (about 2.8 GB compressed). They are in a Hugging Face dataset: **https://huggingface.co/datasets/CiroVil/dllm-planners-experiment-1**. The page is public; downloading the files needs an access request ("Request access") from a Hugging Face account, approved by hand. The annotation-sheet keys are not included.

One archive per checkpoint (`cp0-raw.tar.zst`, `cp1-raw.tar.zst`, `cp2-raw.tgz`, `cp3-light.tar.zst` and `cp3-heavy.tar.zst`) plus `SHA256SUMS`. Paths inside are relative to the repo root. From the repo root, with access approved:

```bash
uv run hf auth login                                   # read token of an approved account
uv run hf download CiroVil/dllm-planners-experiment-1 --repo-type dataset --local-dir ../dllm-planners-raw
(cd ../dllm-planners-raw && sha256sum -c SHA256SUMS)   # check before extracting
tar -I zstd -xf ../dllm-planners-raw/cp1-raw.tar.zst   # same for cp0, cp3-light and cp3-heavy
tar xzf ../dllm-planners-raw/cp2-raw.tgz
```

`items.csv` and `metrics/` can also be rebuilt on CPU from `runs/` (no GPU), with each cell's spec in `configs/experiments/` (`cp0-*`, `cp1-*`, `cp2-arms-*`, `cp3-*`):

```bash
uv run python scripts/bench.py score configs/experiments/cp1-main-mgsm.yaml --metric broken_words@2 --taus 1.5,2.0
uv run python scripts/bench.py aggregate configs/experiments/cp1-main-mgsm.yaml --metric broken_words@2
uv run python scripts/bench.py rows configs/experiments/cp1-main-mgsm.yaml
```

Tables, plots and report:

```bash
uv run python scripts/table37.py table --items results/cp1-main-mgsm/items.csv results/cp1-main-flores/items.csv results/cp1-main-ifeval/items.csv --out-dir results/comparison-final/checkpoint-1/tables
uv run python scripts/table37.py scores --items <the checkpoints' items.csv> --out-dir <folder>
# per-checkpoint plots: results/comparison-final/checkpoint-N/plots/make_plots.py (how to run it: the README.md in that folder)
uv run --no-project --with reportlab --with pillow python reports/experiment_1/build_pdf.py
```

## Harness explained

Click a topic to expand. Sources: `ARCHITECTURE.md`, the code in `src/dllm_planners/`, and the design note `vault/10-research/investigations/2026-10-19-harness-design.md`.

<details>
<summary><b>1. Architecture: who owns what</b></summary>

```mermaid
flowchart LR
    CLI["scripts/run.py"] --> REG["Registry<br/>configs/models.yaml<br/>HF revision SHA pinned"]
    REG --> AD["Model adapter<br/>models/fast_dllm_v2.py, qwen3_mdlm.py"]
    CLI --> PL["Planner<br/>grouping rule + count rule"]
    CLI --> WP["Window policy<br/>AbsoluteAlignedBlocks, SingleWindow, GenerationBlocks"]
    AD --> LOOP["Single decode loop<br/>decoding/loop.py"]
    PL --> LOOP
    WP --> LOOP
    LOOP --> RUN["runner.py<br/>run_and_write"]
    RUN --> TW["Trace writer<br/>trace/io.py"]
    TW --> OUT["runs/run_id/<br/>manifest.json, steps.jsonl, result.json"]
```

Invariants (from `ARCHITECTURE.md`):

- One loop owns the forward pass, the cache and the NFE counter. Nothing else calls the model.
- `Planner.select` is a pure policy: it never calls the model and never mutates state, and it returns a non-empty subset of the masked candidates.
- Planners never see model internals; adapters never see planners.
- Mask and stop ids are verified per adapter, never assumed; HF models are pinned by revision SHA.
- NFE (number of forward passes) is counted in the loop, never by formula.

</details>

<details>
<summary><b>2. One decode step</b></summary>

```mermaid
sequenceDiagram
    participant L as Loop
    participant A as Adapter
    participant P as Planner
    L->>A: forward_window(state, window)
    A-->>L: StepView (pos, tok, conf, entropy, top_ids, top_p, cost)
    Note over L: count 1 forward (NFE) and its wall time
    L->>P: select(view, state)
    Note over P: pure: grouping rule, then count rule
    P-->>L: Selection (positions, why, units)
    Note over L: validate: non-empty, no duplicates, inside candidates
    Note over L: state.reveal(positions, tokens)
    Note over L: append StepRecord
```

A window repeats this until it has no masked position left or the stop rule settles. The `StepView` carries, for each masked position of the window, the argmax token and its probability (`conf`), plus entropy and the top-5 candidates. The loop, not the planner, writes the tokens into the state.

</details>

<details>
<summary><b>3. Fast-dLLM v2: blocks, windows and forced reveals</b></summary>

```mermaid
flowchart LR
    PRE["Prompt<br/>n tokens"] --> PF["Prefill forward<br/>first (n // 32) * 32 tokens<br/>only if n > 32"]
    PF --> B1
    subgraph B1["Block 1: 32 positions aligned to the absolute position"]
        direction LR
        W1["window 1<br/>8 positions"] --> W2["window 2<br/>8"] --> W3["window 3<br/>8"] --> W4["window 4<br/>8"]
    end
    B1 --> C1["Commit forward<br/>whole block, cache updated"]
    C1 --> F1["Forced first token<br/>argmax, no threshold"]
    F1 --> B2["Block 2: next 32 positions, same shape"]
```

- Blocks are 32 positions aligned to the **absolute** position, not to the start of the generation. The first block therefore includes the tail of the prompt (`len(prompt) % 32` positions); windows made only of prompt tokens have no masked candidates and cost no forward.
- Each block is split into sub-windows of 8 positions, decoded left to right. For every decode forward the model is fed the whole block, but only the masked positions of the current window are candidates.
- The cache is prefix-only (`use_block_cache=False`). `prefill` forwards the first `(n // 32) * 32` prompt tokens when `n > 32`; if `n` is a multiple of 32 it also reveals one forced token (argmax of the last logit) as the first generated token.
- At the end of each block that did not stop, a **commit** forward writes the finished block into the cache and forces the first token of the next block. Forced reveals are recorded with `why` = `forced:prefill_argmax` or `forced:commit_argmax`.
- A prompt of exactly 32 tokens gets no prefill, so it never enters the cache. This quirk of the official code is reproduced on purpose for parity; the `chat-es-medium` parity case has such a prompt.
- Stop: the run ends when a stop token (`<|im_end|>`) is revealed and nothing before it is still masked (`stopped_by = stop_token`), otherwise after `max_new_tokens // 32` blocks (`length`).
- On `qwen3-0.6b-mdlm` (full diffusion, `early_exit=False`) the loop never exits early, like the official sampler: NFE is the length of the schedule (with blocks, the sum of each block's schedule; a stop token in an early block does not skip the later ones). `stopped_by = stop_token` means an end marker (`<|im_end|>`) was generated and the output is truncated there, not that decoding stopped early; this differs from Fast-dLLM v2, where it does end the run.

Block size 32 and window size 8 are the constants `BLOCK_SIZE` and `WINDOW_SIZE` in `src/dllm_planners/runs/profiles.py`, not command line flags.

</details>

<details>
<summary><b>4. Planners: grouping rule x count rule</b></summary>

```mermaid
flowchart LR
    V["StepView<br/>masked candidates of the window"] --> G["Grouping rule<br/>candidates to units"]
    G --> C["Count rule<br/>how many units to reveal"]
    C --> S["Selection<br/>positions to reveal"]
```

A planner is the composition of a grouping rule and a count rule (names per ADR-0001, provisional). Only combinations of implemented rules can run:

| Kind | Implemented | Planned (not implemented) |
|---|---|---|
| Grouping rule | `co-reveal`: one unit per position, nothing looks at words or neighbours | `one-per-word`, `word-serial`, `word-gated`, `random-paced` |
| Count rule | `top-k` (the `k` best units per step, ties to the lowest index); `top-k-schedule` (`top-k` with the `k` of each step taken from the dLLM sampler schedule; ties are resolved like `torch.topk` on the canvas vector, not to the lowest index); `threshold` (units with score strictly above `tau`, plus the best unit so a step is never empty) | `factor` |

`scripts/run.py --planner topk --k K` builds `top-k x co-reveal`; `--planner threshold --tau T` builds `threshold x co-reveal`. The code marks as a hypothesis that `co-reveal` matches the native Fast-dLLM v2 rule (ADR-0001 mapping, provisional); the mapping of published planners to grouping families is unverified.

Project rule: with one token per step all planners must be identical.

</details>

<details>
<summary><b>5. Trace files: what a run writes</b></summary>

```text
runs/<run_id>/                  # gitignored; run_id = UTC timestamp + model + planner + parameter
├── manifest.json               # once per run
└── samples/
    └── s0/                     # sample id (scripts/run.py writes one sample, "s0")
        ├── steps.jsonl         # one line per forward
        └── result.json         # per-token table and totals
```

- `manifest.json` (`schema_version: "trace/0"`): `run_id`, `created_at`, `git` (SHA, dirty flag, branch), `model` (key, `hf_id`, `revision`, mask and stop ids), `dtype`, `regime` (block and window size, cache mode, `max_new_tokens`, stop policy), `planner` (rules and parameters), `sampling`, `hardware`, `versions`, `dataset`, `oracle`.
- `steps.jsonl`: one row per forward, with `role` (`prefill`, `decode` or `commit`). Decode rows hold the candidates the planner saw (`cand`, `conf`, `entropy`, `top_ids`, `top_p`) and what it picked (`chosen`, `tok`, `why`, `chosen_conf`, `chosen_rank`, `group`, `units`), plus `cost` (tokens processed, context length, forward and select times, running NFE).
- `result.json`: prompt and output ids and text, `stopped_by`, a `tokens` table (`pos`, `piece`, `reveal_fwd`, `reveal_group`, `reveal_unit`, `conf`, `rank`, `forced`, `word_id_true`, `is_word_start_true`) and `totals` (`nfe_by_role`, `nfe_total`, `nfe_per_token`, `wall_s`, ...). The word definition is provisional (a run of non-whitespace characters).

Every row carries the schema version; changes add fields and never reinterpret old ones. Only small aggregates derived from runs are committed, under `results/`.

</details>

<details>
<summary><b>6. Validation and parity</b></summary>

- **CPU tests** (`uv run pytest`): a stub of the v2 model, `tests/support/official_v2.py` (a transcription of the official `generate()` used as an oracle), planner contract tests, window and stop tests, and trace round-trips. For Qwen3 MDLM: `tests/support/official_mdlm.py` (a verbatim copy of dLLM's `MDLMSampler.sample` at the pinned commit, hash-checked by a test) against the adapter and loop on a stub, in fp32, fp16 and bf16: same ids and same forward count. Measured on CPU, not with the real weights.
- **Qwen3 MDLM GPU parity** (`uv run pytest -m gpu tests/gpu/test_parity_qwen3_mdlm_gpu.py`, human-run): 6 prompts (chat in Spanish and English, one raw) x 4 `(max_new_tokens, steps)` single-block configurations, 4 chat prompts x 3 block recipes `(max_new_tokens, block_size, steps)` = (128, 32, 128), (128, 32, 64) and (256, 64, 256) (the authors' `chat.py`, the same with half the steps, and the model card), and 2 cases with the mask token suppressed; compares the whole canvas and the NFE with the official sampler. Status: 38 of 38 on an RTX 2060, fp16 (26 single-block, 12 with blocks).
- **GPU parity** (`uv run pytest -m gpu tests/gpu`, human-run): compares the harness with the official `generate()` of the pinned Fast-dLLM v2 1.5B (or the 7B with `DLLM_PARITY_MODEL=fast-dllm-v2-7b`) on 7 prompts (chat in Spanish and English, plus raw prompts of 20, 32, 40 and 64 tokens that cover each prefill branch) and 2 values of `tau` (1.0 and 0.5). It checks that the output ids are identical and that the harness NFE equals the number of official `forward` calls.
- **Measured result** (draft vault log `vault/60-logs/2026-10-20-ciro-harness-gpu-parity.md`, run by Ciro on 2026-10-20): 14 of 14 cases identical in ids and NFE; greedy, fp16, RTX 2060, Windows, one model revision.
- **Not shown**: bf16, other GPUs or kernels, other planners (only the native `threshold x co-reveal` has an official oracle), other models. Not yet reviewed by a human.

</details>

<details>
<summary><b>7. Adding a model</b></summary>

1. Add an entry to `configs/models.yaml` (`hf_id`, pinned `revision`, `mask_token_id`, `paradigm`, `loader`, `trust_remote_code`, `default_dtype`, `note`).
2. Implement the `ModelAdapter` protocol (`decoding/protocols.py`) in `models/`: a `ModelSpec` (mask id, stop ids, native block, logit shift), `prefill`, `forward_window` returning a `StepView`, and `after_window` for any forced forward. Verify mask and stop ids against the tokenizer in the loader, as `load_fast_dllm_v2` does.
3. Pick a window policy (`AbsoluteAlignedBlocks` for block diffusion, `SingleWindow` or `GenerationBlocks` for full diffusion) and add a `ModelProfile` to the `PROFILES` dict of `src/dllm_planners/runs/profiles.py` (loader, window policy, stop policy, regime, chat-template kwargs; the full-diffusion example is `qwen3-0.6b-mdlm`, with `StopPolicy(early_exit=False)` and the `top-k-schedule` count rule).
4. Add a parity test against the reference implementation, and a CPU stub test.

</details>

<details>
<summary><b>8. Adding a planner</b></summary>

1. Add a new rule class, not a new branch in the loop: a count rule in `decoding/planners/count.py` (`choose`, `params`) or a grouping rule in `decoding/planners/grouping.py` (`units`). Names follow ADR-0001 (never letters).
2. Wire the name into `build_planner` in `decoding/planners/planner.py`, and into the `--planner` choices of `scripts/run.py` if it should be reachable from the CLI.
3. Add contract tests in `tests/unit/test_planners.py`: purity (no state mutation), a non-empty subset of the candidates, and the identity at one token per step.

</details>

## Fine-tune ft-es (Nemotron in Spanish)

A LoRA experiment on `nemotron-labs-diffusion-3b`: fine-tuning in Spanish by self-distillation from its own AR mode. Staged plan: `docs/plans/2026-12-02-nemotron-spanish-finetune.md` (S1 to S6, at the end). Design: `vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-design.md`. The decision to put training in the project's scope is ADR-0016, **proposed, not accepted**.

Status [measured: CPU tests, not reviewed by a human]: the data, training, diagnostics, report and the worker's `ft-es` case are built and tested on CPU with a tiny random-weight model. Nothing has run yet on real weights [not run]. Until S3 these are `HUMAN-FILL`: the 8 `fingerprint` values in `configs/models.yaml` (`-ft-m1`, `-ft-m2` and their `-p25`, `-p50`, `-p75`), the same 8 rows of `specs/ft_es_experiment/preregistration.md`, Ciro's and Juan's predictions in that preregistration, and the 3 cap rows of the worker's prompt. Until then the loader rejects the adapter keys and the worker refuses to start [hypothesis: read from the code, not run].

Execution rules: every command that loads weights on a GPU is human-run; ask the group first. The worker's steps (S4 and S6) run through `job.sh` on the L4 and are not repeated by hand unless asked. Data and adapter outputs go to `datasets/ft-es/` and `artifacts/ft-es/`, which git ignores. The audit key is never shared or committed.

Gradients are clipped at L2 norm 1.0 by default (`--max-grad-norm`, Ciro 2026-12-03); the pre-clip norm is logged.

Workflow order:

1. **S1, smoke on pilot data (human, GPU).** Generate the pilot and filter it. Test the adapter on GPU with the default test, without `FT_RECORD`. Measure memory, throughput and resume with `ft_train.py` in a folder outside `artifacts/ft-es/m1` (that is the registry path). Decide the LR. Prerequisites for S1 and S2: the fastText model from `scripts/fetch_lid.py`; an HF token with FLORES+ access in `.env` (gated dataset); the Hunspell dictionaries from `scripts/fetch_dictionaries.py` (`ft_report` rescores FLORES with them); and the NLD weights (about 7.76 GB, ask the group before downloading). Then a person reviews and creates `results/ft-es/smoke/HUMAN_APPROVED`.
2. **S2, full data (human).** Generate the full set with `ft-es-gen.yaml`, filter it, audit it (a person labels `sheet.csv`), and freeze `train-v1.jsonl` by sha256.
3. **S3, training (human, GPU).** Before starting: Ciro's and Juan's predictions, written and frozen. Then: M1 and M2 from the same frozen initial adapter, into `artifacts/ft-es/m1` and `artifacts/ft-es/m2`, with `--stop-at` and then `--resume`; at the lab, run it inside tmux with `--stop-at`, because SIGHUP is not handled and a second Ctrl-C is swallowed. Before evaluating, compare `lora_init_sha256` in the `manifest.json` of both arms: they must be equal. Then: copy `artifacts/ft-es/` and `datasets/ft-es/val-v1.jsonl` (with its sha256) to the L4; compute the 8 fingerprints with `adapter_fingerprint` from `models/nemotron_lora.py` over each `ckpt-p*` (there is no script for this yet); replace the `HUMAN-FILL` values in `configs/models.yaml`, in the preregistration and in the prompt; and, on a clean L4 checkout, run `bench.py plan` for every ft-es spec. Commit the filled registry, preregistration and worker prompt before the first worker launch: the launcher records the git dirty flag, and a later commit blocks resuming half-run cells. Before S4, as a dry run on the VM, run `bench.py score` on an existing Nemotron spec with `HF_HUB_OFFLINE=1`, to check that scoring works offline (the worker's jobs run with it).
4. **S4, worker checkpoint 1 (L4, through `job.sh`).** After `results/ft-es/smoke/HUMAN_APPROVED`, the worker runs in order: the strict gate of the trained adapters, the two c1 specs, `bench.py score` and `rows`, D1 with `--ar-teacher`, D2b, the timing, and the checkpoint's `ft_report`. Everything lands under `results/ft-es/checkpoint-1/`. The gate accepts only its own record: a JSON written by hand in that folder does not count. A person reviews it and creates `results/ft-es/checkpoint-1/HUMAN_APPROVED`.
5. **S5, PDF report (human).** Models side by side with difference columns. A person labels the MGSM-es audit sheet; then `ft_report` is run again with the labels, into a new output folder, to add the corrected Q2.
6. **S6, worker checkpoints 2 (E5) and 3 (E2).** Checkpoint 2 needs `results/ft-es/checkpoint-1/HUMAN_APPROVED`; checkpoint 3 needs `results/ft-es/checkpoint-2/HUMAN_APPROVED`.

Specs: `configs/experiments/ft-es-gen-pilot.yaml` and `ft-es-gen.yaml` (decode the data in AR mode), `ft-es-c1-mgsm-es.yaml`, `ft-es-c1-mgsm-en.yaml`, `ft-es-c2-flores.yaml` and `ft-es-c3-tau.yaml` (evaluation), and `specs/ft_es_experiment/preregistration.md`.

```bash
# S1-S2: data (no GPU). --offline: HF cache only
uv run python scripts/ft_data.py prompts --out datasets/ft-es/prompts-pilot-v1.jsonl --pilot
uv run python scripts/ft_data.py prompts --out datasets/ft-es/prompts-v1.jsonl
uv run python scripts/bench.py run configs/experiments/ft-es-gen-pilot.yaml --no-report   # GPU: human-run, ask first (S1); in S2, configs/experiments/ft-es-gen.yaml
uv run python scripts/ft_data.py filter --run runs/<run_id> --dataset datasets/ft-es/prompts-pilot-v1.jsonl --out-dir datasets/ft-es --tag pilot-v1
uv run python scripts/ft_data.py filter --run runs/<run_id> --dataset datasets/ft-es/prompts-v1.jsonl --out-dir datasets/ft-es --tag v1
uv run python scripts/ft_data.py audit --run runs/<run_id> --dataset datasets/ft-es/prompts-v1.jsonl --out-dir datasets/ft-es/audit-v1 --key-dir datasets/ft-es/audit-v1-key

# S1, S3: training. GPU: human-run, ask first. --resume continues with the same arguments
uv run python scripts/ft_train.py --arm m1 --data datasets/ft-es/train-pilot-v1.jsonl --out artifacts/ft-es/smoke-m1 --lr LR --max-steps H --micro-batch N --stop-at HH:MM   # S3: --data datasets/ft-es/train-v1.jsonl --out artifacts/ft-es/m1; M2: --arm m2 --out artifacts/ft-es/m2

# S1: adapter test with the default (random adapter, no FT_RECORD). GPU: human-run, ask first
uv run pytest -m gpu tests/gpu/test_ft_adapter_gpu.py

# S5: report and audit (no GPU). The audit outputs go to git-ignored paths
uv run python scripts/ft_report.py --items results/ft-es-c1-mgsm-es/items.csv results/ft-es-c1-mgsm-en/items.csv --runs-dir runs --out-dir results/ft-es/report-s5 --audit-out datasets/ft-es/audit-eval   # writes datasets/ft-es/audit-eval/sheet.csv; the key goes to artifacts/ft-es/eval-audit-key/
uv run python scripts/ft_report.py --items results/ft-es-c1-mgsm-es/items.csv results/ft-es-c1-mgsm-en/items.csv --runs-dir runs --out-dir results/ft-es/report-s5-q2 --audit-labels <labelled sheet>.csv --audit-key artifacts/ft-es/eval-audit-key/eval_audit_key.csv

# S4, S6: worker, HUMAN-RUN on the L4 (job.sh). What follows is run by the worker; do not repeat it by hand unless asked
WORKER_EXPERIMENT=ft-es bash specs/comparison_experiment/worker/run.sh
# checkpoint 1 gate (job.sh start c1-gate --gpu -- ...): the only command that writes adapter_acceptance.json
FT_REQUIRE_KEYS=1 FT_ADAPTER_KEYS=nemotron-labs-diffusion-3b-ft-m1,nemotron-labs-diffusion-3b-ft-m2 FT_RECORD=results/ft-es/checkpoint-1/adapter_acceptance.json uv run pytest -m gpu tests/gpu/test_ft_adapter_gpu.py
uv run python scripts/ft_diagnostics.py commits --runs <M0, M1 and M2 PARD tau 0.9 runs of ft-es-c1-mgsm-es> --out results/ft-es/checkpoint-1/tables/d1/commits.csv --ar-teacher
uv run python scripts/ft_diagnostics.py argmax-compare --a nemotron-labs-diffusion-3b-ft-m1 --b nemotron-labs-diffusion-3b-ft-m2 --data datasets/ft-es/val-v1.jsonl --n-blocks all --seed 0 --out results/ft-es/checkpoint-1/tables/d2b/argmax.csv
uv run python scripts/ft_diagnostics.py timing --spec configs/experiments/ft-es-c1-mgsm-es.yaml --models nemotron-labs-diffusion-3b nemotron-labs-diffusion-3b-ft-m1 nemotron-labs-diffusion-3b-ft-m2 --out results/ft-es/checkpoint-1/tables/timing/timing.csv
uv run python scripts/ft_report.py --items results/ft-es-c1-mgsm-es/items.csv results/ft-es-c1-mgsm-en/items.csv --runs-dir runs --out-dir results/ft-es/checkpoint-1/tables/report-<UTC>

# Speed options for the adapter model (vault/10-research/investigations/2026-12-05-ft-es-speed-plan.md). GPU: human-run, ask first
# phase 1: microbenchmark of one forward per LoRA implementation and B, PARD-decision fidelity, compaction
uv run python scripts/fwd_bench.py --spec configs/experiments/ft-es-c1-mgsm-es.yaml --model nemotron-labs-diffusion-3b-ft-m2 --base-model nemotron-labs-diffusion-3b --batch-sizes 1,2,4,8,16,32 --ctx 150,450 --warmup 10 --repeats 50 --fidelity-every 4 --fidelity-max 40 --profile --out results/ft-es/speed/fwd-bench
# phase 2: end-to-end time per configuration (model, lora_impl, decode_rows, finished_rows), two round-trip passes, per-item outputs as JSONL
uv run python scripts/ft_diagnostics.py timing --spec configs/experiments/ft-es-c1-mgsm-es.yaml --config nemotron-labs-diffusion-3b --config nemotron-labs-diffusion-3b,decode_rows=active --config nemotron-labs-diffusion-3b-ft-m2 --config nemotron-labs-diffusion-3b-ft-m2,lora_impl=fused-bf16,decode_rows=active --passes 2 --out runs/speed/ft-es-phase2/b32.csv
# phase 3 (no GPU): reads the timing outputs: speed, accuracy, tokens per forward, NFE, output identity, paired CIs
uv run python scripts/speed_report.py --timing runs/speed/ft-es-phase2/b32.csv --dataset datasets/mgsm-cot-0shot-v1-main.jsonl --out-dir results/ft-es/speed/phase2-b32
```

`ft_train.py` exit codes: 0 finished normally (the summary says whether it diverged); 3 graceful stop (`--stop-at`, SIGTERM or SIGINT), continued with `--resume`; 4 non-finite loss or gradient. The full arguments of each script are in `--help`.

## Repo map

`ARCHITECTURE.md` has the codemap and design intent; `scripts/README.md` documents the scripts (including `scripts/speed_ar.py`, the AR baselines' wall clock, run by a person on GPU); `docs/plans/2026-10-19-harness-core.md` records what was built and why. `web/` holds the Next.js trace viewer (see `web/README.md` and `web/AGENTS.md`); the read-only local API that feeds it is in `src/dllm_planners/api/` (ADR-0012). Agent rules are in `AGENTS.md` (Claude Code reads `CLAUDE.md`, which imports it).

## Vault (Obsidian)

All project knowledge (literature, concepts, hypotheses, decisions, experiments) lives in `vault/`. In Obsidian choose "Open folder as vault" and select the `vault/` folder (not the repo root). Start at `vault/README.md`. Notes are in Spanish.

## Team

Ciro Vilmer, Baltasar Oostdijk, Lorenzo Door, Franco Sandri.

## Docs

- `vault/50-maps/project-overview.md`: project entry point
- `vault/40-decisions/`: decisions (ADRs)
- `vault/90-attachments/`: source PDFs
- `.github/pull_request_template.md`: PR checklist (research note link required)
