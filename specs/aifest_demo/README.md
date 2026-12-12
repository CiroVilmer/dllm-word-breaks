# AI Fest demo runs (2026-12-12): L4 launch kit

Demo material, **not paper data**. Three GPU jobs on the L4 VM, HUMAN-RUN:

1. **Demo traces**: `configs/experiments/demo-aifest-es.yaml` (50 Spanish chat prompts of
   `datasets/es-handwritten-v1.jsonl`, an agent draft without human review). Nemotron-Labs-Diffusion-3B
   M0, M1, M2 at PARD tau 0.9 and at top-k k = 4, plus the AR mode of the same weights, engine batched, **B = 1** (so a trace's `fwd`
   index is the answer's own forwards, not the batch's), max_new_tokens 512, seed 0. 350 samples.
2. **Fair B = 1 timing** of base vs LoRA, on the existing spec `configs/experiments/ft-es-c1-mgsm-es.yaml`,
   the same 50 MGSM-es items, B = 1 and 2 passes as `results/ft-es/speed/phase2-b1/` (that measurement
   had M0 and M2 only), plus M1. Five configs: M0, M1 peft-fp32, M1 merged-bf16, M2 peft-fp32,
   M2 merged-bf16.
3. **Prose timing data** (step 4d): the same B = 1 timing (M0, M1 merged-bf16, M2 merged-bf16, 2 passes) on the
   50 Spanish prompts, from the timing-only spec `configs/experiments/demo-aifest-es-timing.yaml`. Raw data
   only; its report comes after the fest.

Run order: the spec header's "Cells, in run order (a --max-hours cap drops whole cells from the end)" is
inaccurate. The bench runs the cells grouped by model load, in order of first appearance (M0 PARD, M0 top-k,
M1 PARD, M1 top-k, M2 PARD, M2 top-k, AR), and a cap stops after the sample in progress, so it can leave a
cell partial. The spec file is kept byte-identical to its ffaa350 version anyway: the runs record its
sha256 (`ca3fef8db85d...`).

`demo-aifest-es` itself cannot be timed: `ft_diagnostics.py timing` needs exactly one batched cell per model
key without `conf_scale` (`_timing_cell`), and M0, M1 and M2 each have two in it (PARD and top-k); it refuses
with "the spec needs exactly one batched cell of this model without conf_scale, found 2". So the prose timing
uses a separate timing-only spec, `configs/experiments/demo-aifest-es-timing.yaml` (M0, M1, M2 at PARD tau 0.9,
batched 1, the same prompts, max_new_tokens and seed; never given to `bench.py run`), in step 4d. Only the raw
timing data is collected tonight: `speed_report.py` reads MGSM datasets only, so the prose speed report waits
for a non-MGSM mode of it (after the fest).

Budget: cap the VM at 4 h, within the 8 VM-hour budget Ciro set (2026-12-11). Expected time [hypothesis, not measured on prose: from 4.4 s per sample for
M0 at B = 1 on MGSM-es, `results/ft-es/speed/phase2-b1/summary.md`, and 512 new tokens at most]: the
demo decode about 30-60 min (7 cells, 350 samples; the AR cell decodes one token per forward, so it is
likely the slowest), the MGSM timing about 45-60 min (500 timed samples plus loads and warm-ups); the prose timing (step 4d,
3 configs x 2 passes x 50 prompts, 512 new tokens) was not estimated.
`bench.py plan` on the VM printed "estimated 0.14 h" for the demo spec, from its fallback constants
(2.2 s/sample PARD, 0.6 s/sample top-k, which it labels rough extrapolations); the AR cell has no
fallback constant, so that estimate leaves it out. The demo bench run was launched with a 1.5 h cap
(`demo-aifest-es:1.5`). On the laptop the plan took 8.5 min (adapter fingerprints hashed from OneDrive);
expect it to take minutes on the VM too.

## VM facts

- VM `cv-l4`, project `dllm-planners-baltasar`, zone `us-central1-c`; user on the VM `cirov` (the 2026-12-09 setup; `cvilmer` has no repo there); repo at
  `~/dllm-planners`, at commit `f881851`.
- Weights and the M1/M2 adapters (`artifacts/ft-es/`, gitignored) were put on the VM on 2026-12-09.
  Check them with `bench.py plan` (step 3): it recomputes the adapter fingerprints and refuses a cell
  whose files do not match `configs/models.yaml`.
- The VM has no git credentials: code arrives by `git bundle`.

## Steps

Laptop commands are for Git Bash (or PowerShell) from the main checkout root,
`C:/Users/cirov/OneDrive/Documentos/GitHub/dllm-planners` (the bundle is created there and copied from
there; the archive is copied back there); on Windows give `gcloud compute scp` full paths and
`--strict-host-key-checking=no`.

### 1. Cap and start the VM (laptop)

The cap is set while the VM is stopped:

```
gcloud compute instances stop cv-l4 --zone us-central1-c --project dllm-planners-baltasar
gcloud compute instances set-scheduling cv-l4 --zone us-central1-c --project dllm-planners-baltasar --max-run-duration=4h --instance-termination-action=STOP
gcloud compute instances start cv-l4 --zone us-central1-c --project dllm-planners-baltasar
```

### 2. Bring the code (laptop, then VM)

```
# laptop, main checkout root (C:/Users/cirov/OneDrive/Documentos/GitHub/dllm-planners)
git bundle create demo.bundle f881851..cv/feat-nemotron-demo
gcloud compute scp C:/Users/cirov/OneDrive/Documentos/GitHub/dllm-planners/demo.bundle cirov@cv-l4:/home/cirov/demo.bundle --zone us-central1-c --project dllm-planners-baltasar --strict-host-key-checking=no

# VM (gcloud compute ssh cirov@cv-l4 --zone us-central1-c --project dllm-planners-baltasar)
cd ~/dllm-planners
git fetch ~/demo.bundle cv/feat-nemotron-demo && git checkout -B cv/feat-nemotron-demo FETCH_HEAD && uv sync --locked
git log --oneline -1   # must be the bundled branch tip
```

### 3. Checks (VM, no GPU work)

```
export PATH="$HOME/.local/bin:$PATH"
nvidia-smi   # the L4, no compute process
uv run python scripts/bench.py plan configs/experiments/demo-aifest-es.yaml --check-prompts      # must print "no problems"
uv run python scripts/bench.py plan configs/experiments/ft-es-c1-mgsm-es.yaml --check-prompts    # adapter fingerprints for M1/M2
```

### 4. Run, inside tmux (VM)

```
tmux new -s cv-demo
cd ~/dllm-planners && export PATH="$HOME/.local/bin:$PATH"

# 4a. demo traces first: plan, run (--max-hours 1.5), status, report, broken_words@2, rows; log in results/demo-aifest/RUNLOG.md
# (the last step, rows, fails for this dataset and the script exits 1: see "run_gpu.sh and rows" below)
GAPS_SPECS="demo-aifest-es:1.5" GAPS_OUT=results/demo-aifest bash specs/paper_gaps/run_gpu.sh

# 4b. then the fair B = 1 timing (one job, five configs, two passes: given order, then reversed)
uv run python scripts/ft_diagnostics.py timing --spec configs/experiments/ft-es-c1-mgsm-es.yaml \
  --config nemotron-labs-diffusion-3b \
  --config nemotron-labs-diffusion-3b-ft-m1 \
  --config nemotron-labs-diffusion-3b-ft-m1,lora_impl=merged-bf16 \
  --config nemotron-labs-diffusion-3b-ft-m2 \
  --config nemotron-labs-diffusion-3b-ft-m2,lora_impl=merged-bf16 \
  --passes 2 --batch-size 1 --limit 50 \
  --out results/ft-es/speed/demo-b1/timing/b1.csv

# 4c. then the report (CPU, tokenizer only)
uv run python scripts/speed_report.py --timing results/ft-es/speed/demo-b1/timing/b1.csv \
  --dataset datasets/mgsm-cot-0shot-v1-main.jsonl --out-dir results/ft-es/speed/demo-b1

# 4d. then the prose timing (data only): timing-only spec, one batched cell per key, B = 1, two passes
uv run python scripts/ft_diagnostics.py timing --spec configs/experiments/demo-aifest-es-timing.yaml \
  --config nemotron-labs-diffusion-3b \
  --config nemotron-labs-diffusion-3b-ft-m1,lora_impl=merged-bf16 \
  --config nemotron-labs-diffusion-3b-ft-m2,lora_impl=merged-bf16 \
  --passes 2 --batch-size 1 --limit 25 \
  --out results/demo-aifest/prose-timing/b1.csv
# detach: Ctrl-b then d; back: tmux attach -t cv-demo
```

Step 4d writes the same files as 4b (the CSV, one JSONL per pass and config, and the manifest) under
`results/demo-aifest/prose-timing/`. They are raw data kept out of git, like 4b's. There is no report for them
yet: `speed_report.py` reads MGSM only, so the prose speed report waits for a non-MGSM mode of it (after the
fest). Before the launch the 4d line passed the spec and argument checks on CPU (GPU hidden, Hub offline) and
stopped before loading any weights.

`--limit 25` (the first 25 prompts, sorted): the lead cut 4d from 50 to 25 prompts on 2026-12-12 so it ends before the
VM's 4 h cap, after 4a and 4b took longer than estimated (about 13 s per answer for M0 and 23 s for the unmerged
adapters at B = 1 on prose).

Known gap (lead ruling, 2026-12-12): 4d times only the merged adapters, not the unmerged `peft-fp32` ones that
Task 4 times on MGSM. Adding M1 and M2 `peft-fp32` would have run past the VM's 4 h cap that night. The
per-forward overhead of the unmerged adapter at B = 1 is measured by 4b on MGSM (same GPU, same B); timing it
on prose too needs another VM session.

#### run_gpu.sh and rows

`run_gpu.sh` ends each spec with `bench.py rows`, and `rows` refuses `es-handwritten-v1` ("not a benchmark
dataset"; `tests/integration/test_items_e2e.py`). So for the demo spec the script exits 1 at its last step:
`plan`, `run`, `status`, `report`, `bw-score` and `bw-aggregate` have all finished and are logged in
`RUNLOG.md` (the report in `results/demo-aifest-es/`, the `broken_words@2` metrics under its `metrics/`), but
`results/demo-aifest/GPU_DONE` is **not** written, and the log ends with a failed `rows` step. That is
expected, not a lost run: carry on with 4b. `items.csv` is not produced (the viewer's item view does not need
it). `run_gpu.sh` and the demo spec are not changed. To avoid the failing step, run the demo-specific sequence
instead of the script (the same commands as `run_gpu.sh`, without `rows`; no `RUNLOG.md`, no `GPU_DONE`):

```
uv run python scripts/bench.py plan configs/experiments/demo-aifest-es.yaml --check-prompts   # must end with "no problems"
uv run python scripts/bench.py run configs/experiments/demo-aifest-es.yaml --max-hours 1.5 --no-report
uv run python scripts/bench.py status configs/experiments/demo-aifest-es.yaml                 # last line: done 350/350 samples
uv run python scripts/bench.py report configs/experiments/demo-aifest-es.yaml
uv run python scripts/bench.py score configs/experiments/demo-aifest-es.yaml --metric broken_words@2 --taus 1.5,2.0
uv run python scripts/bench.py aggregate configs/experiments/demo-aifest-es.yaml --metric broken_words@2
```

`run_gpu.sh` stops at the first failed step and logs every step; it removes and rewrites
`results/demo-aifest/GPU_DONE` (here it never reaches the write: see "run_gpu.sh and rows"). Leave `GAPS_SHUTDOWN` unset: the timing job runs after it.
If the 1.5 h cap is reached, `bench.py run` stops after the sample in progress (a cell can stay partial)
and `run_gpu.sh` stops at `status` ("incomplete decode"), so `report` and `broken_words@2` never
run and the viewer's item view has no `metrics/` words. Recovery: rerun the same line with a fresh cap (max-hours counts from each invocation's start),
e.g. `GAPS_SPECS="demo-aifest-es:1.0" GAPS_OUT=results/demo-aifest bash specs/paper_gaps/run_gpu.sh`;
`bench.py run` resumes, skipping finished samples, and the reports then run (and the script then fails at `rows`, as above).
The timing job deletes an earlier `b1-manifest.json` and `b1-pass*-config*.jsonl` of the same stem when it
starts; its manifest says `"complete": true` only at the end.

Optional, on the laptop after bring-back: `phase2-b1` also passed `--reference-run
runs/ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b32-s0` (the B = 32 bench run, present
in the laptop's `runs/`); rerun 4c there with that flag to add `reference_run.csv`.

### 5. Bring back and stop (VM, then laptop)

```
# VM
cd ~/dllm-planners && tar czf ~/demo-aifest.tgz runs/demo-aifest-es-* results/demo-aifest-es results/demo-aifest results/ft-es/speed/demo-b1 configs/experiments/demo-aifest-es.yaml

# laptop, main checkout root (C:/Users/cirov/OneDrive/Documentos/GitHub/dllm-planners)
gcloud compute scp cirov@cv-l4:/home/cirov/demo-aifest.tgz C:/Users/cirov/OneDrive/Documentos/GitHub/dllm-planners/demo-aifest.tgz --zone us-central1-c --project dllm-planners-baltasar --strict-host-key-checking=no
tar xzf demo-aifest.tgz && rm demo-aifest.tgz
gcloud compute instances stop cv-l4 --zone us-central1-c --project dllm-planners-baltasar
```

Stop the VM also on any blocker, before asking. Package the result as an add-on to the v3 archive (next section).

#### Package as an add-on to the v3 archive

The v3 demo launch serves `--runs-dir runs/aifest`, not `runs/`, and `main` does not have
`configs/experiments/demo-aifest-es.yaml` (it lives on this branch). So the add-on is:

- the decoded runs, moved from `runs/demo-aifest-es-*` to `runs/aifest/` (the dir the v3 launch serves);
- `results/demo-aifest-es/` whole: `report.json`, the summary CSVs and `metrics/` (the `broken_words@2` words);
- the byte-identical `configs/experiments/demo-aifest-es.yaml` (the runs record its sha256 and the viewer's
  Benchmarks pages list experiments from `configs/experiments/`). On a `main` checkout it lands as an
  untracked file: delete it before pulling or checking out a branch that tracks it, or git refuses to
  overwrite it.
- optionally `results/demo-aifest/` (RUNLOG, the prose timing data) and `results/ft-es/speed/demo-b1/`.

### 6. What to commit from `results/ft-es/speed/demo-b1/`

Mirror `results/ft-es/speed/phase2-b1/`, which commits only the `speed_report.py` outputs
(`differences.csv`, `first_diff_items.csv`, `items.csv`, `manifest.json`, `pairs.csv`, `quality.csv`,
`reference_run.csv` if the optional laptop rerun adds it, `repeatability.csv`, `speed.csv`, `summary.md`)
plus the folder's `README.md`. Its timing CSV and JSONLs lived in the gitignored `runs/speed/`; here they are
in `demo-b1/timing/`: keep them out of git (move them to `runs/speed/demo-b1/`, or leave them untracked).
