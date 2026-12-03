#!/usr/bin/env bash
# Experiment roots of the worker. Sourced by run.sh, job.sh and ticker.sh; not run on its own.
# WORKER_EXPERIMENT picks one root by name; unset or empty means `comparison` (experiment 1, checkpoints 0..4, the
# values the scripts hard-coded before 2026-11-27); `nemotron` is experiment 2 and `ft-es` the evaluation of the
# Spanish LoRA fine-tune of Nemotron-Labs-Diffusion-3B (checkpoints 1..3). A root is chosen by name, never by path, so nobody can point the
# wrapper at another folder. run.sh exports the name, so `claude`, the agent's Bash calls, job.sh and the ticker inherit it.
#   EXP_NAME            root name (also the run tag of the session folder under runs/worker/)
#   EXP_DIR             folder of the experiment's settings.json, agent.json and prompt
#   EXP_PROMPT          the worker prompt (the user message of `claude -p`)
#   EXP_RESULTS         results root; checkpoint N writes to $EXP_RESULTS/checkpoint-N/
#   EXP_CHECKPOINTS     ordered checkpoint numbers; the first one has no HUMAN_APPROVED gate
#   EXP_STATE           launcher state (checkpoint, lock); one worker per root
#   EXP_PARITY_CMD      the one GPU command allowed with an env prefix (`env VAR=x ...` or `VAR=x ...`), exactly as
#                       written, optionally followed by -rA (empty: none); job.sh always requires --gpu for it
#   EXP_GPU_TESTS       `|`-separated tests/gpu/<name>.py files job.sh accepts, optionally with -rA
#   EXP_SCRIPTS         `|`-separated scripts/<name>.py job.sh accepts
#   EXP_GPU_SCRIPTS     space-padded scripts that always need --gpu (`bench.py run` and `pytest -m gpu` always do)
#   EXP_FIRST_GATE      a file that must exist before the first checkpoint launches (empty: none)
#   EXP_PREV_FILES      human files that must exist in checkpoint N-1, newer than its last launch and job, like HUMAN_APPROVED
#   EXP_FILLED          files that must not contain HUMAN-FILL or TO-CONFIRM when a launch starts
#   EXP_DECISION_FILE   the one EXP_PREV_FILES file that must hold exactly one directive line (empty: none)
#   EXP_DECISION_KEY    the key that line starts with (`<key>: <value>`)
#   EXP_DECISION_VALUES `|`-separated values the directive may take
#   EXP_JOB_ENV         space-separated VAR=value pairs job.sh exports into every job of the root (empty: none;
#                       ft-es: HF_HUB_OFFLINE=1, so an unattended job never downloads weights)
#   exp_required_files N  prints the files and directories (globs allowed) that checkpoint N needs on disk before it launches:
#                       run.sh refuses the launch when one is missing. Experiment 1 keeps its one check for every checkpoint:
#                       the gated FLORES+ file.
# Budget caps in L4-hours are per checkpoint in each prompt; the USD cap of a session is WORKER_MAX_BUDGET_USD.
# The GPU is shared by every root: job.sh's one-GPU-job check scans the checkpoint jobs of all these results roots,
# whichever root starts the job; jobs are identified by their full path (root + checkpoint + name), and the scan and the
# launch run under one VM-wide lock (job.sh GPU_LOCK). (The Nemotron smoke runs outside job.sh, so results/nemotron/smoke has no jobs.)
WORKER_GPU_ROOTS="results/comparison-final results/nemotron results/ft-es"
exp_required_files() {
  case "$EXP_NAME:$1" in
    nemotron:1) echo "datasets/mgsm-cot-0shot-v1-main.jsonl datasets/gated/flores-plus-devtest-v1-main.jsonl" ;;
    # checkpoint 2 consumes checkpoint 1's MGSM item rows (es and en of the curve and the L2R gate rows); the FLORES+ rows are
    # optional there (the prompt passes them only if they exist), so a gated file that went away after A does not block B
    nemotron:2) echo "datasets/mgsm11-cot-0shot-v1-main.jsonl results/nemo-a-mgsm/items.csv" ;;
    # ft-es checkpoint 1 (core): the eight adapters (the trainer's ckpt-p25..p100 folders, copied to the VM after S3), the
    # frozen validation file of D2b with its sha256 sidecar (ft_diagnostics argmax-compare refuses it without), each arm's
    # trainer log and manifest (ft_report reads E7's training tokens seen from log.jsonl) and the MGSM main file
    ft-es:1)
      echo "datasets/mgsm-cot-0shot-v1-main.jsonl datasets/ft-es/val-v1.jsonl datasets/ft-es/val-v1.jsonl.sha256"
      echo "artifacts/ft-es/m1/log.jsonl artifacts/ft-es/m1/manifest.json"
      echo "artifacts/ft-es/m2/log.jsonl artifacts/ft-es/m2/manifest.json"
      for arm in m1 m2; do
        for pct in 25 50 75 100; do echo "artifacts/ft-es/$arm/ckpt-p$pct"; done
      done ;;
    # ft-es checkpoint 2 (E5, FLORES+ en->es): the gated FLORES+ main file and the two final adapters
    ft-es:2)
      echo "datasets/gated/flores-plus-devtest-v1-main.jsonl"
      echo "artifacts/ft-es/m1/ckpt-p100 artifacts/ft-es/m2/ckpt-p100" ;;
    # ft-es checkpoint 3 (E2, the tau sweep): the MGSM main file, the two final adapters and checkpoint 1's MGSM-es rows
    # (ft_report needs M0, M1 and M2 at tau 0.9 in MGSM-es next to the sweep)
    ft-es:3)
      echo "datasets/mgsm-cot-0shot-v1-main.jsonl artifacts/ft-es/m1/ckpt-p100 artifacts/ft-es/m2/ckpt-p100"
      echo "results/ft-es-c1-mgsm-es/items.csv" ;;
    *) echo "datasets/gated/flores-plus-devtest-v1*.jsonl" ;;
  esac
}
worker_experiment() {
  EXP_JOB_ENV=""
  case "${WORKER_EXPERIMENT:-comparison}" in
    comparison)
      EXP_NAME=comparison
      EXP_DIR=specs/comparison_experiment/worker
      EXP_PROMPT="$EXP_DIR/prompt-final.md"
      EXP_RESULTS=results/comparison-final
      EXP_CHECKPOINTS="0 1 2 3 4"
      EXP_STATE=.worker_state
      # The v2-7B GPU parity test (tests/gpu/test_parity_gpu.py reads DLLM_PARITY_MODEL).
      EXP_PARITY_CMD='env DLLM_PARITY_MODEL=fast-dllm-v2-7b uv run pytest -m gpu tests/gpu/test_parity_gpu.py'
      EXP_GPU_TESTS='test_parity_llada_gpu|test_batch_v2_gpu|test_ar_generate_gpu'
      EXP_SCRIPTS='bench|speed_ar|speed_dllm|check_env|download_models|batch_agreement|word_rule_agreement'
      EXP_GPU_SCRIPTS=" speed_dllm speed_ar check_env download_models "
      EXP_FIRST_GATE=""
      EXP_PREV_FILES=""
      EXP_FILLED=""
      EXP_DECISION_FILE=""
      EXP_DECISION_KEY=""
      EXP_DECISION_VALUES=""
      ;;
    nemotron)
      # Experiment 2 (design: vault/10-research/investigations/2026-11-26-nemotron-language-curve-design.md):
      # checkpoint 1 = experiment A (es/en control), checkpoint 2 = experiment B (MGSM in 9 more languages).
      # The smoke (results/nemotron/smoke/) runs outside the worker; a human approves it before checkpoint 1.
      EXP_NAME=nemotron
      EXP_DIR=specs/nemotron_experiment/worker
      EXP_PROMPT="$EXP_DIR/prompt.md"
      EXP_RESULTS=results/nemotron
      EXP_CHECKPOINTS="1 2"
      EXP_STATE=.worker_state/nemotron
      EXP_PARITY_CMD=''
      EXP_GPU_TESTS='test_nemotron_gpu'
      # nemotron_report, table37 and token_cost are CPU reporting commands (no GPU): they run through job.sh without --gpu
      # when they are expected to take more than a few minutes (the bootstrap of the tables, the tokenizer downloads).
      EXP_SCRIPTS='bench|check_env|download_models|batch_agreement|nemotron_report|table37|token_cost'
      EXP_GPU_SCRIPTS=" check_env download_models "
      EXP_FIRST_GATE=results/nemotron/smoke/HUMAN_APPROVED
      # The humans' decision on the conditional L2R cells of experiment B (design section 5), with its numbers.
      EXP_PREV_FILES="L2R_DECISION.md"
      # ... which must hold exactly one directive line, `l2r: run` or `l2r: skip` (run.sh refuses both and neither).
      EXP_DECISION_FILE="L2R_DECISION.md"
      EXP_DECISION_KEY="l2r"
      EXP_DECISION_VALUES="run|skip"
      # The four specs carry a HUMAN-FILL line until the smoke's batch and batching are copied in.
      EXP_FILLED="$EXP_PROMPT specs/nemotron_experiment/preregistration.md"
      EXP_FILLED="$EXP_FILLED configs/experiments/nemo-a-mgsm.yaml configs/experiments/nemo-a-flores.yaml"
      EXP_FILLED="$EXP_FILLED configs/experiments/nemo-b-mgsm11.yaml configs/experiments/nemo-b-mgsm11-l2r.yaml"
      ;;
    ft-es)
      # The evaluation of the Spanish LoRA fine-tune of Nemotron-Labs-Diffusion-3B (plan
      # docs/plans/2026-12-02-nemotron-spanish-finetune.md, Task 11; design
      # vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-design.md §6-§9):
      # checkpoint 1 = the core (gate, MGSM-es with E7 and D2, MGSM-en, D1, D2b, timing), checkpoint 2 = E5 (FLORES+
      # en->es), checkpoint 3 = E2 (the tau sweep). The training smoke (S1) runs outside the worker; a human approves it
      # (results/ft-es/smoke/HUMAN_APPROVED) before checkpoint 1, and each later checkpoint needs the previous one's
      # HUMAN_APPROVED.
      EXP_NAME=ft-es
      EXP_DIR=specs/ft_es_experiment/worker
      EXP_PROMPT="$EXP_DIR/prompt.md"
      EXP_RESULTS=results/ft-es
      EXP_CHECKPOINTS="1 2 3"
      EXP_STATE=.worker_state/ft-es
      # The checkpoint-1 gate: the acceptance tests of the trained adapters (X1, X2, X4, reload, changes) on the real
      # weights, strict (FT_REQUIRE_KEYS=1: no fallback to a random adapter, no skip), with its record at a fixed path.
      EXP_PARITY_CMD='FT_REQUIRE_KEYS=1 FT_ADAPTER_KEYS=nemotron-labs-diffusion-3b-ft-m1,nemotron-labs-diffusion-3b-ft-m2 FT_RECORD=results/ft-es/checkpoint-1/adapter_acceptance.json uv run pytest -m gpu tests/gpu/test_ft_adapter_gpu.py'
      EXP_GPU_TESTS='test_ft_adapter_gpu'
      # ft_report is a CPU reporting command (bootstrap, FLORES+ rescoring): through job.sh without --gpu. Every
      # ft_diagnostics subcommand counts as GPU (commits --ar-teacher, argmax-compare and timing load the model).
      EXP_SCRIPTS='bench|check_env|ft_diagnostics|ft_report'
      EXP_GPU_SCRIPTS=" check_env ft_diagnostics "
      EXP_FIRST_GATE=results/ft-es/smoke/HUMAN_APPROVED
      EXP_PREV_FILES=""
      EXP_DECISION_FILE=""
      EXP_DECISION_KEY=""
      EXP_DECISION_VALUES=""
      # Every job loads the model, the tokenizers and the datasets from the VM's caches only: a missing snapshot
      # fails the job instead of downloading 7.76 GB unasked (AGENTS.md: ask before downloads over 2 GB).
      EXP_JOB_ENV="HF_HUB_OFFLINE=1"
      # Placeholders a human fills before the first launch: the adapter fingerprints (registry), Ciro's and Juan's
      # predictions and the fingerprints in the preregistration, the checkpoint caps in the prompt. The c1 specs are
      # listed so a placeholder added to them later also blocks the launch.
      EXP_FILLED="$EXP_PROMPT specs/ft_es_experiment/preregistration.md configs/models.yaml"
      EXP_FILLED="$EXP_FILLED configs/experiments/ft-es-c1-mgsm-es.yaml configs/experiments/ft-es-c1-mgsm-en.yaml"
      ;;
    *)
      echo "unknown WORKER_EXPERIMENT '${WORKER_EXPERIMENT}' (known: comparison, nemotron, ft-es)" >&2
      return 1
      ;;
  esac
}
