#!/usr/bin/env bash
# Experiment roots of the worker. Sourced by run.sh, job.sh and ticker.sh; not run on its own.
# WORKER_EXPERIMENT picks one root by name; unset or empty means `comparison` (experiment 1, checkpoints 0..4, the
# values the scripts hard-coded before 2026-11-27). A root is chosen by name, never by path, so nobody can point the
# wrapper at another folder. run.sh exports the name, so `claude`, the agent's Bash calls, job.sh and the ticker inherit it.
#   EXP_NAME            root name (also the run tag of the session folder under runs/worker/)
#   EXP_DIR             folder of the experiment's settings.json, agent.json and prompt
#   EXP_PROMPT          the worker prompt (the user message of `claude -p`)
#   EXP_RESULTS         results root; checkpoint N writes to $EXP_RESULTS/checkpoint-N/
#   EXP_CHECKPOINTS     ordered checkpoint numbers; the first one has no HUMAN_APPROVED gate
#   EXP_STATE           launcher state (checkpoint, lock); one worker per root
#   EXP_PARITY_CMD      the one GPU command allowed with an env prefix (empty: none)
#   EXP_GPU_TESTS       `|`-separated tests/gpu/<name>.py files job.sh accepts, optionally with -rA
#   EXP_SCRIPTS         `|`-separated scripts/<name>.py job.sh accepts
#   EXP_GPU_SCRIPTS     space-padded scripts that always need --gpu (`bench.py run` and `pytest -m gpu` always do)
#   EXP_FIRST_GATE      a file that must exist before the first checkpoint launches (empty: none)
#   EXP_PREV_FILES      human files that must exist in checkpoint N-1, newer than its last launch and job, like HUMAN_APPROVED
#   EXP_FILLED          files that must not contain HUMAN-FILL or TO-CONFIRM when a launch starts
# Budget caps in L4-hours are per checkpoint in each prompt; the USD cap of a session is WORKER_MAX_BUDGET_USD.
# The GPU is shared by every root: job.sh's one-GPU-job check scans the checkpoint jobs of all these results roots,
# whichever root starts the job; jobs are identified by their full path (root + checkpoint + name), and the scan and the
# launch run under one VM-wide lock (job.sh GPU_LOCK). (The Nemotron smoke runs outside job.sh, so results/nemotron/smoke has no jobs.)
WORKER_GPU_ROOTS="results/comparison-final results/nemotron"
worker_experiment() {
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
      EXP_SCRIPTS='bench|check_env|download_models|batch_agreement'
      EXP_GPU_SCRIPTS=" check_env download_models "
      EXP_FIRST_GATE=results/nemotron/smoke/HUMAN_APPROVED
      # The humans' decision on the conditional L2R cells of experiment B (design section 5), with its numbers.
      EXP_PREV_FILES="L2R_DECISION.md"
      # The four specs carry a HUMAN-FILL line until the smoke's batch and batching are copied in.
      EXP_FILLED="$EXP_PROMPT specs/nemotron_experiment/preregistration.md"
      EXP_FILLED="$EXP_FILLED configs/experiments/nemo-a-mgsm.yaml configs/experiments/nemo-a-flores.yaml"
      EXP_FILLED="$EXP_FILLED configs/experiments/nemo-b-mgsm11.yaml configs/experiments/nemo-b-mgsm11-l2r.yaml"
      ;;
    *)
      echo "unknown WORKER_EXPERIMENT '${WORKER_EXPERIMENT}' (known: comparison, nemotron)" >&2
      return 1
      ;;
  esac
}
