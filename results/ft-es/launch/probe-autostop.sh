#!/usr/bin/env bash
# Probe what autostop-ftes.sh will check on fs-l4 before relying on it (run as franco): job.sh status per
# checkpoint folder of every root in both checkouts, the pgrep pattern and nvidia-smi. A failing status in a
# checkout means autostop would never see the VM idle (the max-run-duration cap would stop it instead).
for c in /home/franco/dllm-ft-es /home/franco/dllm-planners; do
  for spec in "comparison:results/comparison-final" "nemotron:results/nemotron" "ft-es:results/ft-es"; do
    exp="${spec%%:*}"; res="${spec#*:}"
    if [ "$exp" != comparison ] && ! grep -q "^    $exp)" "$c/specs/comparison_experiment/worker/experiments.sh" 2> /dev/null; then
      echo "skip $c $exp (root unknown to this checkout)"; continue
    fi
    for d in "$c/$res"/checkpoint-*; do
      [ -d "$d" ] || continue
      n="${d##*checkpoint-}"
      out="$(cd "$c" && WORKER_EXPERIMENT="$([ "$exp" = comparison ] || echo "$exp")" WORKER_STATUS_CHECKPOINT="$n" bash specs/comparison_experiment/worker/job.sh status 2>&1)"
      echo "$c $exp ckpt $n: exit $? running $(echo "$out" | grep -c ' RUNNING ')"
    done
  done
done
command -v pgrep && pgrep -a -f 'python[0-9.]* .*scripts/[A-Za-z_]+\.py'; echo "pgrep exit $?"
nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; echo "nvidia-smi exit $?"
