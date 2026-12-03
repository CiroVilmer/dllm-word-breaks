#!/usr/bin/env bash
# Pack the S1 smoke's light artifacts (no training data, no adapters) for results/ft-es/smoke/.
set -euo pipefail
cd ~/dllm-ft-es
L=~/ftes-logs
P=~/ftes-pack/smoke
rm -rf ~/ftes-pack && mkdir -p "$P/logs" "$P/data" "$P/runs"
cp "$L"/chain.log "$L"/gen-pilot.log "$L"/filter.log "$L"/gpu-tests.log "$P/logs/"
cp "$L"/s1-adapter-acceptance.json "$P/adapter_acceptance_random.json"
[ -f "$L/x4-fp32.json" ] && cp "$L/x4-fp32.json" "$L/x4-fp32.log" "$P/"
cp "$L"/nvsmi.log "$L"/nvsmi-lr.log "$P/logs/" 2>/dev/null || true
cp datasets/ft-es/filter-pilot-v1.manifest.json datasets/ft-es/prompts-pilot-v1.counts.json \
   datasets/ft-es/train-pilot-v1.jsonl.sha256 datasets/ft-es/val-pilot-v1.jsonl.sha256 "$P/data/"
# the run manifest embeds every prompt's token ids (training inputs): keep it without them
.venv/bin/python - "$P/data/gen-pilot-run-manifest.json" <<'EOF'
import json, sys
m = json.load(open("runs/ft-es-gen-pilot-nemotron-labs-diffusion-3b-ar-ar-b32-s0/manifest.json"))
m["dataset"].pop("prompt_ids", None)
m["dataset"]["prompt_ids_dropped"] = "removed for results/: token ids of the training prompts"
open(sys.argv[1], "w").write(json.dumps(m, indent=1, ensure_ascii=False) + "\n")
EOF
for r in smoke-m1-mb4 smoke-m2-mb4 smoke-m1-resume-mb4 lr-m1-1e-4 lr-m1-5e-5 lr-m2-5e-5; do
  src=artifacts/ft-es/$r
  [ -d "$src" ] || continue
  mkdir -p "$P/runs/$r"
  cp "$src"/manifest.json "$src"/log.jsonl "$src"/sessions.jsonl "$P/runs/$r/"
  [ -f "$src/ckpt-p100/step.json" ] && cp "$src/ckpt-p100/step.json" "$P/runs/$r/ckpt-p100-step.json"
done
for f in smoke-m1-mb4 smoke-m2-mb4 resume-a resume-b lr-m1-1e-4 lr-m1-5e-5 lr-m2-5e-5; do
  [ -f "$L/$f.out" ] && cp "$L/$f.out" "$P/runs/$f.summary.json"
done
# no secrets, no text of the training data
if grep -rIlE 'hf_[A-Za-z0-9]{20,}|sk-ant-|HF_TOKEN=' "$P"; then echo "SECRET-LIKE STRING FOUND"; exit 9; fi
if grep -rIl '"target_ids"\|"prompt_ids"' "$P"; then echo "TRAINING ROWS FOUND"; exit 9; fi
cd ~/ftes-pack && tar czf ~/ftes-smoke.tgz smoke && sha256sum ~/ftes-smoke.tgz && du -sh ~/ftes-smoke.tgz
find smoke -type f | sort
