#!/usr/bin/env bash
# Read-only look at the S2+S3 chain outcome and artifact sizes on fs-l4 (run as franco).
set -u
cd /home/franco/dllm-ft-es || exit 1
echo "== chain log tail"
tail -14 /home/franco/ftes-logs/s2s3-chain.log
echo "== m2 summary"
tail -1 /home/franco/ftes-logs/train-m2.out | cut -c1-600
echo "== m2 err tail"
grep -v "rope_scaling" /home/franco/ftes-logs/train-m2.err | tail -5 | cut -c1-300
echo "== sizes"
du -sh artifacts/ft-es/m1 artifacts/ft-es/m2 artifacts/ft-es/m1/state artifacts/ft-es/m2/state 2>&1
du -sh artifacts/ft-es/m1/ckpt-p* artifacts/ft-es/m2/ckpt-p* 2>&1
ls -la artifacts/ft-es/m2 artifacts/ft-es/m2/ckpt-p100
du -sh datasets/ft-es/train-v1.jsonl datasets/ft-es/val-v1.jsonl runs/ft-es-gen-nemotron-labs-diffusion-3b-ar-ar-b32-s0
du -ch /home/franco/ftes-logs/{s2s3-chain.log,gen.out,gen.err,gen-status.txt,filter-v1.txt,audit-v1.txt,train-m1.out,train-m1.err,train-m2.out,train-m2.err,nvsmi-s2s3.log,s2-prep.log,s2-plan.txt,s2-audit-pilot.txt} | tail -1
df -h /home/franco | tail -1
