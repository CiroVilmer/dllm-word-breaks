#!/usr/bin/env bash
# Pack the ft-es S2+S3 results on fs-l4 for the laptop (run as franco). Two tarballs in /tmp:
#   ftes-s3-light.tgz: chain logs and per-arm manifest, log.jsonl, sessions.jsonl (for results/)
#   ftes-s3-adapters.tgz: the trained adapters ckpt-p25..p100 of both arms plus the train / val
#     files (gitignored on the laptop). Not packed: optimizer snapshots (state/) and the 3.3 GB
#     generation run (runs/).
set -u
cd /home/franco/dllm-ft-es || exit 1
L=/home/franco/ftes-logs
STAGE=/tmp/ftes-stage
rm -rf "$STAGE" && mkdir -p "$STAGE/logs"
for f in s2s3-chain.log gen.out gen.err gen-status.txt filter-v1.txt audit-v1.txt train-m1.out \
  train-m1.err train-m2.out train-m2.err nvsmi-s2s3.log s2-prep.log s2-plan.txt s2-audit-pilot.txt; do
  [ -e "$L/$f" ] && cp "$L/$f" "$STAGE/logs/${f%.*}.txt"
done
[ -e "$L/s2s3-adapter-acceptance.json" ] && cp "$L/s2s3-adapter-acceptance.json" "$STAGE/logs/"
for arm in m1 m2; do
  mkdir -p "$STAGE/runs/$arm"
  cp artifacts/ft-es/$arm/manifest.json artifacts/ft-es/$arm/log.jsonl artifacts/ft-es/$arm/sessions.jsonl \
    "$STAGE/runs/$arm/"
done
tar czf /tmp/ftes-s3-light.tgz -C "$STAGE" logs runs
tar czf /tmp/ftes-s3-adapters.tgz artifacts/ft-es/m1/ckpt-p25 artifacts/ft-es/m1/ckpt-p50 \
  artifacts/ft-es/m1/ckpt-p75 artifacts/ft-es/m1/ckpt-p100 artifacts/ft-es/m2/ckpt-p25 \
  artifacts/ft-es/m2/ckpt-p50 artifacts/ft-es/m2/ckpt-p75 artifacts/ft-es/m2/ckpt-p100 \
  datasets/ft-es/train-v1.jsonl datasets/ft-es/train-v1.jsonl.sha256 \
  datasets/ft-es/val-v1.jsonl datasets/ft-es/val-v1.jsonl.sha256
chmod a+r /tmp/ftes-s3-light.tgz /tmp/ftes-s3-adapters.tgz
ls -la /tmp/ftes-s3-light.tgz /tmp/ftes-s3-adapters.tgz
sha256sum /tmp/ftes-s3-light.tgz /tmp/ftes-s3-adapters.tgz
