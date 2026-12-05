#!/usr/bin/env bash
# After fix-kernel-1017.sh and a reboot: the kernel, the driver, the holds and the free disk. Also removes
# the 2026-12-05 export archives if any are left. Exit 1 if the GPU is not usable.
set -uo pipefail
echo "kernel: $(uname -r)"
if nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; then echo "GPU OK"; else echo "FAILED: nvidia-smi"; exit 1; fi
[ "$(uname -r)" = 7.0.0-1017-gcp ] || { echo "FAILED: not on kernel 7.0.0-1017-gcp"; exit 1; }
echo "held: $(apt-mark showhold | tr '\n' ' ')"
rm -rf /tmp/ftes-export
rmdir /home/franco/ftes-export 2> /dev/null || true
df -h /home/franco | tail -n 1
