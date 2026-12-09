#!/usr/bin/env bash
# Make fs-l4 boot kernel 7.0.0-1017-gcp, the one with the NVIDIA module of driver 580.178.04 (the driver of
# S1-S3), and hold the kernel packages so unattended-upgrades cannot switch kernels again. Run as root
# (sudo bash). Then reboot from inside the VM (the instance stays allocated) and run verify-gpu.sh.
# Why: on 2026-12-04 06:37Z unattended-upgrades installed kernel 7.0.0-1018-gcp as the default, without its
# NVIDIA module (linux-modules-nvidia-580-server-open-7.0.0-1018-gcp is only in noble-updates and needs driver
# 580.196.07), so the VM booted without a GPU driver.
# Revert: rm /etc/default/grub.d/99-ftes-kernel.cfg && update-grub; apt-mark unhold the packages listed below.
set -euo pipefail
K=7.0.0-1017-gcp
[ -f "/boot/vmlinuz-$K" ] || { echo "FAILED: no /boot/vmlinuz-$K"; exit 1; }
dpkg -s "linux-modules-nvidia-580-server-open-$K" > /dev/null || { echo "FAILED: no NVIDIA module package for $K"; exit 1; }
echo "running kernel: $(uname -r)"
echo "GRUB_DEFAULT settings before:"; grep -H GRUB_DEFAULT /etc/default/grub /etc/default/grub.d/*.cfg 2> /dev/null || true
CFG=/boot/grub/grub.cfg
SUB_ID=$(grep -m1 -oP "^submenu '[^']*'.*\\\$menuentry_id_option '\K[^']+" "$CFG")
ENT_ID=$(grep -oP "menuentry '[^']*with Linux $K'.*\\\$menuentry_id_option '\K[^']+" "$CFG" | head -n 1)
[ -n "$SUB_ID" ] && [ -n "$ENT_ID" ] || { echo "FAILED: menu ids not found (submenu '$SUB_ID', entry '$ENT_ID')"; exit 1; }
echo "submenu id: $SUB_ID"; echo "entry id:   $ENT_ID"
printf '# ft-es (2026-12-05): boot %s, the kernel with the NVIDIA 580.178.04 module. Remove to revert.\nGRUB_DEFAULT="%s>%s"\n' \
  "$K" "$SUB_ID" "$ENT_ID" > /etc/default/grub.d/99-ftes-kernel.cfg
update-grub 2>&1 | tail -n 3
grep -m1 -E '^[[:space:]]*set default="gnulinux' "$CFG"
grep -q "set default=\"$SUB_ID>$ENT_ID\"" "$CFG" || { echo "FAILED: grub.cfg default is not the $K entry"; exit 1; }
HOLD=$(dpkg -l | awk '$1 == "ii" && $2 ~ /^linux-/ && $2 ~ /gcp/ {print $2}')
apt-mark hold $HOLD
echo "held:"; apt-mark showhold
echo "fix done: reboot to use $K"
