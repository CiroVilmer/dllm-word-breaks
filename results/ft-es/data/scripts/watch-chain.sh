#!/usr/bin/env bash
# Poll the fs-l4 chain log; exit when a line matches $1 (case-sensitive ERE) or the VM is unreachable.
PAT="$1"
INTERVAL="${2:-600}"
fails=0
while true; do
  log=$(gcloud compute ssh fs-l4 --zone us-central1-a --project dllms-planners-franco \
    --strict-host-key-checking=no \
    --command "sudo -iu franco cat /home/franco/ftes-logs/s2s3-chain.log" 2>/dev/null)
  if [ -z "$log" ]; then
    fails=$((fails + 1))
    echo "$(date -u +%FT%TZ) unreachable ($fails)"
    [ "$fails" -ge 3 ] && { echo "VM UNREACHABLE"; exit 2; }
  else
    fails=0
    hit=$(echo "$log" | grep -E "$PAT")
    if [ -n "$hit" ]; then echo "$log" | tail -15; echo "MATCH"; exit 0; fi
    echo "$(date -u +%FT%TZ) $(echo "$log" | tail -1)"
  fi
  sleep "$INTERVAL"
done
