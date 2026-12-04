#!/usr/bin/env bash
# Retry starting fs-l4 until it runs (L4 stockouts are common).
for i in $(seq 1 120); do
  out=$(gcloud compute instances start fs-l4 --zone us-central1-a --project dllms-planners-franco 2>&1)
  st=$(gcloud compute instances describe fs-l4 --zone us-central1-a --project dllms-planners-franco --format="value(status)" 2>&1)
  echo "$(date -u +%FT%TZ) attempt $i status=$st :: $(echo "$out" | tail -1)"
  if [ "$st" = "RUNNING" ]; then echo "STARTED on attempt $i"; exit 0; fi
  sleep 20
done
echo "GAVE UP"; exit 1
