"""Status of the ft-es training arms on fs-l4 (read-only)."""

import json
import sys
from pathlib import Path

root = Path("/home/franco/dllm-ft-es/artifacts/ft-es")
for arm in sys.argv[1:] or ["m1", "m2"]:
    log = root / arm / "log.jsonl"
    if not log.exists():
        print(arm, "no log yet")
        continue
    rs = [json.loads(line) for line in log.open()]
    tr = [r for r in rs if r.get("kind") == "train"]
    va = [r for r in rs if r.get("kind") == "val"]
    man = json.loads((root / arm / "manifest.json").read_text())
    h = man.get("horizon") or man.get("config", {}).get("max_steps")
    print(arm, "train records", len(tr), "horizon", h, "manifest keys", sorted(man)[:25])
    if tr:
        last = tr[-1]
        print(" last train", {k: v for k, v in last.items() if not isinstance(v, (list, dict))})
    for v in va:
        print(
            " val",
            {
                k: v[k]
                for k in v
                if k in ("step", "val_fixed", "m2_native", "active_len", "diverged")
            },
        )
