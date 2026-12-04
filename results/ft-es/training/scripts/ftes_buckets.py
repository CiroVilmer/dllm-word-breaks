"""Train-loss and grad-norm means per 100-update bucket for the ft-es arms on fs-l4 (read-only)."""

import json
import statistics as st
import sys
from pathlib import Path

root = Path("/home/franco/dllm-ft-es/artifacts/ft-es")
for arm in sys.argv[1:]:
    rs = [json.loads(x) for x in (root / arm / "log.jsonl").open()]
    tr = [r for r in rs if r.get("kind") == "train"]
    print(arm, "updates", len(tr))
    for b in range(0, tr[-1]["step"] + 1, 100):
        xs = [r for r in tr if b < r["step"] <= b + 100]
        if not xs:
            continue
        row = {
            "steps": f"{b + 1}-{xs[-1]['step']}",
            "loss": round(st.mean(r["loss"] for r in xs), 4),
            "l_rand": round(st.mean(r["l_rand"] for r in xs if r["l_rand"] is not None), 4),
            "grad_norm": round(st.median(r["grad_norm"] for r in xs), 2),
            "lr_end": f"{xs[-1]['lr']:.2e}",
            "s_per_upd": round(st.median(r["tokens"] / r["tokens_per_s"] for r in xs), 1),
        }
        lp = [r["l_pard"] for r in xs if r.get("l_pard") is not None]
        if lp:
            row["l_pard"] = round(st.mean(lp), 4)
        print(" ", row)
