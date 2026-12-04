"""Seconds of each validation pass in an ft-es arm log.

The elapsed gap around the pass minus a median update."""

import json
import statistics as st
import sys

rs = [
    json.loads(x) for x in open(f"/home/franco/dllm-ft-es/artifacts/ft-es/{sys.argv[1]}/log.jsonl")
]
tr = {r["step"]: r for r in rs if r.get("kind") == "train"}
upd = st.median(r["tokens"] / r["tokens_per_s"] for r in tr.values())
print("first update elapsed", round(tr[1]["elapsed_s"], 1), "median update", round(upd, 1))
for s in (100, 200, 300, 400, 500, 600):
    if s in tr and s + 1 in tr:
        print(s, "val ~", round(tr[s + 1]["elapsed_s"] - tr[s]["elapsed_s"] - upd, 1), "s")
