# ruff: noqa
"""Rescore one run with broken_words@2 in memory (no repo writes); word_break rate by pieces per word, per lang."""

import json, os, sys, time

os.environ["HF_HUB_OFFLINE"] = "1"
from collections import defaultdict
from pathlib import Path
from dllm_planners.metrics import broken_words_v2 as bw

run = Path(sys.argv[1])
out = Path(sys.argv[2])
langs = {p.name: p.name.split("-")[1] for p in (run / "samples").iterdir()}
t0 = time.time()
rows = bw.score_run(run, langs=langs, tau=1.5, taus=[1.5])
print("scored", len(rows), "rows in", round(time.time() - t0), "s")
keep = [
    {
        k: r.get(k)
        for k in (
            "sample_id",
            "lang",
            "kind",
            "pieces",
            "n_tokens",
            "multi_token",
            "co_revealed",
            "skip",
            "broken",
            "subtype",
            "word",
        )
    }
    for r in rows
]
out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in keep), encoding="utf-8")
agg = defaultdict(lambda: [0, 0, 0])  # words, word_break, duplicate
for r in rows:
    if r["kind"] != "word" or r["skip"] in bw.EXCLUDED:
        continue
    b = min(int(r["n_tokens"]), 4)
    for key in (
        (r["lang"], b),
        (r["lang"], "all"),
        (r["lang"], "multi" if r["multi_token"] else "single"),
    ):
        a = agg[key]
        a[0] += 1
        if r["broken"] and r["subtype"] in ("non_word", "splice"):
            a[1] += 1
        if r["broken"] and r["subtype"] == "duplicate":
            a[2] += 1
for k in sorted(agg, key=str):
    w, wb, d = agg[k]
    print(
        k,
        "words",
        w,
        "wb/100",
        round(100 * wb / w, 3),
        "n_wb",
        wb,
        "dup/100",
        round(100 * d / w, 3),
    )
