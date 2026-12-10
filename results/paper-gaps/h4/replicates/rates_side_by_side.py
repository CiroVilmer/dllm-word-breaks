"""Section 3.5 replicates: word breaks per 100 words (non_word + splice, metric unvalidated) and
MGSM scores of the shared es/en items, old run vs new run, side by side. CPU only.

`mgsm_final_correct` is read from the items file where it exists. Where the old items file lacks it
(checkpoint 1's Fast-dLLM v2 cells), it is recomputed from the run's output_text with the function
that writes the column (`items.mgsm_final_columns`), as the raw-results table of the report does.

uv run python results/paper-gaps/h4/replicates/rates_side_by_side.py
"""

import csv
import json
from pathlib import Path

from dllm_planners.analysis.items import mgsm_final_columns, read_items_csv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ANALYSIS_RUNS = ROOT.parent / "dllm-planners-analysis" / "runs"
CASES = [
    (
        "nemotron k4-b32",
        "results/nemo-a-mgsm/items.csv",
        "results/gap-h4-nemo-mgsm5/items.csv",
        "nemotron-labs-diffusion-3b",
        "k4-b32",
    ),
    (
        "fast-dllm-v2 k1-b16",
        "results/cp1-main-mgsm/items.csv",
        "results/gap-h4-v2-mgsm5/items.csv",
        "fast-dllm-v2-7b",
        "k1-b16",
    ),
    (
        "fast-dllm-v2 k4-b16",
        "results/cp1-main-mgsm/items.csv",
        "results/gap-h4-v2-mgsm5/items.csv",
        "fast-dllm-v2-7b",
        "k4-b16",
    ),
]


def run_dir(run_id):
    for base in (ROOT / "runs", ANALYSIS_RUNS):
        if (base / run_id).is_dir():
            return base / run_id
    raise SystemExit(f"no run folder for {run_id}")


def cell(path, model, setting, lang):
    rows = {
        r["item_id"]: r
        for r in read_items_csv(ROOT / path)
        if r["model"] == model and r["setting"] == setting and r["lang"] == lang
    }
    for r in rows.values():
        if r.get("mgsm_final_correct") is None:
            d = run_dir(r["run_id"])
            result = json.loads(
                (d / "samples" / r["item_id"] / "result.json").read_text(encoding="utf-8")
            )
            cols = mgsm_final_columns("mgsm", result["output_text"], r["gold_answer"])
            r["mgsm_final_correct"] = cols["mgsm_final_correct"]
    return rows


def stats(rows):
    words = sum(r["bw_words"] for r in rows)
    wb = sum(r["bw_non_word"] + r["bw_splice"] for r in rows)
    acc = [r["quality_primary"] for r in rows if r["quality_primary"] is not None]
    fin = [r["mgsm_final_correct"] for r in rows if r["mgsm_final_correct"] is not None]
    return {
        "words": words,
        "word_break_per_100": 100 * wb / words,
        "flexible_extract": sum(acc) / len(acc) if acc else None,
        "final_answer": sum(fin) / len(fin) if fin else None,
    }


out = []
for name, old_p, new_p, model, setting in CASES:
    for lang in ("es", "en"):
        old, new = cell(old_p, model, setting, lang), cell(new_p, model, setting, lang)
        ids = sorted(set(old) & set(new))
        a, b = stats([old[i] for i in ids]), stats([new[i] for i in ids])
        row = {"case": name, "lang": lang, "n_items": len(ids)}
        for k in a:
            row[f"old_{k}"] = a[k]
            row[f"new_{k}"] = b[k]
            if a[k] is not None and b[k] is not None and k != "words":
                row[f"diff_{k}"] = b[k] - a[k]
        out.append(row)
cols = list(dict.fromkeys(k for r in out for k in r))
with open(HERE / "rates_side_by_side.csv", "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, cols, lineterminator="\n")
    w.writeheader()
    w.writerows(out)
for r in out:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
