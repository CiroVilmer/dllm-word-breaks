"""Blinded extractor evaluation (design 2026-11-27 §6, E1). No GPU, no model.

    uv run python scripts/extractor_eval.py export --cells RUN_DIR... --items ITEMS_CSV... \
        [--n-per-cell 60] [--seed 0] --out-dir DIR
    uv run python scripts/extractor_eval.py score --sheet DIR/sheet.csv --key DIR/key.csv [--out F]

`export` writes sheet.csv (row_id, lang, output_tail of up to 400 characters, empty
human_answer) and key.csv (row_id, cell, item_id, lang, gold_answer, official fields).
`--items` is the results/<exp>/items.csv (run_id, item_id, lang, gold_answer, quality_primary,
extracted_answer); each cell's run_id is its directory name.

WARNING: key.csv un-blinds the sheet (cell). Never share it with labellers and never commit it
(write --out-dir outside the repo or under a gitignored path). Give labellers sheet.csv only.
human_answer: the final numeric answer; `none` means the output has no final answer (counts as
correct only for an extractor that returns None, or `[invalid]` for official); blank means not
yet labelled (skipped). The same text is written to INSTRUCTIONS.txt next to the sheet.
`score` reports, per cell and language, the error rate of the official extraction, `lenient`
and `final` against human_answer, with Wilson CI95. Code: `dllm_planners.scoring.extractors`."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

TAIL = 400
SHEET_FIELDS = ["row_id", "lang", "output_tail", "human_answer"]
KEY_FIELDS = [
    "row_id",
    "cell",
    "item_id",
    "lang",
    "gold_answer",
    "quality_primary",
    "official_answer",
    "output_text",
]
_LANG_IN_ID = re.compile(r"(?:^|[-_])(es|en)(?:[-_]|$)")


def _read_items(paths: list[Path]) -> dict[tuple[str, str], dict[str, str]]:
    out: dict[tuple[str, str], dict[str, str]] = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out[(row["run_id"], row["item_id"])] = row
    return out


NONE_SENTINEL = "none"
INSTRUCTIONS = (
    "Fill human_answer with the final numeric answer the output commits to (digits only, "
    "no currency symbol needed). Write `none` if the output gives no final answer. "
    "Leave it blank only if you have not labelled the row yet (blank rows are skipped).\n"
)


def _parse_float(value: str | None) -> float | None:
    """A number from `value`, ignoring commas, spaces and currency symbols; else None
    (blank, `[invalid]`, text)."""
    text = re.sub(r"[$€£¥\s]", "", str(value or "")).rstrip(".")
    if not re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+", text):
        return None
    return float(text.replace(",", ""))


def export(args: argparse.Namespace) -> int:
    from dllm_planners.scoring.extractors import strip_stop

    items = _read_items(args.items)
    rng = random.Random(args.seed)
    picked: list[dict[str, str]] = []
    for cell_dir in args.cells:
        run_id = cell_dir.name
        ids = sorted(p.parent.name for p in (cell_dir / "samples").glob("*/result.json"))
        ids = [i for i in ids if (run_id, i) in items]
        if not ids:
            sys.exit(f"{cell_dir}: no sample matches --items rows for run_id {run_id!r}")
        for item_id in rng.sample(ids, min(args.n_per_cell, len(ids))):
            result = json.loads(
                (cell_dir / "samples" / item_id / "result.json").read_text(encoding="utf-8")
            )
            row = items[(run_id, item_id)]
            m = _LANG_IN_ID.search(item_id)
            lang = row.get("lang") or (m.group(1) if m else "")
            picked.append(
                {
                    "cell": run_id,
                    "item_id": item_id,
                    "lang": lang,
                    "tail": strip_stop(result["output_text"])[-TAIL:],
                    "output_text": result["output_text"],
                    "gold_answer": row.get("gold_answer", ""),
                    "quality_primary": row.get("quality_primary", ""),
                    "official_answer": row.get("extracted_answer", ""),
                }
            )
    rng.shuffle(picked)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (
        (args.out_dir / "sheet.csv").open("w", newline="", encoding="utf-8") as fs,
        (args.out_dir / "key.csv").open("w", newline="", encoding="utf-8") as fk,
    ):
        ws = csv.DictWriter(fs, fieldnames=SHEET_FIELDS)
        wk = csv.DictWriter(fk, fieldnames=KEY_FIELDS)
        ws.writeheader()
        wk.writeheader()
        for n, p in enumerate(picked):
            rid = f"r{n:04d}"
            ws.writerow(
                {"row_id": rid, "lang": p["lang"], "output_tail": p["tail"], "human_answer": ""}
            )
            wk.writerow({"row_id": rid, **{k: p[k] for k in KEY_FIELDS if k != "row_id"}})
    (args.out_dir / "INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    print(f"wrote {len(picked)} rows to {args.out_dir} (key.csv un-blinds: never share it)")
    return 0


def score(args: argparse.Namespace) -> int:
    from dllm_planners.scoring.extractors import (
        final_answer,
        lenient_answer,
        same_number,
        wilson_ci,
    )

    with args.sheet.open(newline="", encoding="utf-8") as f:
        sheet = {r["row_id"]: r for r in csv.DictReader(f)}
    with args.key.open(newline="", encoding="utf-8") as f:
        key = {r["row_id"]: r for r in csv.DictReader(f)}
    # Extractors run on the full output stored in the key (labellers saw only the tail).
    errors: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0])
    skipped = 0
    for rid, srow in sheet.items():
        raw = (srow.get("human_answer") or "").strip()
        no_answer = raw.lower() == NONE_SENTINEL
        human = None if no_answer else _parse_float(raw)
        if (human is None and not no_answer) or rid not in key:
            skipped += 1
            continue
        k = key[rid]
        text = k["output_text"]
        preds = {
            "official": _parse_float(k["official_answer"]),
            "lenient": lenient_answer(text),
            "final": final_answer(text),
        }
        for name, pred in preds.items():
            cell = errors[(k["cell"], k["lang"], name)]
            cell[1] += 1
            ok = pred is None if no_answer else same_number(pred, human)
            cell[0] += 0 if ok else 1
    rows = []
    for (cell, lang, name), (err, n) in sorted(errors.items()):
        lo, hi = wilson_ci(err, n)
        rows.append(
            {
                "cell": cell,
                "lang": lang,
                "extractor": name,
                "n": n,
                "errors": err,
                "error_rate": f"{err / n:.4f}",
                "ci95_low": f"{lo:.4f}",
                "ci95_high": f"{hi:.4f}",
            }
        )
    fields = ["cell", "lang", "extractor", "n", "errors", "error_rate", "ci95_low", "ci95_high"]
    out = open(args.out, "w", newline="", encoding="utf-8") if args.out else sys.stdout
    try:
        w = csv.DictWriter(out, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    finally:
        if args.out:
            out.close()
    if skipped:
        print(f"skipped {skipped} rows without human_answer", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--cells", nargs="+", type=Path, required=True)
    e.add_argument("--items", nargs="+", type=Path, required=True)
    e.add_argument("--n-per-cell", type=int, default=60)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out-dir", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--sheet", type=Path, required=True)
    s.add_argument("--key", type=Path, required=True)
    s.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    return export(args) if args.cmd == "export" else score(args)


if __name__ == "__main__":
    sys.exit(main())
