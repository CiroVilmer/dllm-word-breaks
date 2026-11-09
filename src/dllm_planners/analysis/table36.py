"""Table 36: validation of `broken_words@2` against human labels, per language.

Reads the filled sheets (`annotation-<lang>-labels.csv` and `annotation-<lang>-second-labels.csv`
in the labels dir, columns `row_id,label`; `broken` / `ok`, the other labels of
`validation.binary_label` are accepted) and the key written with the sheet
(`annotation-<lang>-key.csv` in the key dir, kept away from the labellers).

- precision: k broken / n judged on the flagged rows, labeller 1, with the plain Wilson 95%
  interval (`validation.precision`). The sheet spreads rows evenly over cells, so this is the
  precision of the sheet, not weighted to the population [hypothesis: by decision of 2026-11-08];
- kappa: Cohen's kappa (`validation.binary_kappa`) of labellers 1 and 2 on the double-labelled
  rows where both judged;
- recall: always `not estimated` (the sheet is not designed for it).
No labels for a language -> every statistic cell reads `absent: no human labels`. The validated /
failed status is not decided here."""

from __future__ import annotations

import csv
from pathlib import Path

from dllm_planners.analysis.validation import binary_kappa, binary_label, precision

LANGS = ("es", "en")
ABSENT = "absent: no human labels"
ABSENT_SECOND = "absent: no second labels"
NOT_ESTIMATED = "not estimated"


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _labels(path: Path, known: set[str]) -> dict[str, str]:
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    for r in _read(path):
        rid = (r.get("row_id") or "").strip()
        if rid not in known:
            raise ValueError(f"{path.name}: row_id {rid!r} is not in the key")
        if (r.get("label") or "").strip():
            out[rid] = r["label"].strip()
    return out


def table36_row(lang: str, labels_dir: Path, key_dir: Path) -> dict:
    absent = {
        "lang": lang,
        "precision": ABSENT,
        "ci_lo": ABSENT,
        "ci_hi": ABSENT,
        "kappa": ABSENT,
        "recall": NOT_ESTIMATED,
        "n_flagged": 0,
        "n_double": 0,
    }
    key_path = key_dir / f"annotation-{lang}-key.csv"
    if not key_path.exists():
        return absent
    key = _read(key_path)
    known = {k["row_id"] for k in key}
    first = _labels(labels_dir / f"annotation-{lang}-labels.csv", known)
    second = _labels(labels_dir / f"annotation-{lang}-second-labels.csv", known)
    flagged_labels = [first.get(k["row_id"]) for k in key if k["flagged"] == "yes"]
    if not any(binary_label(x) is not None for x in flagged_labels):
        return absent
    p = precision(flagged_labels)
    row = {**absent, "precision": p.estimate, "ci_lo": p.lo, "ci_hi": p.hi, "n_flagged": p.n}
    double = [k["row_id"] for k in key if k["in_second"] == "yes"]
    pairs = [
        (first.get(r), second.get(r))
        for r in double
        if binary_label(first.get(r)) is not None and binary_label(second.get(r)) is not None
    ]
    if not pairs:
        return {**row, "kappa": ABSENT_SECOND}
    kappa = binary_kappa([a for a, _ in pairs], [b for _, b in pairs])
    return {**row, "kappa": "undefined" if kappa is None else kappa, "n_double": len(pairs)}


def table36(labels_dir: Path, key_dir: Path) -> list[dict]:
    """One row per language (es, en)."""
    return [table36_row(lang, Path(labels_dir), Path(key_dir)) for lang in LANGS]
