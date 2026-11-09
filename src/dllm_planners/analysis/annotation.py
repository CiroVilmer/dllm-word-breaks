"""Blinded annotation sheet drawn across benchmarks, for table 36 (precision and kappa of the
`broken_words@2` flags against human labels). Pure functions over scored word rows plus CSV
writers; stdlib only, CPU only.

Draw (per language, tau 1.5 by default) [spec: prompt-final.md checkpoint 0 step 5, Ciro's
decision 7 of 2026-11-08]:
- flagged pool: every word `broken_words@2` flags at tau (broken), single-token and skipped
  duplicates included; unflagged pool: not flagged, at least 2 tokens, no skip reason (foreign
  words included, the metric does not flag them);
- cells = (experiment, setting): one benchmark x planner setting. Each pool is spread
  round-robin over the cells, seeded; 100 flagged + 50 unflagged by default;
- second labeller: 50 of the chosen flagged (seeded, own rng) + all chosen unflagged, in a
  separate blind file shuffled independently of the main sheet.
When fewer flagged words exist than requested, all are included and the shortfall is written.
`top_up` appends rows from further specs (checkpoint 1) without touching existing row ids.

Files (`write_sheet`): `annotation-<lang>.csv` (row_id, word, context), `-second.csv`, `-key.csv`
(row_id, experiment, model, setting, seed, item, flagged, subtype, multi_token, in_second, then
position and run_id so a top-up can skip words already drawn) and `-SHORTFALL.txt`. The key must
stay away from the labellers.

Precision over this sheet is a plain k / n on the flagged rows: cells are weighted equally by
construction, so it is the precision of the sheet, not of the population [hypothesis: by
decision of 2026-11-08, not weighted back]."""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dllm_planners.analysis.broken_words_v2 import word_class
from dllm_planners.metrics.broken_words_v2 import TAU
from dllm_planners.metrics.words import EXCLUDED

N_FLAGGED = 100
N_UNFLAGGED = 50
N_DOUBLE_FLAGGED = 50
SHEET_COLUMNS = ("row_id", "word", "context")
KEY_COLUMNS = (
    "row_id",
    "experiment",
    "model",
    "setting",
    "seed",
    "item",
    "flagged",
    "subtype",
    "multi_token",
    "in_second",
    "position",
    "run_id",
)
Row = Mapping[str, Any]


def cell_of(row: Row) -> tuple[str, str]:
    return (str(row["experiment"]), str(row["setting"]))


def usable_words(rows: Sequence[Row], lang: str) -> list[Row]:
    return [
        r for r in rows if r["kind"] == "word" and r["lang"] == lang and r["skip"] not in EXCLUDED
    ]


def pools(words: Sequence[Row], tau: float) -> tuple[list[Row], list[Row]]:
    """(flagged, unflagged) pools of already usable words."""
    flagged = [r for r in words if word_class(r, tau)["broken"]]
    unflagged = [
        r
        for r in words
        if r["multi_token"] and r["skip"] is None and not word_class(r, tau)["broken"]
    ]
    return flagged, unflagged


def _ident(row: Row) -> tuple[str, str, str]:
    return (str(row["run_id"]), str(row["sample_id"]), str(row["position"]))


def round_robin(pool: Sequence[Row], n: int, rng: random.Random) -> list[Row]:
    """Up to n rows, one per cell in turn (cells sorted, each cell's rows shuffled)."""
    by_cell: dict[tuple, list[Row]] = defaultdict(list)
    for row in pool:
        by_cell[cell_of(row)].append(row)
    queues = []
    for cell in sorted(by_cell):
        rows = sorted(by_cell[cell], key=_ident)
        rng.shuffle(rows)
        queues.append(rows)
    picked: list[Row] = []
    while len(picked) < n and any(queues):
        for queue in queues:
            if queue and len(picked) < n:
                picked.append(queue.pop())
    return picked


def _new_key(rng: random.Random, used: set[str]) -> str:
    key = f"w{rng.getrandbits(40):010x}"
    while key in used:
        key = f"w{rng.getrandbits(40):010x}"
    used.add(key)
    return key


def _key_row(row: Row, key: str, tau: float, in_second: bool) -> dict[str, Any]:
    cls = word_class(row, tau)
    return {
        "row_id": key,
        "experiment": row["experiment"],
        "model": row["model"],
        "setting": row["setting"],
        "seed": row["seed"],
        "item": row["sample_id"],
        "flagged": "yes" if cls["broken"] else "no",
        "subtype": cls.get("subtype") or "",
        "multi_token": "yes" if row["multi_token"] else "no",
        "in_second": "yes" if in_second else "no",
        "position": row["position"],
        "run_id": row["run_id"],
    }


def _sheet_row(row: Row, key: str) -> dict[str, Any]:
    return {"row_id": key, "word": row["word"], "context": row["context"]}


def shortfall_line(lang: str, requested: int, available: int, included: int) -> str:
    return (
        f"SHORTFALL lang={lang} flagged_requested={requested} "
        f"flagged_available={available} missing={requested - included}"
    )


def draw_sheet(
    words: Sequence[Row],
    lang: str,
    *,
    tau: float = TAU,
    n_flagged: int = N_FLAGGED,
    n_unflagged: int = N_UNFLAGGED,
    n_double_flagged: int = N_DOUBLE_FLAGGED,
    seed: int = 0,
) -> dict[str, Any]:
    """Draw the sheet from scored word rows (any experiments). Returns `sheet`, `second`, `key`
    (lists of dict rows), `shortfall` (the SHORTFALL line), `n_flagged_available` and
    `n_flagged_included`. The main rng order is fixed (flagged, unflagged, shuffle, keys); the
    second labeller's subset has its own rng, so changing it never changes the main draw."""
    flagged_pool, unflagged_pool = pools(usable_words(words, lang), tau)
    rng = random.Random(seed)
    flagged = round_robin(flagged_pool, n_flagged, rng)
    unflagged = round_robin(unflagged_pool, n_unflagged, rng)
    chosen = [(r, False) for r in flagged] + [(r, True) for r in unflagged]
    rng.shuffle(chosen)
    used: set[str] = set()
    keyed = [(row, is_unfl, _new_key(rng, used)) for row, is_unfl in chosen]
    flagged_keys = [k for _, u, k in keyed if not u]
    rng2 = random.Random(f"{seed}:second")
    double = set(rng2.sample(flagged_keys, min(n_double_flagged, len(flagged_keys))))
    double |= {k for _, u, k in keyed if u}
    sheet = [_sheet_row(r, k) for r, _, k in keyed]
    second = [s for s in sheet if s["row_id"] in double]
    random.Random(f"{seed}:second-order").shuffle(second)
    return {
        "sheet": sheet,
        "second": second,
        "key": [_key_row(r, k, tau, k in double) for r, _, k in keyed],
        "shortfall": shortfall_line(lang, n_flagged, len(flagged_pool), len(flagged)),
        "n_flagged_available": len(flagged_pool),
        "n_flagged_included": len(flagged),
    }


def top_up(
    existing: Mapping[str, Any],
    words: Sequence[Row],
    lang: str,
    *,
    tau: float = TAU,
    n_flagged: int = N_FLAGGED,
    n_unflagged: int = N_UNFLAGGED,
    n_double_flagged: int = N_DOUBLE_FLAGGED,
    seed: int = 0,
) -> dict[str, Any]:
    """Append rows from more specs to a drawn sheet (`existing`: what `draw_sheet` returned, or
    `read_existing`). Existing row ids, rows and order are untouched; only the missing flagged
    and unflagged rows are drawn, from words not already on the sheet, and the second-labeller
    flagged subset is completed to `n_double_flagged` (rows added to the end of the second
    file)."""
    key = [dict(k) for k in existing["key"]]
    seen = {(str(k["run_id"]), str(k["item"]), str(k["position"])) for k in key}
    usable = [r for r in usable_words(words, lang) if _ident(r) not in seen]
    flagged_pool, unflagged_pool = pools(usable, tau)
    have_f = sum(k["flagged"] == "yes" for k in key)
    have_u = len(key) - have_f
    rng = random.Random(f"{seed}:topup")
    new_f = round_robin(flagged_pool, max(0, n_flagged - have_f), rng)
    new_u = round_robin(unflagged_pool, max(0, n_unflagged - have_u), rng)
    used = {k["row_id"] for k in key}
    drawn = [(r, False) for r in new_f] + [(r, True) for r in new_u]
    rng.shuffle(drawn)  # the appended tail must not reveal flag or cell by its order
    added = [(r, unfl, _new_key(rng, used)) for r, unfl in drawn]
    have_df = sum(k["flagged"] == "yes" and k["in_second"] == "yes" for k in key)
    eligible = [k["row_id"] for k in key if k["flagged"] == "yes" and k["in_second"] == "no"]
    eligible += [k for _, u, k in added if not u]
    need = max(0, n_double_flagged - have_df)
    rng2 = random.Random(f"{seed}:second-topup")
    extra = set(rng2.sample(eligible, min(need, len(eligible))))
    extra |= {k for _, u, k in added if u}
    sheet = list(existing["sheet"]) + [_sheet_row(r, k) for r, _, k in added]
    in_second = {k["row_id"] for k in key if k["in_second"] == "yes"}
    new_second = [s for s in sheet if s["row_id"] in extra and s["row_id"] not in in_second]
    random.Random(f"{seed}:second-topup-order").shuffle(new_second)
    second = list(existing["second"]) + new_second
    key = [{**k, "in_second": "yes" if k["row_id"] in extra else k["in_second"]} for k in key]
    key += [_key_row(r, k, tau, k in extra) for r, _, k in added]
    return {
        "sheet": sheet,
        "second": second,
        "key": key,
        "shortfall": shortfall_line(
            lang, n_flagged, have_f + len(flagged_pool), have_f + len(new_f)
        ),
        "n_flagged_available": have_f + len(flagged_pool),
        "n_flagged_included": have_f + len(new_f),
    }


def _write(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})
    return path


def paths(out_dir: Path, lang: str) -> dict[str, Path]:
    return {
        "sheet": out_dir / f"annotation-{lang}.csv",
        "second": out_dir / f"annotation-{lang}-second.csv",
        "key": out_dir / f"annotation-{lang}-key.csv",
        "shortfall": out_dir / f"annotation-{lang}-SHORTFALL.txt",
    }


def write_sheet(drawn: Mapping[str, Any], out_dir: Path, lang: str) -> dict[str, Path]:
    p = paths(Path(out_dir), lang)
    _write(p["sheet"], SHEET_COLUMNS, drawn["sheet"])
    _write(p["second"], SHEET_COLUMNS, drawn["second"])
    _write(p["key"], KEY_COLUMNS, drawn["key"])
    p["shortfall"].write_text(drawn["shortfall"] + "\n", encoding="utf-8", newline="\n")
    return p


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_existing(out_dir: Path, lang: str) -> dict[str, Any]:
    p = paths(Path(out_dir), lang)
    return {name: _read(p[name]) for name in ("sheet", "second", "key")}
