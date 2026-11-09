"""Checkpoint 0 latency smoke (table 40) and memory summary (table 43), from the speed JSON files of
`scripts/speed_dllm.py` (scope `dllm-batched`) and `scripts/speed_ar.py` (scope `ar-only`). CPU
only, loads no model.

Literature range (`write_literature_range`): the published Fast-dLLM v2 vs AR case, written to a
file BEFORE any timing (spec checkpoint 0 step 3). Its numbers are inputs typed by a person or an
agent from the paper; nothing here verifies them, and the code holds no literature number. The
range is stored as a speedup (t_AR / t_dLLM, above 1 when the dLLM is faster: how papers report
it) and as the spec's dLLM/AR time ratio (t_dLLM / t_AR = 1 / speedup, so (1/hi, 1/lo)).

Table 40 (`smoke_table`): one row per (language, batch) for es, en x batch 1, 8, 16, the main set
being the `finished_rows: keep` dLLM files. Per side, wall = mean over repeats of the summed
`per_batch` walls of that repeat (the time to finish the row's items; model load and warmup are
outside the files' timers). speedup = AR wall / dLLM wall, time ratio = dLLM wall / AR wall. Words
and tokens per second are the files' own (sum over sum); the dLLM tokens per forward and forwards
per word are the file's (decode + commit denominator, decode-only beside it; Ciro decisions 2,
2026-11-08), and the file's totals of prefill forwards and of batch forwards (counted once per
batch call). English rows carry the literature range, its source and every mismatch (GPU, batch,
decoding rule, AR model, output length). `in_range` is set only on the measured English row whose
batch is closest to the literature case's batch (ties: the smaller batch) and is labelled
descriptive: by Ciro decision 1 (2026-11-08) it is reported, it never ends checkpoint 0. A cell
with no file is written as absent, never guessed. Optional `drop` files (`finished_rows: drop`,
the sensitivity set) add drop columns to the matching row; keep-vs-drop agreement is read from
`scripts/batch_agreement.py --keep-vs-drop --json` reports, not recomputed.

Model identity: every dLLM file (keep and drop) names one `model` and one `tau`, every AR file
one `model`, and each AR file's `pairs_with` is that dLLM model. Item sets: per language the
batch 8 and batch 16 ids are one set ("48 of those items") inside the batch 1 ids.

Memory summary (`memory_summary`): memory-check pairs (dLLM + AR, longest IFEval prompts across
es + en, Ciro decision 8; stop suppressed so every row should reach the 1280 cap), at batch 16
and, when Ciro falls back, at batch 8. Global batch (spec checkpoint 0 step 1): 16 if the batch
16 pair fit (no OOM, cap reached on both sides), else 8 if a batch 8 pair was measured and fit,
else none fits (a batch that was not measured is never assumed to fit).
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

SMOKE_BATCHES = (1, 8, 16)
LANGS = ("es", "en")
LITERATURE_LANG = "en"
DLLM_SCOPE, AR_SCOPE = "dllm-batched", "ar-only"
QUANTITIES = ("speedup", "time-ratio")
MEMORY_BATCHES = (16, 8)  # preference order of the global batch
NONE_FITS = "none fits"
NOT_MEASURED_16 = "batch 16 not measured (the spec rule starts from batch 16)"
FALLBACK_NOT_MEASURED = (
    "batch 16 does not fit; spec fallback is 8, not measured: run the batch-8 memory check "
    "(--batch 8)"
)
MEMORY_CAP = 1280
IN_RANGE_LABEL = (
    "descriptive: reported next to the literature range, never ends checkpoint 0 "
    "(Ciro decision 1, 2026-11-08)"
)
SPEEDUP_DEF = "t_AR / t_dLLM (above 1 when the dLLM is faster)"
TIME_RATIO_DEF = "t_dLLM / t_AR = 1 / speedup (the spec's dLLM/AR time ratio)"

COLUMNS = (
    "lang", "batch", "status", "n_items", "dllm_model", "dllm_tau", "ar_model",
    "dllm_repeats", "ar_repeats",
    "dllm_wall_s", "ar_wall_s", "speedup_ar_over_dllm", "time_ratio_dllm_over_ar",
    "dllm_words_per_s", "ar_words_per_s", "dllm_tokens_per_s", "ar_tokens_per_s",
    "dllm_tokens_per_forward", "dllm_gen_forwards_per_word", "dllm_decode_forwards_per_word",
    "dllm_prefill_forwards", "dllm_batch_forwards",
    "dllm_mean_output_tokens", "ar_mean_output_tokens", "dllm_gpu", "ar_gpu",
    "lit_source", "lit_figure", "lit_gpu", "lit_batch", "lit_decoding_rule",
    "lit_speedup_ar_over_dllm_lo", "lit_speedup_ar_over_dllm_hi",
    "lit_time_ratio_dllm_over_ar_lo", "lit_time_ratio_dllm_over_ar_hi",
    "lit_check_batch", "in_range", "in_range_label", "mismatches",
    "drop_wall_s", "drop_speedup_ar_over_dllm", "drop_n_items", "drop_n_identical",
    "drop_share_identical",
    "dllm_file", "ar_file", "drop_file",
)  # fmt: skip
MEMORY_COLUMNS = (
    "side", "status", "model", "pairs_with", "scope", "batch", "oom", "reached_cap",
    "new_tokens_min",
    "new_tokens_max",
    "peak_allocated_gib", "peak_reserved_gib", "gpu", "error", "file",
)  # fmt: skip


# --- literature range ---------------------------------------------------------------------


def _utc(text: Any, what: str) -> datetime:
    if not isinstance(text, str) or not text:
        raise ValueError(f"{what}: missing timestamp")
    stamp = datetime.fromisoformat(text)
    if stamp.tzinfo is None:
        raise ValueError(f"{what}: timestamp {text!r} has no timezone")
    return stamp


def write_literature_range(
    path: Path | str,
    *,
    source: str,
    figure: str,
    gpu: str,
    batch: int,
    decoding_rule: str,
    ar_model: str,
    quantity: str,
    lo: float,
    hi: float,
    notes: str,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Write the literature case to `path` (new file only) and return the record. `quantity`
    names what `lo`/`hi` are: `speedup` (t_AR / t_dLLM) or `time-ratio` (t_dLLM / t_AR); both
    ranges are stored. `now` (timezone-aware) defaults to the current UTC time. Refuses an
    existing path (FileExistsError), `lo > hi`, non-positive or non-finite values, an unknown
    quantity, a batch below 1, an empty text field and a naive `now` (ValueError)."""
    from dllm_planners.trace.manifest import git_info

    if quantity not in QUANTITIES:
        raise ValueError(f"unknown quantity {quantity!r}; known: {', '.join(QUANTITIES)}")
    for name, value in (("lo", lo), ("hi", hi)):
        if not isinstance(value, int | float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    if lo > hi:
        raise ValueError(f"lo ({lo}) is greater than hi ({hi})")
    if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
        raise ValueError(f"batch must be an integer >= 1, got {batch!r}")
    fields = {"source": source, "figure": figure, "gpu": gpu, "decoding_rule": decoding_rule}
    for name, value in {**fields, "ar_model": ar_model}.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    for name, value in (("gpu", gpu), ("ar_model", ar_model)):
        if not _tokens(value):
            raise ValueError(f"{name} {value!r} has no letter or digit to match on")
    if now is None:
        now = datetime.now(UTC)
    if now.tzinfo is None:
        raise ValueError("now must carry a timezone (UTC)")
    if quantity == "speedup":
        speedup = (float(lo), float(hi))
    else:
        speedup = (1.0 / hi, 1.0 / lo)
    record = {
        "kind": "literature_range",
        **fields,
        "batch": batch,
        "ar_model": ar_model,
        "quantity_input": quantity,
        "input_range": [float(lo), float(hi)],
        "speedup": {"lo": speedup[0], "hi": speedup[1], "definition": SPEEDUP_DEF},
        "time_ratio": {
            "lo": 1.0 / speedup[1],
            "hi": 1.0 / speedup[0],
            "definition": TIME_RATIO_DEF,
        },
        "notes": notes,
        "claim": "sourced as typed by whoever ran this command; not verified by this code",
        "written_at_utc": now.astimezone(UTC).isoformat(timespec="seconds"),
        "git": git_info(),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:  # refuses an existing file
        handle.write(json.dumps(record, indent=2) + "\n")
    return record


# --- reading the speed files --------------------------------------------------------------


def _load(source: Path | str | Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(source, Mapping):
        return dict(source), "<in-memory>"
    path = Path(source)
    return json.loads(path.read_text(encoding="utf-8")), str(path)


def _check_timing(rec: Mapping[str, Any], where: str, *, scope: str) -> None:
    """Every refusal that concerns one timing file on its own."""
    if rec.get("kind") == "memory_check":
        raise ValueError(f"{where}: a memory-check file is not a timing file")
    if rec.get("scope") != scope:
        raise ValueError(f"{where}: scope {rec.get('scope')!r}, expected {scope!r}")
    if rec.get("block_cache") is False or rec.get("diagnostic"):
        raise ValueError(
            f"{where}: diagnostic file (block_cache {rec.get('block_cache')!r}, diagnostic "
            f"{rec.get('diagnostic')!r}); it is not a speed measure and cannot enter table 40"
        )
    if rec.get("oom_at_batch") is not None or rec.get("oom"):
        raise ValueError(f"{where}: OOM record (oom_at_batch {rec.get('oom_at_batch')})")
    _utc(rec.get("started_at_utc"), f"{where}: started_at_utc")
    if rec.get("lang") not in LANGS:
        raise ValueError(
            f"{where}: lang {rec.get('lang')!r}; the smoke times one language per file "
            f"({', '.join(LANGS)}, speed scripts --lang)"
        )
    batch = rec.get("batch")
    if batch not in SMOKE_BATCHES:
        raise ValueError(f"{where}: batch {batch!r} is not one of {SMOKE_BATCHES}")
    if rec.get("batch_requested") != batch:
        raise ValueError(
            f"{where}: batch_requested {rec.get('batch_requested')!r} differs from the realized "
            f"batch {batch} (fewer items than the batch asked for)"
        )
    ids = rec.get("item_ids")
    if not ids:
        raise ValueError(f"{where}: no item_ids")
    if len(ids) % batch != 0:
        raise ValueError(
            f"{where}: {len(ids)} items are not a multiple of batch {batch} (short last batch)"
        )
    per_batch = rec.get("per_batch") or []
    repeats = sorted({b["repeat"] for b in per_batch})
    if not repeats:
        raise ValueError(f"{where}: no timed batches (per_batch is empty)")
    for rep in repeats:
        seen = sorted(i for b in per_batch if b["repeat"] == rep for i in b["ids"])
        if seen != sorted(ids):
            raise ValueError(f"{where}: per_batch ids of repeat {rep} do not equal item_ids")
    if scope == AR_SCOPE and rec.get("fixed_length"):
        raise ValueError(f"{where}: fixed_length true (forced length is not a smoke timing)")


def _wall(rec: Mapping[str, Any]) -> tuple[float, int]:
    """Mean over repeats of the summed per_batch walls, and the number of repeats."""
    sums: dict[int, float] = {}
    for b in rec["per_batch"]:
        sums[b["repeat"]] = sums.get(b["repeat"], 0.0) + float(b["wall_s"])
    return sum(sums.values()) / len(sums), len(sums)


def _mean_tokens(rec: Mapping[str, Any], repeats: int) -> float | None:
    total = rec.get("tokens_total")
    return None if total is None else total / (len(rec["item_ids"]) * repeats)


def _gpu(rec: Mapping[str, Any]) -> str | None:
    return (rec.get("env") or {}).get("gpu")


def _same(a: Mapping[str, Any], b: Mapping[str, Any], where: str) -> None:
    """The fields two files of one cell must share. `lang` and the realized `batch` are the
    pairing key (files of different languages or batches never meet here; with
    `batch_requested == batch` enforced per file), and `max_new_tokens` is checked across all
    timing files before pairing."""
    if sorted(a["item_ids"]) != sorted(b["item_ids"]):
        only_a = sorted(set(a["item_ids"]) - set(b["item_ids"]))
        only_b = sorted(set(b["item_ids"]) - set(a["item_ids"]))
        raise ValueError(f"{where}: item_ids differ (only first {only_a}, only second {only_b})")
    sha_a = (a.get("dataset") or {}).get("sha256")
    sha_b = (b.get("dataset") or {}).get("sha256")
    if sha_a and sha_b and sha_a != sha_b:
        raise ValueError(f"{where}: dataset sha256 differs ({sha_a} vs {sha_b})")


def _index(
    sources: Iterable[Path | str | Mapping[str, Any]], *, scope: str, rows: str | None, side: str
) -> dict[tuple[str, int], tuple[dict[str, Any], str]]:
    out: dict[tuple[str, int], tuple[dict[str, Any], str]] = {}
    for source in sources:
        rec, where = _load(source)
        _check_timing(rec, where, scope=scope)
        if rows is not None and rec.get("finished_rows") != rows:
            raise ValueError(
                f"{where}: finished_rows {rec.get('finished_rows')!r}; the {side} set needs "
                f"{rows!r}"
            )
        key = (rec["lang"], rec["batch"])
        if key in out:
            raise ValueError(
                f"two {side} files for lang {key[0]} batch {key[1]}: {out[key][1]}, {where}"
            )
        out[key] = (rec, where)
    return out


def _tokens(text: str | None) -> set[str]:
    """Whole lowercase letter/digit runs: "A100" -> {"a100"}, "NVIDIA L40S" -> {"nvidia",
    "l40s"}, so "A10" does not match "A100" and "L4" does not match "L40S"."""
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def _matches(literature: str, measured: str | None) -> bool:
    """Every token of the literature name appears as a whole token of the measured name."""
    return bool(measured) and _tokens(literature) <= _tokens(measured)


def _rule(rec: Mapping[str, Any]) -> str:
    cache = "on" if rec.get("block_cache") else "off"
    return (
        f"{rec.get('selection', '?')} tau={rec.get('tau')}, sub-block cache {cache}, "
        f"finished_rows {rec.get('finished_rows')}"
    )


def _mismatches(
    lit: Mapping[str, Any], row: Mapping[str, Any], dllm: Mapping[str, Any] | None,
    ar: Mapping[str, Any] | None,
) -> list[str]:  # fmt: skip
    """Every way the measured English row differs from the literature case, or cannot be shown
    to match it."""
    out = []
    measured = [row["dllm_gpu"], row["ar_gpu"]]
    if not all(_matches(lit["gpu"], g) for g in measured):
        out.append(f"gpu: literature {lit['gpu']}, measured dLLM {measured[0]} / AR {measured[1]}")
    if row["batch"] != lit["batch"]:
        out.append(f"batch: literature {lit['batch']}, measured {row['batch']}")
    ours = _rule(dllm) if dllm is not None else None
    if ours != lit["decoding_rule"]:
        out.append(f"decoding rule: literature {lit['decoding_rule']!r}, measured {ours!r}")
    ar_model = None if ar is None else ar.get("model")
    if not _matches(lit["ar_model"], ar_model):
        out.append(f"AR model: literature {lit['ar_model']}, measured {ar_model}")
    out.append(
        "output length: not recorded in the literature range; measured mean output tokens per "
        f"item dLLM {_fmt(row['dllm_mean_output_tokens'])}, AR {_fmt(row['ar_mean_output_tokens'])}"
        " (the smoke times the same items to completion, each model's own output length)"
    )
    return out


def _one(files: Iterable[tuple[Mapping[str, Any], str]], field: str, what: str) -> Any:
    """The single value of `field` across `files`; refuses a missing or differing value."""
    seen: dict[Any, str] = {}
    for rec, where in files:
        value = rec.get(field)
        if value is None:
            raise ValueError(f"{where}: {field} missing ({what})")
        seen.setdefault(value, where)
    if len(seen) > 1:
        listed = ", ".join(f"{v!r} ({w})" for v, w in seen.items())
        raise ValueError(f"{what}: {field} differs across files: {listed}")
    return next(iter(seen), None)


def _check_identity(
    dllm: Mapping[tuple[str, int], tuple[dict[str, Any], str]],
    ar: Mapping[tuple[str, int], tuple[dict[str, Any], str]],
    drop: Mapping[tuple[str, int], tuple[dict[str, Any], str]],
) -> None:
    """One dLLM model and tau (keep and drop files), one AR model, and every AR file paired
    with that dLLM model (`pairs_with`)."""
    d_files = [*dllm.values(), *drop.values()]
    d_model = _one(d_files, "model", "dLLM model")
    _one(d_files, "tau", "dLLM tau")
    _one(ar.values(), "model", "AR model")
    if d_model is None:
        return
    for rec, where in ar.values():
        if rec.get("pairs_with") != d_model:
            raise ValueError(
                f"{where}: pairs_with {rec.get('pairs_with')!r} is not the dLLM model {d_model!r}"
            )


def _check_item_subsets(
    cells: Mapping[tuple[str, int], tuple[dict[str, Any], str]],
    drop: Mapping[tuple[str, int], tuple[dict[str, Any], str]] = MappingProxyType({}),
) -> None:
    """Spec: batch 8 and 16 run on "48 of those items" (the batch 1 items): per language the
    batch 8 and 16 id sets are equal and inside the batch 1 set (checked on the cells present).
    A drop file holds exactly the ids of the keep (main) file of its language and batch."""
    for (lang, batch), (rec, where) in drop.items():
        if (lang, batch) not in cells:
            raise ValueError(
                f"{where}: drop file with no keep dLLM file at lang {lang} batch {batch}"
            )
        main_rec, main_where = cells[(lang, batch)]
        if set(rec["item_ids"]) != set(main_rec["item_ids"]):
            raise ValueError(
                f"{where}: drop item_ids are not the ids of the main file at lang {lang} batch "
                f"{batch} ({main_where})"
            )
    for lang in LANGS:
        ids = {
            b: (set(cells[(lang, b)][0]["item_ids"]), cells[(lang, b)][1])
            for b in SMOKE_BATCHES
            if (lang, b) in cells
        }
        if 8 in ids and 16 in ids and ids[8][0] != ids[16][0]:
            raise ValueError(
                f"lang {lang}: batch 8 and batch 16 item_ids are not the same set "
                f"({ids[8][1]} vs {ids[16][1]})"
            )
        for b in (8, 16):
            if 1 in ids and b in ids and not ids[b][0] <= ids[1][0]:
                extra = sorted(ids[b][0] - ids[1][0])
                raise ValueError(
                    f"lang {lang}: batch {b} item_ids are not a subset of the batch 1 items "
                    f"({ids[b][1]} has {extra})"
                )


def _agreements(
    sources: Iterable[Path | str | Mapping[str, Any]],
) -> list[tuple[dict[str, Any], str]]:
    out = []
    for source in sources:
        rec, where = _load(source)
        if rec.get("comparison") != "keep-vs-drop":
            raise ValueError(f"{where}: not a keep-vs-drop agreement report")
        out.append((rec, where))
    return out


def _side_path(report: Mapping[str, Any], side: str) -> str:
    return Path(str((report.get(side) or {}).get("path", ""))).name


def smoke_table(
    literature: Path | str | Mapping[str, Any],
    dllm_files: Sequence[Path | str | Mapping[str, Any]],
    ar_files: Sequence[Path | str | Mapping[str, Any]],
    drop_files: Sequence[Path | str | Mapping[str, Any]] = (),
    drop_agreement: Path | str | Mapping[str, Any] | Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    """Table 40 rows (see the module docstring), es then en, batch 1, 8, 16. Raises ValueError on
    any refusal (the message names the file and field)."""
    lit, lit_where = _load(literature)
    if lit.get("kind") != "literature_range":
        raise ValueError(f"{lit_where}: not a literature range file")
    written = _utc(lit.get("written_at_utc"), f"{lit_where}: written_at_utc")
    dllm = _index(dllm_files, scope=DLLM_SCOPE, rows="keep", side="dLLM (keep)")
    ar = _index(ar_files, scope=AR_SCOPE, rows=None, side="AR")
    drop = _index(drop_files, scope=DLLM_SCOPE, rows="drop", side="drop")
    timing = [*dllm.values(), *ar.values(), *drop.values()]
    if timing:
        earliest = min(_utc(r["started_at_utc"], w) for r, w in timing)
        if written > earliest:
            raise ValueError(
                f"{lit_where}: the literature range must be written before any timing "
                f"(written_at_utc {lit['written_at_utc']}, earliest started_at_utc "
                f"{earliest.isoformat()})"
            )
    max_new = {r["max_new_tokens"] for r, _ in timing}
    if len(max_new) > 1:
        raise ValueError(f"max_new_tokens differs across the timing files: {sorted(max_new)}")
    _check_identity(dllm, ar, drop)
    _check_item_subsets({**ar, **dllm}, drop)
    for key, (rec, where) in ar.items():
        if key in dllm:
            _same(dllm[key][0], rec, f"{dllm[key][1]} vs {where}")
    for key, (rec, where) in drop.items():
        if key not in dllm:
            raise ValueError(
                f"{where}: drop file with no keep dLLM file at lang {key[0]} batch {key[1]}"
            )
        _same(dllm[key][0], rec, f"{dllm[key][1]} vs {where}")
    reports = [] if drop_agreement is None else _agreements(
        [drop_agreement] if isinstance(drop_agreement, str | Path | Mapping) else drop_agreement
    )  # fmt: skip

    rows = []
    for lang in LANGS:
        for batch in SMOKE_BATCHES:
            row: dict[str, Any] = dict.fromkeys(COLUMNS)
            row.update(lang=lang, batch=batch, mismatches=[])
            d = dllm.get((lang, batch))
            a = ar.get((lang, batch))
            if d is None and a is None:
                row["status"] = "absent: no files"
            elif d is None:
                row["status"] = "absent: no dLLM file"
            elif a is None:
                row["status"] = "absent: no AR file"
            else:
                row["status"] = "measured"
            for side, found in (("dllm", d), ("ar", a)):
                if found is None:
                    continue
                rec, where = found
                wall, reps = _wall(rec)
                row["n_items"] = len(rec["item_ids"])
                row[f"{side}_wall_s"] = wall
                row[f"{side}_repeats"] = reps
                row[f"{side}_words_per_s"] = rec.get("words_per_s")
                row[f"{side}_tokens_per_s"] = rec.get("tokens_per_s")
                row[f"{side}_mean_output_tokens"] = _mean_tokens(rec, reps)
                row[f"{side}_gpu"] = _gpu(rec)
                row[f"{side}_model"] = rec.get("model")
                row[f"{side}_file"] = where
            if d is not None:
                row["dllm_tau"] = d[0].get("tau")
                row["dllm_tokens_per_forward"] = d[0].get("tokens_per_forward")
                row["dllm_gen_forwards_per_word"] = d[0].get("gen_forwards_per_word")
                row["dllm_decode_forwards_per_word"] = d[0].get("decode_forwards_per_word")
                # totals as in the file: prefill_forwards sums the prefill-role forwards of every
                # row and repeat (reported apart from the headline); counters.batch_fwd is the
                # number of forwards the batches ran, summed once per call (not per row)
                row["dllm_prefill_forwards"] = d[0].get("prefill_forwards")
                row["dllm_batch_forwards"] = (d[0].get("counters") or {}).get("batch_fwd")
            if row["status"] == "measured":
                row["speedup_ar_over_dllm"] = row["ar_wall_s"] / row["dllm_wall_s"]
                row["time_ratio_dllm_over_ar"] = row["dllm_wall_s"] / row["ar_wall_s"]
            dr = drop.get((lang, batch))
            if dr is not None:
                wall, _ = _wall(dr[0])
                row["drop_wall_s"] = wall
                row["drop_file"] = dr[1]
                if a is not None:
                    row["drop_speedup_ar_over_dllm"] = row["ar_wall_s"] / wall
            if lang == LITERATURE_LANG:
                row.update(
                    lit_source=lit["source"],
                    lit_figure=lit["figure"],
                    lit_gpu=lit["gpu"],
                    lit_batch=lit["batch"],
                    lit_decoding_rule=lit["decoding_rule"],
                    lit_speedup_ar_over_dllm_lo=lit["speedup"]["lo"],
                    lit_speedup_ar_over_dllm_hi=lit["speedup"]["hi"],
                    lit_time_ratio_dllm_over_ar_lo=lit["time_ratio"]["lo"],
                    lit_time_ratio_dllm_over_ar_hi=lit["time_ratio"]["hi"],
                )
                row["mismatches"] = _mismatches(
                    lit, row, None if d is None else d[0], None if a is None else a[0]
                )
            rows.append(row)

    for report, where in reports:
        ref_name, other_name = _side_path(report, "reference"), _side_path(report, "other")
        target = next(
            (
                r
                for r in rows
                if r["drop_file"] is not None
                and Path(r["dllm_file"]).name == ref_name
                and Path(r["drop_file"]).name == other_name
            ),
            None,
        )
        if target is None:
            raise ValueError(
                f"{where}: keep-vs-drop report matches no (keep, drop) pair of this table "
                f"(reference {ref_name!r}, other {other_name!r})"
            )
        target["drop_n_items"] = report.get("n_items")
        target["drop_n_identical"] = report.get("n_identical")
        target["drop_share_identical"] = report.get("share_identical")

    measured_en = [r for r in rows if r["lang"] == LITERATURE_LANG and r["status"] == "measured"]
    if measured_en:
        check = min(measured_en, key=lambda r: (abs(r["batch"] - lit["batch"]), r["batch"]))
        lo, hi = lit["speedup"]["lo"], lit["speedup"]["hi"]
        # on the stored speedup, inclusive; never on the derived time ratio
        check["in_range"] = lo <= check["speedup_ar_over_dllm"] <= hi
        check["in_range_label"] = IN_RANGE_LABEL
        for r in rows:
            if r["lang"] == LITERATURE_LANG:
                r["lit_check_batch"] = check["batch"]
    return rows


# --- rendering ----------------------------------------------------------------------------


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, list):
        return "; ".join(str(v) for v in value)
    return str(value)


def _cell(value: Any) -> str:
    """A CSV cell: floats at full precision (the markdown rounds, the CSV does not)."""
    return repr(value) if isinstance(value, float) else _fmt(value)


def write_csv(rows: Sequence[Mapping[str, Any]], path: Path | str, columns: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({c: _cell(row.get(c)) for c in columns})


def _models(rows: Sequence[Mapping[str, Any]], key: str) -> str:
    found = sorted({str(r[key]) for r in rows if r.get(key) is not None})
    return ", ".join(found) if found else "none"


def render_table40(rows: Sequence[Mapping[str, Any]], literature: Mapping[str, Any]) -> str:
    """Markdown of table 40: the measured rows, then the literature case and the English
    mismatches. Labels: walls and rates [measured]; the range [sourced, as typed]."""
    lit = literature
    head = (
        "| lang | batch | status | n items | dLLM wall s | AR wall s | "
        "speedup (t_AR / t_dLLM) | time ratio (t_dLLM / t_AR) | "
        "dLLM words/s | AR words/s | dLLM tok/s | AR tok/s | dLLM tok/fwd | "
        "dLLM fwd/word (decode+commit) | dLLM fwd/word (decode) | "
        "dLLM prefill fwd (total) | dLLM batch fwd (total) | in range |"
    )
    lines = [
        "# Table 40: latency smoke, Fast-dLLM v2 vs AR, by language and batch",
        "",
        f"speedup = {SPEEDUP_DEF}; time ratio = {TIME_RATIO_DEF}. Wall = mean over repeats of "
        "the summed batch walls (time to finish the row's items). Prefill and batch forwards are "
        "totals over all rows and repeats of the file: prefill is reported apart from the "
        "decode + commit headline; batch forwards are the forwards the batches ran, counted once "
        "per batch call (not per row), so they are not comparable to the per-word figures. "
        "[measured]",
        "",
        f"models: dLLM {_models(rows, 'dllm_model')} (tau {_models(rows, 'dllm_tau')}), "
        f"AR {_models(rows, 'ar_model')}",
        "",
        head,
        "|" + "---|" * (head.count("|") - 1),
    ]
    keys = (
        "lang", "batch", "status", "n_items", "dllm_wall_s", "ar_wall_s",
        "speedup_ar_over_dllm", "time_ratio_dllm_over_ar", "dllm_words_per_s", "ar_words_per_s",
        "dllm_tokens_per_s",
        "ar_tokens_per_s", "dllm_tokens_per_forward", "dllm_gen_forwards_per_word",
        "dllm_decode_forwards_per_word", "dllm_prefill_forwards", "dllm_batch_forwards", "in_range",
    )  # fmt: skip
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(k)) for k in keys) + " |")
    lines += [
        "",
        "## Literature case (English rows only)",
        "",
        f"- source: {lit['source']}, {lit['figure']}; GPU {lit['gpu']}; batch {lit['batch']}; "
        f"decoding rule: {lit['decoding_rule']}; AR model {lit['ar_model']}",
        f"- speedup (t_AR / t_dLLM) range {_fmt(lit['speedup']['lo'])} to "
        f"{_fmt(lit['speedup']['hi'])} (time ratio t_dLLM / t_AR {_fmt(lit['time_ratio']['lo'])} "
        f"to {_fmt(lit['time_ratio']['hi'])}); "
        f"written {lit['written_at_utc']}; notes: {lit.get('notes')}",
        "- [sourced, as typed into `scripts/smoke_ratio.py literature`; not verified by code]",
        f"- in range: {IN_RANGE_LABEL}",
    ]
    for r in rows:
        if r["lang"] == LITERATURE_LANG and r["mismatches"]:
            lines.append(f"- en batch {r['batch']} mismatches: " + "; ".join(r["mismatches"]))
    drops = [r for r in rows if r["drop_file"] is not None]
    if drops:
        lines += ["", "## Drop sensitivity (finished_rows drop)", ""]
        for r in drops:
            lines.append(
                f"- {r['lang']} batch {r['batch']}: drop wall {_fmt(r['drop_wall_s'])} s, "
                f"speedup (t_AR / t_dLLM) {_fmt(r['drop_speedup_ar_over_dllm'])}, keep-vs-drop "
                "identical "
                f"{_fmt(r['drop_n_identical'])}/{_fmt(r['drop_n_items'])}"
            )
    return "\n".join(lines) + "\n"


# --- memory summary (table 43) ------------------------------------------------------------


def _check_memory(rec: Mapping[str, Any], where: str, *, scope: str, cap: int) -> None:
    if rec.get("kind") != "memory_check":
        raise ValueError(f"{where}: not a memory-check file (kind {rec.get('kind')!r})")
    if rec.get("scope") != scope:
        raise ValueError(f"{where}: scope {rec.get('scope')!r}, expected {scope!r}")
    batch = rec.get("batch")
    if batch not in MEMORY_BATCHES or rec.get("batch_requested") != batch:
        raise ValueError(
            f"{where}: the memory check runs one batch of 16 or 8 (batch {batch}, requested "
            f"{rec.get('batch_requested')})"
        )
    if rec.get("lang") is not None:
        raise ValueError(
            f"{where}: lang {rec.get('lang')!r}; the memory check takes the longest prompts "
            "across es + en (Ciro decision 8), so lang must be unset"
        )
    if rec.get("max_new_tokens") != cap:
        raise ValueError(
            f"{where}: max_new_tokens {rec.get('max_new_tokens')}, the memory check runs to the "
            f"{cap} cap"
        )


def _memory_index(
    sources: Any, *, scope: str, side: str, cap: int
) -> dict[int, tuple[dict[str, Any], str]]:
    if isinstance(sources, str | Path | Mapping):
        sources = [sources]
    out: dict[int, tuple[dict[str, Any], str]] = {}
    for source in sources:
        rec, where = _load(source)
        _check_memory(rec, where, scope=scope, cap=cap)
        batch = rec["batch"]
        if batch in out:
            raise ValueError(f"two {side} memory files at batch {batch}: {out[batch][1]}, {where}")
        out[batch] = (rec, where)
    return out


def _memory_row(side: str, rec: Mapping[str, Any], where: str) -> dict[str, Any]:
    new = rec.get("new_tokens") or []
    return {
        "side": side,
        "status": "measured",
        "model": rec.get("model"),
        "pairs_with": rec.get("pairs_with"),
        "scope": rec.get("scope"),
        "batch": rec.get("batch"),
        "oom": bool(rec.get("oom")),
        "reached_cap": bool(rec.get("reached_cap")) and not rec.get("oom"),
        "new_tokens_min": min(new) if new else None,
        "new_tokens_max": max(new) if new else None,
        "peak_allocated_gib": rec.get("peak_allocated_gib"),
        "peak_reserved_gib": rec.get("peak_reserved_gib"),
        "gpu": _gpu(rec),
        "error": rec.get("error"),
        "file": where,
    }


def memory_summary(
    dllm_mem: Any,
    ar_mem: Any,
    *,
    max_new_tokens: int = MEMORY_CAP,
) -> dict[str, Any]:
    """The global batch and the peaks for table 43. `dllm_mem` and `ar_mem` are one memory-check
    file each, or several (one per batch: 16, and 8 when Ciro falls back); files pair by batch.
    Refuses non-memory files, wrong scopes, a batch other than 16 or 8, a file without a partner
    at its batch, two files of one side at one batch, a language filter, a cap other than
    `max_new_tokens` (default the spec's IFEval cap 1280), differing `ids` or dataset within a
    pair, an AR `pairs_with` that is not the dLLM `model`, and differing models across batches.
    An OOM or `reached_cap: false` is not a refusal: that batch does not fit. Global batch: 16
    if the 16 pair fit, else 8 if an 8 pair was measured and fit, else "none fits"
    (`global_batch` None; an unmeasured batch is never assumed to fit)."""
    d_idx = _memory_index(dllm_mem, scope=DLLM_SCOPE, side="dLLM", cap=max_new_tokens)
    a_idx = _memory_index(ar_mem, scope=AR_SCOPE, side="AR", cap=max_new_tokens)
    if set(d_idx) != set(a_idx):
        raise ValueError(
            f"memory files do not pair by batch (dLLM at {sorted(d_idx)}, AR at {sorted(a_idx)})"
        )
    rows: list[dict[str, Any]] = []
    fits: dict[int, bool] = {}
    reasons: list[str] = []
    ids: dict[int, list[str]] = {}
    for batch in MEMORY_BATCHES:
        if batch not in d_idx:
            continue
        (d, d_where), (a, a_where) = d_idx[batch], a_idx[batch]
        if sorted(d.get("ids") or []) != sorted(a.get("ids") or []):
            raise ValueError(
                f"{d_where} vs {a_where}: ids differ ({d.get('ids')} vs {a.get('ids')})"
            )
        sha_d = (d.get("dataset") or {}).get("sha256")
        sha_a = (a.get("dataset") or {}).get("sha256")
        if sha_d and sha_a and sha_d != sha_a:
            raise ValueError(f"{d_where} vs {a_where}: dataset sha256 differs")
        if not d.get("model") or a.get("pairs_with") != d.get("model"):
            raise ValueError(
                f"{a_where}: pairs_with {a.get('pairs_with')!r} is not the dLLM model "
                f"{d.get('model')!r} ({d_where})"
            )
        ids[batch] = list(d.get("ids") or [])
        ok = True
        for side, rec, where in (("dllm", d, d_where), ("ar", a, a_where)):
            rows.append(_memory_row(side, rec, where))
            if rec.get("oom"):  # checked first: reached_cap is also false on an OOM record
                reasons.append(f"{side} ({rec.get('model')}): OOM at batch {batch}")
                ok = False
            elif not rec.get("reached_cap"):
                reasons.append(f"{side} ({rec.get('model')}): reached_cap false at batch {batch}")
                ok = False
        fits[batch] = ok
    for side in ("dllm", "ar"):
        models = {r["model"] for r in rows if r["side"] == side}
        if len(models) > 1:
            raise ValueError(f"the {side} memory files name different models: {sorted(models)}")
    chosen = next((b for b in MEMORY_BATCHES if fits.get(b)), None)
    # the batches the spec rule needed (16 always, 8 once 16 does not fit) but no file covers
    needed = [16] if fits.get(16) else [16, 8]
    not_measured = [b for b in needed if b not in fits]
    notes = list(reasons)
    if 16 not in fits:
        notes.append(NOT_MEASURED_16)
    elif not fits[16] and 8 not in fits:
        notes.append(FALLBACK_NOT_MEASURED)
    if chosen is not None:
        done = f"both fit at batch {chosen} and reached the {max_new_tokens} cap"
        reason = "; ".join(notes) + f" -> {done}" if notes else done
    else:
        reason = "; ".join(notes) + f" -> {NONE_FITS}"
    for batch in not_measured:
        rows.append(
            {**dict.fromkeys(MEMORY_COLUMNS), "side": "dllm+ar", "batch": batch,
             "status": "not measured"}
        )  # fmt: skip
    return {
        "global_batch": chosen,
        "status": NONE_FITS if chosen is None else "fits",
        "reason": reason,
        "measured_batches": [b for b in MEMORY_BATCHES if b in fits],
        "not_measured_batches": not_measured,
        "fits": {str(b): fits[b] for b in fits},
        "max_new_tokens": max_new_tokens,
        "ids": ids,
        "rows": rows,
    }


def render_table43_memory(summary: Mapping[str, Any]) -> str:
    """Markdown of the memory part of table 43 (checks a to d come from elsewhere)."""
    head = (
        "| side | status | model | batch | OOM | reached cap | peak allocated GiB | "
        "peak reserved GiB "
        "| GPU |"
    )
    lines = [
        "# Table 43 (memory part): global batch and peak memory",
        "",
        f"global batch: {summary['global_batch'] or NONE_FITS} ({summary['reason']}) [measured "
        "peaks; the choice is the spec rule]",
        f"measured batches: {', '.join(map(str, summary['measured_batches']))}",
        "",
        head,
        "|" + "---|" * (head.count("|") - 1),
    ]
    for r in summary["rows"]:
        lines.append(
            "| "
            + " | ".join(
                _fmt(r.get(k))
                for k in (
                    "side",
                    "status",
                    "model",
                    "batch",
                    "oom",
                    "reached_cap",
                    "peak_allocated_gib",
                    "peak_reserved_gib",
                    "gpu",
                )  # fmt: skip
            )
            + " |"
        )
    counts = ", ".join(f"batch {b}: {len(i)} ids" for b, i in summary["ids"].items())
    lines += ["", f"prompts: {counts}; max_new_tokens {summary['max_new_tokens']}"]
    return "\n".join(lines) + "\n"
