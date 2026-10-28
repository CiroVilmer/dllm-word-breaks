"""Paired contrast of the broken-word rates (`metrics/broken_words.py` rows): every cell against
the one-token-per-step reference of the same model, sampling settings and seed, prompt by prompt
-> `results/<exp>/paired.csv` (written by `analysis.aggregate.aggregate`).

Why paired: the observational split "co-revealed vs not" inside one cell compares different
words in different contexts. Here the same prompt is decoded by the same model twice, once one
token per step, so a difference in the rates is attributable to the setting [hypothesis: holds
only as far as the reference is really the low-parallelism counterfactual; see below].

PROVISIONAL definitions [hypothesis: chosen for the H-001 smoke, not reviewed by a human]:
- Group: model, seed and the scorer's `decoding_fields` (temperature, top_p, max_new_tokens,
  block_size, alg, chat, requested dtype, spec tag), from each cell's sample rows: everything
  that identifies a cell's decoding apart from its parallelism level, so a cell never pairs with
  the reference of a group that decodes differently.
- Reference: the cell of the group whose sample rows carry `reference` (set by the scorer from
  the run's manifest, `metrics.broken_words.reference_kind`): threshold tau == 1.0, or a
  `top-k-schedule*` rule with steps == max_new_tokens. For Dream the latter is the
  lowest-parallelism cell, NOT exactly one token per step; read `kept_tokens_per_reveal_fwd_ref`.
- An autoregressive cell never carries `reference` (`reference_kind` returns None for it) and its
  model differs from every dLLM's, so it sits in a group of its own and its row is
  `no_reference`: it is never paired with, nor used as, a dLLM reference (AR is a control).
- Every other cell of the group is a parallel cell, paired over the sample ids present in both.
- Per prompt, the per-sample rates of `aggregate.sample_rates` (token-level oov_rate, dup_rate,
  combined_rate of that one sample; type-level oov_type_rate, combined_type_rate) in both cells,
  and d = parallel - reference. `d_<rate>` = mean of d over the prompts where both rates are
  defined (`d_<rate>_n` of them): a MACRO mean over prompts, unlike the pooled token rates of
  summary.csv. `<rate>_ref` / `<rate>_par` are MACRO averages of each side's per-sample rates
  over the same prompts, NOT the pooled rates of summary.csv (they differ when samples differ
  in length).
- A prompt whose output has no OOV-scorable multi-token word (in either cell) has no OOV rate
  and drops out of `d_oov_rate` and `d_oov_type_rate` (`d_<rate>_n` reports how many stayed).
  Such outputs are often the most degenerate ones (e.g. one short word repeated), so the OOV
  differences may understate the damage [hypothesis: not measured]; the dup and combined
  differences keep those prompts whenever they have a pair or a word.
- 95% CI of `d_<rate>`: paired percentile bootstrap (resample the common prompts with
  replacement, 2,000 resamples, `random.Random(0)`, the code of `aggregate.bootstrap_replicates`).
  It describes prompt-to-prompt variation of this prompt set and seed only; it is not a test of
  H-001.
- `identical_outputs`: prompts whose kept output text (before the first stop token) is the same
  in both cells. `kept_tokens_per_reveal_fwd_ref` / `_par`: kept tokens / distinct reveal
  forwards, pooled over the common prompts.
- `status` other than `ok` means the row is not paired: `no_reference` (the group has no
  reference cell), `ambiguous_reference` (more than one; `reference_setting` lists them),
  `no_pairing_fields` (this cell's rows were scored before these fields existed: re-run
  `score`), `reference_missing_fields` (no reference in the group, but a cell of the same model
  and seed lacks the fields, so the reference may be among them: re-run `score`),
  `no_common_prompts`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dllm_planners.analysis.aggregate import (
    PAIRED_RATES,
    _ratio,
    _write_csv,
    bootstrap_replicates,
    cell_units,
    percentile_ci,
    sample_rates,
)
from dllm_planners.metrics.broken_words import DECODING_FIELDS

PAIR_KEYS = ("model", "seed", *DECODING_FIELDS)
PAIRING_FIELDS = ("reference", *DECODING_FIELDS)
RERUN_SCORE = ("no_pairing_fields", "reference_missing_fields")
STATUS_OK = "ok"
PAIRED_COLUMNS = (
    "experiment",
    "model",
    "seed",
    "temperature",
    "top_p",
    "max_new_tokens",
    "block_size",
    "alg",
    "chat",
    "dtype",
    "tag",
    "reference_setting",
    "parallel_setting",
    "reference_kind",
    "status",
    "n_prompts",
    "identical_outputs",
    "kept_tokens_per_reveal_fwd_ref",
    "kept_tokens_per_reveal_fwd_par",
    *(
        col
        for rate in PAIRED_RATES
        for col in (
            f"d_{rate}",
            f"d_{rate}_lo",
            f"d_{rate}_hi",
            f"d_{rate}_n",
            f"{rate}_ref",
            f"{rate}_par",
        )
    ),
    "reference_run_id",
    "parallel_run_id",
    "scorer",
)


def _cell_info(key: tuple, meta: Mapping, samples: Mapping[str, Mapping]) -> dict | None:
    """The pairing fields of one cell (from its first sample row), or None when its rows were
    scored before these fields existed."""
    if not samples:
        return None
    first = samples[min(samples)]
    if any(f not in first for f in PAIRING_FIELDS):
        return None
    model, setting, seed = key
    info = {f: first[f] for f in PAIRING_FIELDS}
    return {**info, "model": model, "setting": setting, "seed": seed, **meta}


def _base(info: Mapping[str, Any], status: str) -> dict[str, Any]:
    return {
        **dict.fromkeys(PAIRED_COLUMNS),
        "experiment": info.get("experiment"),
        "model": info["model"],
        "seed": info["seed"],
        **{f: info.get(f) for f in DECODING_FIELDS},
        "parallel_setting": info["setting"],
        "parallel_run_id": info.get("run_id"),
        "reference_setting": None,
        "status": status,
        "scorer": info.get("scorer"),
    }


def _kept_ratio(units: Mapping[str, Mapping[str, float]], ids: Sequence[str]) -> float | None:
    kept = sum(units[i]["n_kept"] for i in ids)
    fwds = sum(units[i]["n_kept_fwds"] for i in ids)
    return kept / fwds if fwds else None


def _pair(ref: Mapping, par: Mapping, units: Mapping, samples: Mapping) -> dict[str, Any]:
    rk, pk = ref["key"], par["key"]
    row = _base(par, STATUS_OK)
    row.update(
        reference_setting=ref["setting"],
        reference_run_id=ref.get("run_id"),
        reference_kind=ref["reference"],
    )
    common = sorted(set(units[rk]) & set(units[pk]))
    row["n_prompts"] = len(common)
    if not common:
        row["status"] = "no_common_prompts"
        return row
    texts = [(samples[rk][i].get("kept_text"), samples[pk][i].get("kept_text")) for i in common]
    if all(r is not None and p is not None for r, p in texts):
        row["identical_outputs"] = sum(1 for r, p in texts if r == p)
    row["kept_tokens_per_reveal_fwd_ref"] = _kept_ratio(units[rk], common)
    row["kept_tokens_per_reveal_fwd_par"] = _kept_ratio(units[pk], common)
    # Per prompt, each rate as (sum, defined) counter pairs: summed over prompts, the ratio is the
    # mean over the prompts where both rates are defined; the bootstrap reuses aggregate's code.
    diffs: dict[str, dict[str, float]] = {}
    for sid in common:
        r_rates, p_rates = sample_rates(units[rk][sid]), sample_rates(units[pk][sid])
        unit: dict[str, float] = {}
        for rate in PAIRED_RATES:
            r, p = r_rates[rate], p_rates[rate]
            both = r is not None and p is not None
            unit[f"{rate}_n"] = 1.0 if both else 0.0
            unit[f"{rate}_d"] = p - r if both else 0.0
            unit[f"{rate}_r"] = r if both else 0.0
            unit[f"{rate}_p"] = p if both else 0.0
        diffs[sid] = unit
    total: dict[str, float] = defaultdict(float)
    for unit in diffs.values():
        for name, value in unit.items():
            total[name] += value
    stats = [_ratio(f"{rate}_d", f"{rate}_n") for rate in PAIRED_RATES]
    reps = bootstrap_replicates(diffs, stats)
    for rate, stat, rep in zip(PAIRED_RATES, stats, reps, strict=True):
        row[f"d_{rate}"] = stat(total)
        row[f"d_{rate}_lo"], row[f"d_{rate}_hi"] = percentile_ci(rep)
        row[f"d_{rate}_n"] = int(total[f"{rate}_n"])
        row[f"{rate}_ref"] = _ratio(f"{rate}_r", f"{rate}_n")(total)
        row[f"{rate}_par"] = _ratio(f"{rate}_p", f"{rate}_n")(total)
    return row


def paired_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One paired.csv dict per non-reference cell (see the module doc for every definition),
    sorted by group then parallel setting."""
    units, meta, samples = cell_units(rows)
    out: list[dict[str, Any]] = []
    groups: dict[tuple, list[dict]] = defaultdict(list)
    unscored: set[tuple] = set()  # (model, seed) of cells without the pairing fields
    for key in sorted(units, key=lambda k: tuple(str(x) for x in k)):
        info = _cell_info(key, meta[key], samples.get(key, {}))
        if info is None:
            model, setting, seed = key
            bare = {"model": model, "setting": setting, "seed": seed, **meta[key]}
            out.append(_base(bare, "no_pairing_fields"))
            unscored.add((model, seed))
            continue
        info["key"] = key
        groups[tuple(info[k] for k in PAIR_KEYS)].append(info)
    for gkey in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        members = groups[gkey]
        refs = [m for m in members if m["reference"]]
        others = [m for m in members if not m["reference"]]
        if len(refs) == 1:
            out.extend(_pair(refs[0], m, units, samples) for m in others)
            continue
        if refs:
            status = "ambiguous_reference"
        elif (members[0]["model"], members[0]["seed"]) in unscored:
            status = "reference_missing_fields"
        else:
            status = "no_reference"
        for m in others:
            row = _base(m, status)
            if refs:
                row["reference_setting"] = "|".join(sorted(str(r["setting"]) for r in refs))
            out.append(row)
    return out


def write_paired(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    log: Callable[[str], None] | None = None,
) -> Path:
    """Write paired.csv; `log` gets one line per row that is not paired."""
    return write_paired_rows(path, paired_rows(rows), log=log)


def write_paired_rows(
    path: Path,
    out: Sequence[Mapping[str, Any]],
    *,
    log: Callable[[str], None] | None = None,
) -> Path:
    """Write already computed `paired_rows` (so a caller that also needs them computes once)."""
    if log is not None:
        for row in out:
            if row["status"] != STATUS_OK:
                hint = " (re-run score)" if row["status"] in RERUN_SCORE else ""
                status = row["status"]
                log(f"  not paired: {row['model']} {row['parallel_setting']}: {status}{hint}")
    return _write_csv(path, PAIRED_COLUMNS, out)
