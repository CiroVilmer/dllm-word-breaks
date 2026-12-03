"""Experiment specs (`configs/experiments/<exp>.yaml`) and their expansion into grid cells.

A spec names a dataset, `max_new_tokens`, default seeds and a list of cell groups. Each group is a
model with a `rate` (how fast it reveals) that expands into one cell per rate value and seed:

- `{kind: threshold, tau: [...]}`: `--planner threshold --tau t` (Fast-dLLM v2).
- `{kind: steps_fraction, values: [...]}`: `--planner topk --steps max_new / v`, the official
  step schedule (Qwen3, LLaDA, Dream); `v` must divide `max_new_tokens`.
- `{kind: topk, k: [...]}`: `--planner topk --k k`, a fixed k tokens per step (count rule
  `top-k`), slug `k<k>`. Each k is an integer >= 1. Which models take it is decided per cell by
  `validate_config` and the profiles in `plan` (Dream, for one, runs only its schedule; an AR
  model only rate kind `autoregressive`), and `plan` rejects a k above the model's window
  (`regime.window_size`: the Fast-dLLM v2 sub-block of 8, the block of a full-diffusion model),
  which would repeat the k = window decode. With fewer than k masks left in the window the step
  reveals all of them (`TopK`), so the realized tokens per step can be below k.
- `{kind: threshold-prefix, tau: [...]}`: `--planner threshold-prefix --tau t`, the count rule
  `threshold-prefix` (PARD, 2607.24306; co-reveal grouping), slug `ptau<tau>` (`ptau0.9`). Fast-dLLM
  v2 only (`validate_config`); takes `engine: batched` like `threshold`.
- Group key `grouping: <rule>` (rate kind `topk` only; Fast-dLLM v2 only, checked by
  `validate_config` in `plan`): the E3b grouping arm of the planner (ADR-0014), one of
  `one-per-word`, `random-paced`, `no-adjacent-pair`, `shifted-boundary`, or `co-reveal` (the
  default; an explicit `co-reveal` is the same cell as an absent key). An arm adds its marker after
  the rate in the slug: `-gopw`, `-grp`, `-gnap`, `-gsb` (`k4-gopw`, `k4-gopw-b16`), so a topk
  cell's `tag` must not start with one of them. The marker is part of the rate, not of the tag
  (`metrics.broken_words.cell_tag`): an arm cell pairs with the same reference as the co-reveal
  cells of its batch size. Every cell's decode gets each sample's `sample_seed`
  (`bench/execute.py`), which `random-paced` needs.
- `{kind: autoregressive}` (no values): an AR model (`pairs_with` names its paired dLLM; optional
  when the model has one pair), resolved to `--planner topk` with k=1, slug `ar`. Greedy decoding
  ignores the seed, so the group must have exactly one seed. An AR cell is a control and never
  the reference of a paired contrast (`metrics.broken_words.reference_kind`).
  `{kind: autoregressive, engine: hf-generate, batch: [1, 16]}`: the quality outputs come from
  HF `generate` in static, left-padded batches of each listed size (any positive integers,
  distinct), one cell per batch size, slug `ar-gen-b<B>`; the loop replays them into the same
  trace (`models/ar_generate.py`). `engine: loop` (or no engine) is the cell above, same id.
  Group key `derive_from: <dLLM key>` (hf-generate only, `tag` required): the cell is built
  from the run of the same model paired with that dLLM, cut at this cell's stop set, with no
  model load (`bench/derive.py`); `plan` checks that it is exact.
- `engine: batched, batch: [B, ...]` on rate kind `threshold` or `topk` (Fast-dLLM v2, and
  Nemotron-Labs-Diffusion as described below; `plan` rejects it on any other model): the
  Fast-dLLM v2 cell decodes static batches of B rows with
  `decoding.batch_loop.decode_batch` (official batch_sample schedule, sub-block cache on, the
  planner per row, finished rows kept inert), one cell per rate value and batch size, slug
  `<rate slug>-b<B>` (`tau0.9-b16`, `k2-b16`). The scorer reads `b<B>` as the start of the tag
  (`metrics.broken_words.cell_tag`), so a batched cell pairs only with cells of the same batch
  size: its reference is a batched `tau1.0` cell at that B, never a loop cell. A `tag` matching
  `b<digits>` is therefore rejected on threshold and topk groups. `finished_rows` is not a spec
  key: bench trace cells always keep finished rows (`drop` exists only in the timed speed path).
  The Nemotron-Labs-Diffusion diffusion key takes `engine: batched` on `threshold-prefix` and
  `topk` too: its cells decode with the left-padded `decode_batch_nemotron`
  (`models/nemotron_batch.py`), dispatched through the profile (`plan` checks the model).
- `{kind: autoregressive, engine: batched, batch: [B, ...]}`: only for a model whose profile has a
  batched AR decoder (the Nemotron AR key; checked at parse time), one cell per batch size, slug
  `ar-b<B>`; the batch decoder in AR mode, the same trace as the loop engine. On such a
  model an AR cell's `tag` must not start with `b<digits>` either (on any other AR model, e.g.
  Qwen, it may, as before).
- Rate key `batching: padded | length-bucketed` (engine `batched` only; the key is refused on any
  other engine): `padded` (the default) cuts the canonical batches (left padding, prompts of
  different lengths together); `length-bucketed` cuts batches of one prompt length only
  (`speed.batching.length_bucketed_batches`), allowed only on a profile with
  `allows_length_bucketing` (Nemotron; `plan` checks it). It adds `-lb` after the batch marker
  (`k2-b32-lb`); `padded`, explicit or absent, is the same cell (same slug and id). The tag
  `lb` / `lb-...` is reserved only on a profile with `allows_length_bucketing`.
- Group key `conf_scale: <s>` (a finite number > 0; `plan` allows it only on the
  Nemotron-Labs-Diffusion diffusion key or an adapter key of it, engine `batched`): the D2 cell,
  whose denoise confidences come from softmax(s * logits) with the argmax token unchanged
  (`models.nemotron.block_view`), passed to each batched decode call (cells with different scales
  share one model load). It adds `-cs<s>` after the batch markers (`ptau0.9-b32-cs1.15`; an int is
  written as its float, `cs2.0`), so the scorer's tag (`b32-cs1.15`) keeps D2 cells out of the
  paired groups of the unscaled cells. No tag can fake the marker: tags hold no `.`. Absent, the
  cell and its id are as before (`OMIT_WHEN_DEFAULT`).

Optional per group: `block_size`, `sampling` ({alg, temperature, top_p}, Dream only), `seeds`
(replaces the default), `limit` (decode only N dataset items: a tag-stratified subset, see
`select_items`), `tag` (appended to the run id slug, to tell apart cells that differ only in
sampling) and `eos_suppress` (true or false: LLaDA's EOS-confidence suppression,
`confidence_eos_eot_inf`, set per task; `false` is `--no-eos-suppress`). An absent
`eos_suppress` keeps the model default (on for LLaDA) and so does `true`: both are the same
`RunConfig`, hence the same cell. `false` adds the marker `noeos` to the slug before the tag
(`k2-noeos`, `steps128-noeos-greedy`): the run id differs from the suppressed cell's, and the
scorer, which reads the tag back from the slug (`metrics.broken_words.cell_tag`), keeps the two
in different paired groups; a `tag` equal to `noeos` or starting with `noeos-` is therefore
rejected (it would fake the marker). `plan` rejects the key on a model whose profile has no
suppression and prints the effective setting on every row of a model that has it
(`eos_suppress=on (default)` when the key is absent).

Cell identity: `cell_id` is the first 12 hex chars of the sha256 of a canonical JSON of the
dataset sha256, the model key and its registry revision, the resolved `RunConfig` without the
seed (planner, rate, block size, loader-affecting fields, `max_new_tokens`, chat, dtype) and the
seed. A changed dataset or config therefore always yields a different `cell_id`. Fields added
to `RunConfig` later (`OMIT_WHEN_DEFAULT`) are left out while at their default, so older ids
hold. `limit` is left out on purpose: raising it resumes the same cell. The run id is
`<exp>-<model>-<slug>-s<seed>`; it does not hash the cell, so `plan` refuses an existing run
directory that belongs to another cell.

Optional top-level `langs: [<code>, ...]`: restrict the spec to the dataset items whose `lang` is
in the list (a non-empty list of distinct codes, each present in the dataset). `load_spec` filters
the items once, before any item selection, so pairs, canonical batches, length buckets, plan
counts and estimates, `status`, `score`, `aggregate`, `rows` and `--check-prompts` all see only
those languages. `dataset_sha` stays the file's sha256 (the dataset meta checks hash the file); the
sorted list enters the cell id when present, so a run started without `langs` (or with other
languages) is refused on resume as another cell, and an absent key leaves every id unchanged.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import yaml

from dllm_planners.api.paths import RUN_ID_PATTERN
from dllm_planners.bench.slugs import GROUPING_SLUGS
from dllm_planners.data.io import read_dataset
from dllm_planners.data.schema import DatasetItem
from dllm_planners.models.ar import ar_pair
from dllm_planners.models.registry import ROOT, load_registry
from dllm_planners.runs import RunConfig, resolve_defaults
from dllm_planners.runs.config import (
    CO_REVEAL,
    ENGINE_BATCHED,
    ENGINE_HF_GENERATE,
    ENGINE_LOOP,
    ENGINES,
    GROUPINGS,
)
from dllm_planners.runs.profiles import BATCHING_PADDED, BATCHINGS, PROFILES

TOP_KEYS = {"name", "description", "dataset", "max_new_tokens", "seeds", "dtype", "cells", "langs"}
REQUIRED_TOP_KEYS = {"name", "dataset", "max_new_tokens", "seeds", "cells"}
CELL_KEYS = {
    "model",
    "rate",
    "block_size",
    "sampling",
    "seeds",
    "limit",
    "tag",
    "pairs_with",
    "eos_suppress",
    "derive_from",
    "grouping",
    "conf_scale",
}
SAMPLING_KEYS = {"alg", "temperature", "top_p"}
RATE_KEYS = {
    "threshold": {"kind", "tau", "engine", "batch", "batching"},
    "steps_fraction": {"kind", "values"},
    "topk": {"kind", "k", "engine", "batch", "batching"},
    "threshold-prefix": {"kind", "tau", "engine", "batch", "batching"},
    "autoregressive": {"kind", "engine", "batch", "batching"},
}
AR_KIND = "autoregressive"
AR_SLUG = "ar"
AR_GEN_SLUG = "ar-gen"
TOPK_KIND = "topk"
PREFIX_KIND = "threshold-prefix"  # count rule threshold-prefix (PARD), slug `ptau<tau>`
TAU_KINDS = ("threshold", PREFIX_KIND)
BATCHED_KINDS = (*TAU_KINDS, TOPK_KIND)  # rate kinds that take engine batched
NO_EOS_SLUG = "noeos"  # slug marker of a cell with the EOS-confidence suppression off
LENGTH_BUCKETED_SLUG = "lb"  # slug marker of `batching: length-bucketed`, after `-b<B>`
CONF_SCALE_SLUG = "cs"  # slug marker of `conf_scale: s` (`-cs1.15`), after the batch markers
CELL_ID_LEN = 12


class SpecError(ValueError):
    """The spec file is malformed (structure, unknown keys, impossible rates)."""


@dataclass(frozen=True)
class CellGroup:
    """One entry of `cells:` in the spec, before expansion."""

    model: str
    rate_kind: str
    rate_values: tuple[float, ...]
    block_size: int | None = None
    sampling: dict[str, Any] = field(default_factory=dict)
    seeds: tuple[int, ...] | None = None
    limit: int | None = None
    tag: str | None = None
    pairs_with: str | None = None
    eos_suppress: bool | None = None  # None: the key is absent (the model default)
    engine: str = ENGINE_LOOP  # autoregressive: rate_values are then the batch sizes
    derive_from: str | None = None
    batches: tuple[int, ...] = ()  # engine batched: one cell per batch size
    grouping: str = CO_REVEAL  # rate kind topk only
    batching: str = BATCHING_PADDED  # engine batched only
    conf_scale: float | None = None  # None: the key is absent (the official softmax)


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    path: Path
    spec_sha: str  # sha256 of the spec file bytes
    dataset_path: Path
    dataset_name: str
    items: tuple[DatasetItem, ...]  # sorted by id
    dataset_sha: str
    max_new_tokens: int
    seeds: tuple[int, ...]
    dtype: str
    groups: tuple[CellGroup, ...]
    description: str | None = None
    langs: tuple[str, ...] | None = None  # the `langs` key; None: every language of the dataset


@dataclass(frozen=True)
class Cell:
    """One run directory: a model, a `RunConfig` (its seed normalised to 0) and a seed."""

    model: str
    config: RunConfig
    seed: int
    cell_id: str
    run_id: str
    slug: str
    limit: int | None
    rate_kind: str = "threshold"
    eos_suppress: bool | None = None  # as the spec wrote it; None: absent (the model default)

    @property
    def run_config(self) -> RunConfig:
        return replace(self.config, seed=self.seed)


def _require(cond: bool, where: str, message: str) -> None:
    if not cond:
        raise SpecError(f"{where}: {message}")


def _check_keys(obj: Any, allowed: set[str], where: str) -> None:
    _require(isinstance(obj, dict), where, f"expected a mapping, got {type(obj).__name__}")
    unknown = set(obj) - allowed
    _require(not unknown, where, f"unknown keys {sorted(unknown)} (allowed: {sorted(allowed)})")


def _int_list(value: Any, where: str) -> tuple[int, ...]:
    ok = isinstance(value, list) and value and all(type(v) is int for v in value)
    _require(bool(ok), where, f"expected a non-empty list of integers, got {value!r}")
    return tuple(value)


def _batch_sizes(rate: dict, where: str, engine: str) -> tuple[int, ...]:
    _require("batch" in rate, where, f"engine {engine} needs `batch: [...]`")
    values = _int_list(rate["batch"], f"{where}.batch")
    _require(
        all(v >= 1 for v in values) and len(set(values)) == len(values),
        where,
        f"batch must be distinct integers >= 1: {list(values)}",
    )
    return values


def _batched_sizes(rate: dict, where: str) -> tuple[int, ...]:
    """The batch sizes of a threshold or topk rate: () for the loop engine."""
    _require(
        "finished_rows" not in rate,
        where,
        "finished_rows is not a spec key: bench trace cells always keep finished rows "
        "(finished_rows: keep); drop exists only in the timed speed path",
    )
    _check_keys(rate, RATE_KEYS[rate["kind"]], where)
    engine = rate.get("engine", ENGINE_LOOP)
    _require(
        engine in (ENGINE_LOOP, ENGINE_BATCHED),
        where,
        f"engine must be {ENGINE_LOOP} or {ENGINE_BATCHED} for rate kind {rate['kind']}: "
        f"{engine!r}",
    )
    if engine == ENGINE_LOOP:
        _require("batch" not in rate, where, f"batch needs engine {ENGINE_BATCHED}")
        return ()
    return _batch_sizes(rate, where, engine)


def _batching(rate: dict, where: str, engine: str) -> str:
    """The `batching` rate key: engine batched only, one of `BATCHINGS` (padded when absent)."""
    if "batching" not in rate:
        return BATCHING_PADDED
    _require(
        engine == ENGINE_BATCHED,
        where,
        f"batching only applies to engine {ENGINE_BATCHED} (Nemotron batched cells)",
    )
    value = rate["batching"]
    _require(value in BATCHINGS, where, f"batching must be one of {list(BATCHINGS)}: {value!r}")
    return value


def _allows_length_bucketing(model: str) -> bool:
    profile = PROFILES.get(model)
    return profile is not None and profile.allows_length_bucketing


def _has_batched_ar_decoder(model: str) -> bool:
    profile = PROFILES.get(model)
    return profile is not None and profile.autoregressive and profile.batch_loader is not None


def _parse_group(raw: Any, index: int, max_new: int, default_seeds: tuple[int, ...]) -> CellGroup:
    where = f"cells[{index}]"
    _check_keys(raw, CELL_KEYS, where)
    _require("model" in raw and "rate" in raw, where, "needs `model` and `rate`")
    rate = raw["rate"]
    _require(
        isinstance(rate, dict) and rate.get("kind") in RATE_KEYS,
        where,
        f"rate kind must be one of {sorted(RATE_KEYS)}, got {rate!r}",
    )
    kind = rate["kind"]
    batches = _batched_sizes(rate, f"{where}.rate") if kind in BATCHED_KINDS else ()
    _check_keys(rate, RATE_KEYS[kind], f"{where}.rate")
    engine = rate.get("engine", ENGINE_LOOP)
    if kind == AR_KIND:
        _require(
            engine in (*ENGINES, ENGINE_BATCHED),
            f"{where}.rate",
            f"engine must be one of {[*ENGINES, ENGINE_BATCHED]}: {engine!r}",
        )
        if engine == ENGINE_HF_GENERATE:
            values = _batch_sizes(rate, f"{where}.rate", engine)
        elif engine == ENGINE_BATCHED:
            _require(
                _has_batched_ar_decoder(str(raw["model"])),
                f"{where}.rate",
                f"engine {ENGINE_BATCHED} on rate kind {AR_KIND} needs a model with a batched AR "
                f"decoder (the Nemotron AR key); {raw['model']!r} has none",
            )
            batches = _batch_sizes(rate, f"{where}.rate", engine)
            values = (1.0,)  # one cell per batch size and seed; the rate has no values
        else:
            _require("batch" not in rate, f"{where}.rate", "batch needs engine hf-generate")
            values = (1.0,)  # one cell per seed; the rate has no values
    elif kind in TAU_KINDS:
        taus = rate.get("tau")
        ok = (
            isinstance(taus, list)
            and taus
            and all(isinstance(t, int | float) and not isinstance(t, bool) for t in taus)
        )
        _require(bool(ok), f"{where}.rate", f"tau must be a non-empty list of numbers: {taus!r}")
        values = tuple(float(t) for t in taus)
    elif kind == TOPK_KIND:
        values = _int_list(rate.get("k"), f"{where}.rate.k")
        _require(all(v >= 1 for v in values), f"{where}.rate", f"k must be >= 1: {list(values)}")
    else:
        values = _int_list(rate.get("values"), f"{where}.rate.values")
        for v in values:
            _require(
                v >= 1 and max_new % v == 0,
                f"{where}.rate",
                f"steps_fraction {v} must be >= 1 and divide max_new_tokens {max_new}",
            )
    batching = _batching(rate, f"{where}.rate", engine)
    sampling = raw.get("sampling") or {}
    _check_keys(sampling, SAMPLING_KEYS, f"{where}.sampling")
    limit = raw.get("limit")
    _require(
        limit is None or (type(limit) is int and limit >= 1),
        where,
        f"limit must be an integer >= 1, got {limit!r}",
    )
    tag = raw.get("tag")
    _require(
        tag is None or (isinstance(tag, str) and tag.isascii() and tag.replace("-", "").isalnum()),
        where,
        f"tag must be ascii letters, digits and dashes, got {tag!r}",
    )
    # The scorer reads `noeos` in the tag as "suppression off": a user tag must not fake it, or
    # a suppressed cell would pair with an unsuppressed reference.
    _require(
        tag is None or (tag != NO_EOS_SLUG and not tag.startswith(f"{NO_EOS_SLUG}-")),
        where,
        f"tag must not be {NO_EOS_SLUG!r} or start with '{NO_EOS_SLUG}-' (reserved: the slug "
        f"marker of eos_suppress: false), got {tag!r}",
    )
    # `<rate>-b<B>` is the slug of engine batched: a threshold/topk/AR cell's tag must not fake
    # it (AR: `ar-b<B>`)
    # (an AR cell reserves it only for a model with a batched AR decoder: on any other model, e.g.
    # Qwen, `b16` was a valid tag and stays one)
    reserves_b = kind in BATCHED_KINDS or (
        kind == AR_KIND and _has_batched_ar_decoder(str(raw["model"]))
    )
    _require(
        tag is None or not reserves_b or re.match(r"b\d+($|-)", tag) is None,
        where,
        "tag must not start with 'b<digits>' on a threshold, topk or (Nemotron) autoregressive "
        f"cell (reserved: the batch marker of engine batched), got {tag!r}",
    )
    # `ar-gen-b<B>` is the slug of engine hf-generate: a loop cell's tag must not fake it
    _require(
        tag is None or kind != AR_KIND or re.match(r"gen-b\d+($|-)", tag) is None,
        where,
        f"tag must not start with 'gen-b<digits>' on an AR cell (reserved), got {tag!r}",
    )
    # `<rate>-b<B>-lb` is the slug of `batching: length-bucketed`: a padded batched cell's tag
    # must not fake it (the scorer would read the same tag, `b<B>-lb`, and pair the two). Only on
    # a profile that allows length bucketing (Nemotron): a Fast-dLLM v2 `lb` tag stays valid.
    _require(
        tag is None
        or engine != ENGINE_BATCHED
        or not _allows_length_bucketing(str(raw["model"]))
        or (tag != LENGTH_BUCKETED_SLUG and not tag.startswith(f"{LENGTH_BUCKETED_SLUG}-")),
        where,
        f"tag must not be {LENGTH_BUCKETED_SLUG!r} or start with '{LENGTH_BUCKETED_SLUG}-' on an "
        f"engine {ENGINE_BATCHED} cell (reserved: the slug marker of batching: length-bucketed), "
        f"got {tag!r}",
    )
    grouping = raw.get("grouping", CO_REVEAL)
    _require(
        grouping in GROUPINGS,
        where,
        f"grouping must be one of {list(GROUPINGS)}, got {grouping!r}",
    )
    _require(
        grouping == CO_REVEAL or kind == TOPK_KIND,
        where,
        f"grouping {grouping} only applies to rate kind {TOPK_KIND} (count rule top-k)",
    )
    # `k<k>-g<arm>` is the slug of a grouping arm: a topk cell's tag must not fake it
    markers = "|".join(GROUPING_SLUGS.values())
    _require(
        tag is None or kind != TOPK_KIND or re.match(rf"({markers})($|-)", tag) is None,
        where,
        f"tag must not start with a grouping marker ({markers}) on a topk cell (reserved: the "
        f"slug marker of the grouping key), got {tag!r}",
    )
    block = raw.get("block_size")
    _require(block is None or type(block) is int, where, f"block_size must be an int: {block!r}")
    pairs_with = raw.get("pairs_with")
    _require(
        pairs_with is None or (isinstance(pairs_with, str) and bool(pairs_with)),
        where,
        f"pairs_with must be a model key, got {pairs_with!r}",
    )
    _require(
        pairs_with is None or kind == AR_KIND,
        where,
        "pairs_with only applies to rate kind autoregressive",
    )
    derive_from = raw.get("derive_from")
    _require(
        derive_from is None or (kind == AR_KIND and engine == ENGINE_HF_GENERATE),
        where,
        "derive_from only applies to rate kind autoregressive with engine hf-generate",
    )
    _require(
        derive_from is None or (isinstance(derive_from, str) and derive_from != pairs_with),
        where,
        f"derive_from must name another pair of the model, got {derive_from!r}",
    )
    _require(
        derive_from is None or tag is not None,
        where,
        "a derive_from group needs a `tag` (it shares model and slug with its source)",
    )
    eos_suppress = raw.get("eos_suppress")
    _require(
        "eos_suppress" not in raw or type(eos_suppress) is bool,
        where,
        f"eos_suppress must be true or false, got {eos_suppress!r}",
    )
    conf_scale = raw.get("conf_scale")
    _require(
        "conf_scale" not in raw
        or (
            isinstance(conf_scale, int | float)
            and not isinstance(conf_scale, bool)
            and math.isfinite(conf_scale)
            and conf_scale > 0
        ),
        where,
        f"conf_scale must be a finite number > 0, got {conf_scale!r}",
    )
    seeds = _int_list(raw["seeds"], f"{where}.seeds") if "seeds" in raw else None
    _require(
        kind != AR_KIND or len(seeds or default_seeds) == 1,
        where,
        "an autoregressive group needs exactly one seed (greedy decoding ignores the seed), "
        f"got {list(seeds or default_seeds)}",
    )
    return CellGroup(
        model=str(raw["model"]),
        rate_kind=kind,
        rate_values=values,
        block_size=block,
        sampling=dict(sampling),
        seeds=seeds,
        limit=limit,
        tag=tag,
        pairs_with=None if pairs_with is None else str(pairs_with),
        eos_suppress=eos_suppress,
        engine=engine if kind == AR_KIND or batches else ENGINE_LOOP,
        derive_from=None if derive_from is None else str(derive_from),
        batches=batches,
        grouping=grouping,
        batching=batching,
        conf_scale=None if conf_scale is None else float(conf_scale),
    )


def resolve_path(path: str | Path) -> Path:
    """A path a spec names: absolute as is, relative to the repo root otherwise."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_spec(path: str | Path) -> ExperimentSpec:
    """Read and structurally check a spec, and read its dataset. Config validity (per model) is
    checked by `plan`."""
    path = Path(path)
    data = path.read_bytes()
    raw = yaml.safe_load(data.decode("utf-8"))
    where = str(path)
    _check_keys(raw, TOP_KEYS, where)
    missing = REQUIRED_TOP_KEYS - set(raw)
    _require(not missing, where, f"missing keys {sorted(missing)}")
    name = raw["name"]
    _require(isinstance(name, str) and bool(name), where, "name must be a non-empty string")
    # The name is a path under results/ and the start of every run id: same rule as a run id.
    _require(
        RUN_ID_PATTERN.fullmatch(name) is not None and ".." not in name,
        where,
        "name must be a run-id-safe string (letters, digits, . _ -; starts with a letter or "
        f"digit; no '..'), got {name!r}",
    )
    max_new = raw["max_new_tokens"]
    _require(type(max_new) is int and max_new >= 1, where, "max_new_tokens must be an int >= 1")
    cells = raw["cells"]
    _require(isinstance(cells, list) and bool(cells), where, "cells must be a non-empty list")
    seeds = _int_list(raw["seeds"], f"{where}: seeds")
    dataset_path = resolve_path(raw["dataset"])
    items, dataset_sha = read_dataset(dataset_path)
    langs = _langs(raw.get("langs", None), "langs" in raw, items, f"{where}: langs")
    if langs is not None:
        items = [item for item in items if item.lang in langs]
    return ExperimentSpec(
        name=name,
        path=path,
        spec_sha=hashlib.sha256(data).hexdigest(),
        dataset_path=dataset_path,
        dataset_name=dataset_path.stem,
        items=tuple(sorted(items, key=lambda i: i.id)),
        dataset_sha=dataset_sha,
        max_new_tokens=max_new,
        seeds=seeds,
        dtype=str(raw.get("dtype", "auto")),
        groups=tuple(_parse_group(c, i, max_new, seeds) for i, c in enumerate(cells)),
        description=None if raw.get("description") is None else str(raw["description"]),
        langs=langs,
    )


def _langs(
    value: Any, present: bool, items: Sequence[DatasetItem], where: str
) -> tuple[str, ...] | None:
    """The `langs` key: None when absent; else a non-empty list of distinct strings, each the
    `lang` of at least one dataset item."""
    if not present:
        return None
    ok = (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(v, str) and bool(v) for v in value)
    )
    _require(ok, where, f"expected a non-empty list of language codes, got {value!r}")
    dupes = sorted({v for v in value if value.count(v) > 1})
    _require(not dupes, where, f"duplicate language codes {dupes}")
    known = {item.lang for item in items}
    unknown = [v for v in value if v not in known]
    _require(
        not unknown,
        where,
        f"language codes {unknown} are not in the dataset (its languages: {sorted(known)})",
    )
    return tuple(value)


def select_items(items: Sequence[DatasetItem], limit: int | None) -> tuple[DatasetItem, ...]:
    """The items a `limit: N` keeps: round-robin over the items' first tag (tags sorted; an item
    without tags is in the group ""), taking the items of each tag in id order, until N items.
    Deterministic, returned in id order, and the subset of N is contained in the subset of N + 1,
    so raising a limit resumes the same run. With no limit, or a limit above the item count, all
    items. [Rationale: the dataset's tags are its topics, so a small limit still covers them.]"""
    ordered = tuple(sorted(items, key=lambda i: i.id))
    if limit is None or limit >= len(ordered):
        return ordered
    by_tag: dict[str, list[DatasetItem]] = {}
    for item in ordered:
        by_tag.setdefault(item.tags[0] if item.tags else "", []).append(item)
    queues = [by_tag[tag] for tag in sorted(by_tag)]
    chosen: list[DatasetItem] = []
    depth = 0
    while len(chosen) < limit:
        for queue in queues:
            if depth < len(queue) and len(chosen) < limit:
                chosen.append(queue[depth])
        depth += 1
    return tuple(sorted(chosen, key=lambda i: i.id))


def dataset_chat(spec: ExperimentSpec) -> bool:
    """The chat flag of the dataset's items (`plan` reports a mixed dataset as a problem)."""
    return spec.items[0].chat


def _slug(group: CellGroup, value: float, max_new: int, batch: int | None = None) -> str:
    if group.rate_kind == AR_KIND and group.engine == ENGINE_HF_GENERATE:
        slug = f"{AR_GEN_SLUG}-b{int(value)}"
    elif group.rate_kind == AR_KIND:
        slug = AR_SLUG
    elif group.rate_kind == "threshold":
        slug = f"tau{float(value)}"
    elif group.rate_kind == PREFIX_KIND:
        slug = f"ptau{float(value)}"
    elif group.rate_kind == TOPK_KIND:
        slug = f"k{int(value)}"
        if group.grouping != CO_REVEAL:
            slug = f"{slug}-{GROUPING_SLUGS[group.grouping]}"
    else:
        slug = f"steps{max_new // int(value)}"
    if batch is not None:  # engine batched
        slug = f"{slug}-b{batch}"
        if group.batching != BATCHING_PADDED:
            slug = f"{slug}-{LENGTH_BUCKETED_SLUG}"
    if group.conf_scale is not None:
        slug = f"{slug}-{CONF_SCALE_SLUG}{group.conf_scale}"
    if group.eos_suppress is False:
        slug = f"{slug}-{NO_EOS_SLUG}"
    return f"{slug}-{group.tag}" if group.tag else slug


def _config(
    spec: ExperimentSpec, group: CellGroup, value: float, batch: int | None = None
) -> RunConfig:
    rate: dict[str, Any]
    if group.rate_kind == AR_KIND:
        # k stays None: `resolve_defaults` sets topk with k=1 (and the sole pair when unnamed)
        rate = {"planner": "topk", "pairs_with": group.pairs_with}
        if group.engine == ENGINE_HF_GENERATE:
            rate.update(engine=group.engine, batch_size=int(value), derive_from=group.derive_from)
    elif group.rate_kind in TAU_KINDS:
        rate = {"planner": group.rate_kind, "tau": float(value)}
    elif group.rate_kind == TOPK_KIND:
        rate = {"planner": "topk", "k": int(value), "grouping": group.grouping}
    else:
        rate = {"planner": "topk", "steps": spec.max_new_tokens // int(value)}
    if batch is not None:
        rate.update(engine=ENGINE_BATCHED, batch_size=batch, batching=group.batching)
    return RunConfig(
        model=group.model,
        **rate,
        block_size=group.block_size,
        max_new_tokens=spec.max_new_tokens,
        chat=dataset_chat(spec),
        seed=0,
        dtype=spec.dtype,
        **group.sampling,
        # absent and `true` are the RunConfig default (the same cell); `plan` rejects the key on a
        # model whose profile has no suppression
        no_eos_suppress=group.eos_suppress is False,
        conf_scale=group.conf_scale,
    )


# RunConfig fields added after `cell_id` was first computed. They are left out of the hash while
# they hold their default, so the ids of earlier cells (results/h001-smoke) do not change. Every
# earlier field stays in the hash even at its default, as it was.
OMIT_WHEN_DEFAULT = (
    "pairs_with",
    "engine",
    "batch_size",
    "derive_from",
    "grouping",
    "batching",
    "conf_scale",
)


def _ar_pair_payload(model: str, pairs_with: str | None) -> dict[str, Any] | None:
    """What the registry fixes for an AR cell through its pair (stop set, prompt source, the
    paired dLLM and its revision), so changing any of it changes the id. None for a dLLM."""
    registry = load_registry()
    entry = registry.get(model)
    if entry is None or entry.get("paradigm") != "autoregressive" or pairs_with is None:
        return None
    pair = ar_pair(entry, pairs_with)
    return {
        "stop_ids": list(pair.stop_ids),
        "prompt": pair.prompt,
        "dllm": pair.dllm,
        "dllm_revision": registry.get(pair.dllm, {}).get("revision"),
    }


def make_cell_id(
    dataset_sha: str,
    model: str,
    revision: str | None,
    cfg: RunConfig,
    *,
    limit: int | None = None,
    langs: Sequence[str] | None = None,
) -> str:
    """`limit` (the cell-level one) enters the hash only when `batch_size > 1`: the batches, and
    so possibly the outputs, depend on the item set; at batch 1 raising it resumes the cell.
    `langs` (the spec key) enters it, sorted, whenever it is present: it changes the item set, the
    manifest's recorded prompt ids and the batches, so a run started with another language set is
    another cell; absent, the payload and every earlier id are unchanged. An adapter key
    (registry `adapter_of`) adds `adapter_fingerprint` and `adapter_scope` from its registry
    `adapter` block, so new adapter weights or config under the same key make a new cell; other
    models' payloads (and ids) are unchanged."""
    resolved = asdict(resolve_defaults(cfg))
    seed = resolved.pop("seed")
    defaults = {f.name: f.default for f in fields(RunConfig)}
    for name in OMIT_WHEN_DEFAULT:
        if resolved[name] == defaults[name]:
            del resolved[name]
    payload = {
        "dataset_sha256": dataset_sha,
        "model": model,
        "revision": revision,
        "config": resolved,
        "seed": seed,
    }
    pair = _ar_pair_payload(model, resolved.get("pairs_with"))
    if pair is not None:  # AR only: dLLM payloads (and ids) are unchanged
        payload["pair"] = pair
    if resolved.get("batch_size", 1) > 1:
        payload["limit"] = limit
    if langs is not None:
        payload["langs"] = sorted(langs)
    adapter = (load_registry().get(model) or {}).get("adapter")
    if adapter:
        payload["adapter_fingerprint"] = adapter["fingerprint"]
        payload["adapter_scope"] = adapter["scope"]
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:CELL_ID_LEN]


def _values(group: CellGroup) -> list[tuple[float, int | None]]:
    """(rate value, batch size of engine batched or None), rate value first."""
    if not group.batches:
        return [(value, None) for value in group.rate_values]
    return [(value, batch) for value in group.rate_values for batch in group.batches]


def expand(spec: ExperimentSpec) -> list[Cell]:
    """Every cell of the spec, in spec order (group, then rate value, then batch size of engine
    batched, then seed)."""
    registry = load_registry()
    cells = []
    for group in spec.groups:
        revision = registry.get(group.model, {}).get("revision")
        for value, batch in _values(group):
            cfg = _config(spec, group, value, batch)
            slug = _slug(group, value, spec.max_new_tokens, batch)
            for seed in group.seeds or spec.seeds:
                cells.append(
                    Cell(
                        model=group.model,
                        config=cfg,
                        seed=seed,
                        cell_id=make_cell_id(
                            spec.dataset_sha,
                            group.model,
                            revision,
                            replace(cfg, seed=seed),
                            limit=group.limit,
                            langs=spec.langs,
                        ),
                        run_id=f"{spec.name}-{group.model}-{slug}-s{seed}",
                        slug=slug,
                        limit=group.limit,
                        rate_kind=group.rate_kind,
                        eos_suppress=group.eos_suppress,
                    )
                )
    return cells
