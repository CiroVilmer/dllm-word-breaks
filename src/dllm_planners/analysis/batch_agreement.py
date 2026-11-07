"""Batch-vs-batch-1 agreement (check d of the batched worker spec): are the generated tokens of a
decode at batch size B > 1 the same as those of the same decoder at B = 1, item by item?

The comparison is input-agnostic: `agreement` takes two mappings item id -> generated ids. The
same decoder must sit on both sides: the batched loop (`decoding/batch_loop.decode_batch`) at
B > 1 against the batched loop at B = 1 (never against `decode()`), or HF generate at B > 1
against HF generate at B = 1. `compare` refuses a dLLM side against an AR side, and two different
model keys when both sides record one; it does not refuse other setting differences
(max_new_tokens, tau, finished_rows, ...), it echoes them (`settings`) so a mismatch is visible.

Inputs (`load_source`):
- a timing file of `scripts/speed_dllm.py` (`"scope": "dllm-batched"`) or `scripts/speed_ar.py`
  (`"scope": "ar-only"`): `per_batch[].ids` zipped with `per_batch[].output_ids`, which are the
  generated ids only, already cut after the first stop id (inclusive). Repeat 0 is used; an item
  whose outputs differ between repeats is listed in `repeat_mismatch`, not hidden. Memory-check
  files (no `per_batch`) and OOM files (empty `per_batch`) are refused.
- a run directory (`runs/<run_id>/`, manifest.json plus samples/<id>/result.json): result.json
  `output_ids` are the generated ids only (`trace/sample.build_result` writes
  `output_ids[prompt_len:]`; the prompt is in `prompt_ids`), so nothing is stripped. The
  realized batch size is the longest recorded canonical batch (`regime.engine.batches`) holding
  a sample of the run; a run without `regime.engine` is the loop engine, one sample per decode
  call, so 1.

`first_diff_token[id]` is the index into the generated tokens of the first differing token, None
when identical; when one output is a prefix of the other it is the index of the first missing
token (the shorter length; `ar_gate.first_divergence`). `median_first_diff` is the median over
the differing items (a float when the count is even), None when every item is identical.
`first_diff_fwd[id]` (only when the OTHER side is a run directory of the batched engine, whose
`reveal_fwd` is the batch forward index): the `reveal_fwd` of the first differing token on the
OTHER side; None when identical or when the other output is the shorter one (it has no token
there). Otherwise `first_diff_fwd` is None.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dllm_planners.analysis.ar_gate import first_divergence
from dllm_planners.trace.io import read_manifest, read_result

SPEED_SCOPES = {"dllm-batched": "dllm", "ar-only": "ar"}
# timing-file keys echoed in the report so a setting mismatch between the two sides is visible
SPEED_SETTINGS = (
    "max_new_tokens",
    "selection",
    "tau",
    "finished_rows",
    "block_cache",
    "small_block",
    "stop_ids",
    "dtype",
    "revision",
    "fixed_length",
)


def agreement(
    reference: Mapping[str, Sequence[int]],
    other: Mapping[str, Sequence[int]],
    *,
    other_reveal_fwd: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Token-identity agreement of two outputs mappings (item id -> generated ids) over the same
    item set. Refuses different item sets (ValueError naming the ids) and empty inputs."""
    only_ref = sorted(set(reference) - set(other))
    only_other = sorted(set(other) - set(reference))
    if only_ref or only_other:
        raise ValueError(
            f"the two sides hold different items: only in reference: {only_ref}, "
            f"only in other: {only_other}"
        )
    if not reference:
        raise ValueError("no item to compare")
    items = sorted(reference)
    first = {i: first_divergence(list(reference[i]), list(other[i])) for i in items}
    diffs = [j for j in first.values() if j is not None]
    n = len(items)
    out: dict[str, Any] = {
        "n_items": n,
        "n_identical": n - len(diffs),
        "share_identical": (n - len(diffs)) / n,
        "first_diff_token": first,
        "median_first_diff": statistics.median(diffs) if diffs else None,
        "first_diff_fwd": None,
    }
    if other_reveal_fwd is not None:
        fwd: dict[str, int | None] = {}
        for i in items:
            j, fwds = first[i], other_reveal_fwd[i]
            fwd[i] = fwds[j] if j is not None and j < len(fwds) else None
        out["first_diff_fwd"] = fwd
    return out


@dataclass(frozen=True)
class Source:
    path: str
    kind: str  # "speed-json" or "run-dir"
    scope: str | None  # the timing file's scope; None for a run directory
    family: str  # "dllm" or "ar"
    label: str  # human-readable kind, for errors
    model: str | None
    batch: int | None  # realized batch size
    batch_requested: int | None
    outputs: dict[str, list[int]]
    reveal_fwd: dict[str, list[int]] | None = None  # batched run directories only
    repeat_mismatch: list[str] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "kind": self.kind,
            "scope": self.scope,
            "family": self.family,
            "model": self.model,
            "batch": self.batch,
            "batch_requested": self.batch_requested,
            "repeat_mismatch": list(self.repeat_mismatch),
            "settings": dict(self.settings),
        }


def load_source(path: Path | str) -> Source:
    """A run directory (has manifest.json) or a speed timing JSON file."""
    path = Path(path)
    if path.is_dir():
        if not (path / "manifest.json").is_file():
            raise ValueError(f"{path}: a directory without manifest.json is not a run directory")
        return _load_run_dir(path)
    if not path.is_file():
        raise ValueError(f"{path}: no such file or run directory")
    return _load_speed_json(path)


def _load_speed_json(path: Path) -> Source:
    data = json.loads(path.read_text(encoding="utf-8"))
    scope = data.get("scope")
    if scope not in SPEED_SCOPES:
        raise ValueError(
            f"{path}: scope {scope!r} is not a speed timing scope {sorted(SPEED_SCOPES)}"
        )
    if "per_batch" not in data:
        raise ValueError(f"{path}: a memory-check file (no per_batch outputs); nothing to compare")
    if not data["per_batch"] or data.get("oom_at_batch") is not None:
        raise ValueError(
            f"{path}: an OOM file (oom_at_batch {data.get('oom_at_batch')}); no outputs"
        )
    by_repeat: dict[int, dict[str, list[int]]] = {}
    for entry in data["per_batch"]:
        seen = by_repeat.setdefault(entry["repeat"], {})
        for item, ids in zip(entry["ids"], entry["output_ids"], strict=True):
            if item in seen:
                raise ValueError(f"{path}: item {item!r} appears twice in repeat {entry['repeat']}")
            seen[item] = list(ids)
    if 0 not in by_repeat:
        raise ValueError(f"{path}: no repeat 0")
    outputs = by_repeat[0]
    mismatch = set()
    for rep, seen in by_repeat.items():
        if set(seen) != set(outputs):
            raise ValueError(f"{path}: repeat {rep} holds other items than repeat 0")
        mismatch.update(i for i in outputs if seen[i] != outputs[i])
    return Source(
        path=str(path),
        kind="speed-json",
        scope=scope,
        family=SPEED_SCOPES[scope],
        label=scope,
        model=data.get("model"),
        batch=data.get("batch"),
        batch_requested=data.get("batch_requested"),
        outputs=outputs,
        repeat_mismatch=sorted(mismatch),
        settings={k: data[k] for k in SPEED_SETTINGS if k in data},
    )


def _load_run_dir(path: Path) -> Source:
    manifest = read_manifest(path)
    model = manifest.get("model") or {}
    engine = (manifest.get("regime") or {}).get("engine") or {}
    name = engine.get("name", "loop")
    batched = name == "batched"
    outputs: dict[str, list[int]] = {}
    fwds: dict[str, list[int]] = {}
    sizes = []
    for result_path in sorted((path / "samples").glob("*/result.json")):
        result = read_result(result_path.parent)
        item, ids, tokens = result["sample_id"], list(result["output_ids"]), result["tokens"]
        if [t["id"] for t in tokens] != ids:
            raise ValueError(f"{result_path}: token rows do not match output_ids")
        outputs[item] = ids
        fwds[item] = [t["reveal_fwd"] for t in tokens]
        stats = (result.get("totals") or {}).get("batch")
        if batched and stats is None:
            raise ValueError(f"{result_path}: a batched run sample without totals.batch")
        if stats is not None:
            sizes.append(stats["batch_size"])
    if not outputs:
        raise ValueError(f"{path}: no sample in the run directory")
    if "batches" in engine:
        held = [len(b) for b in engine["batches"] if set(b) & set(outputs)]
        batch = max(held) if held else None
    elif not engine:
        batch = 1  # loop engine: decode() takes one sample per call
    else:
        batch = max(sizes) if sizes else None
    paradigm = model.get("paradigm")
    family = "ar" if paradigm == "autoregressive" or name == "hf-generate" else "dllm"
    settings = {k: v for k, v in engine.items() if k != "batches"}
    if not engine:
        settings = {"name": "loop"}
    return Source(
        path=str(path),
        kind="run-dir",
        scope=None,
        family=family,
        label=f"a run directory of a {paradigm} model (engine {name})",
        model=model.get("key"),
        batch=batch,
        batch_requested=engine.get("batch_size", 1 if not engine else None),
        outputs=outputs,
        reveal_fwd=fwds if batched else None,
        settings=settings,
    )


def compare(reference: Source, other: Source) -> dict[str, Any]:
    """The full report: both sides' provenance plus `agreement` of their outputs."""
    if reference.family != other.family:
        raise ValueError(
            "refusing to compare different kinds of model: reference is "
            f"{reference.label}, other is {other.label}"
        )
    if reference.model and other.model and reference.model != other.model:
        raise ValueError(
            f"refusing to compare different models: reference {reference.model!r}, "
            f"other {other.model!r}"
        )
    result = agreement(reference.outputs, other.outputs, other_reveal_fwd=other.reveal_fwd)
    return {
        "reference": reference.describe(),
        "other": other.describe(),
        **result,
        "first_diff_fwd_side": "other" if other.reveal_fwd is not None else None,
        "definitions": {
            "first_diff_token": "index into the generated tokens of the first differing token; "
            "None if identical; a pure length difference gives the index of the first missing "
            "token",
            "median_first_diff": "median of first_diff_token over the differing items; None if "
            "none differ",
            "first_diff_fwd": "reveal_fwd (batch forward index) of the first differing token on "
            "the OTHER side, only when it is a batched run directory; None per item when "
            "identical or the other output is the shorter one",
            "output_ids": "generated ids only (no prompt), cut after the first stop id",
            "repeat_mismatch": "timing-file items whose outputs differ between repeats; repeat 0 "
            "is the one compared",
        },
    }
