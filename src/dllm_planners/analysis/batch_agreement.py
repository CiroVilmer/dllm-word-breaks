"""Batch-vs-batch-1 agreement (check d of the batched worker spec): are the generated tokens of a
decode at batch size B > 1 the same as those of the same decoder at B = 1, item by item?

The comparison is input-agnostic: `agreement` takes two mappings item id -> generated ids. The
same decoder must sit on both sides: the batched loop (`decoding/batch_loop.decode_batch`) at
B > 1 against the batched loop at B = 1 (never against `decode()`), or HF generate at B > 1
against HF generate at B = 1. `compare` accepts only these two same-decoder pairs: {a
`dllm-batched` timing file or a `batched` run directory} with each other, and {an `ar-only` timing
file or an `hf-generate` run directory} with each other. It refuses a loop-engine run directory
(`decode()` or the AR trace loop), a dLLM side against an AR side, two different model keys, and
any token-determining setting that both sides record with different values
(`compared_settings`: max_new_tokens, dtype, revision, stop_ids, block_cache, small_block,
fixed_length, planner, adapter (the manifest's `model.adapter` fingerprint and scope; none for a
run without an adapter and for every timing file), and for dLLM sides conf_scale: a run
directory's `regime.conf_scale`, the D2 confidence scale of the Nemotron batched decoder, 1.0 when
the manifest has none; a timing file is always at 1.0, the speed scripts never scale). The
planner is the count rule with its params plus the grouping rule with its params (`co-reveal` when
a side records none; E3b arms never compare with co-reveal).
The planner of a timing file is its vectorized `selection: threshold` with `tau`, mapped to count
rule `threshold` with that tau and grouping `co-reveal`; that equivalence with the planner
path of a run directory is tested on the CPU stub (Task 4) and unmeasured on GPU, and the report
says so in `notes`. `finished_rows` is not a compared setting, because at B = 1 keep and drop
give the same tokens (measured on the CPU stub, with and without the block cache, in
`tests/integration/test_batch_loop_planner.py`; unmeasured on GPU). That holds only when one
side is at B = 1: at B > 1 with the block cache, drop changes which rows get a full or partial
forward (`batch_loop.py` docstring), so tokens can differ between keep and drop. `compare`
therefore refuses two sides that record different `finished_rows` unless the reference
side is the B = 1 side (the other may be any B; an unknown reference batch is refused).

Keep-vs-drop mode (`keep_vs_drop`, CLI `--keep-vs-drop`; Ciro's ruling 2026-11-07: the smoke
keeps the official `drop` and reports how many items keep the same tokens). It is a separate
comparison, labelled `comparison: "keep-vs-drop"` in the report and never presented as check d:
the reference is a `finished_rows: keep` side and the other a `drop` side, both dLLM batched (a
`dllm-batched` timing file or a `batched` run directory; AR sides, HF generate and loop-engine
runs are refused), at the SAME realized batch size (`reference_batch`, `other_batch` are in the
report), with the same model and every compared setting equal; both sides must record
`finished_rows`. The fields of the agreement are the same as in check d (n_items, n_identical,
share_identical, first_diff_token, median_first_diff). Reading it: with the sub-block cache, drop
can change which rows get a full or partial forward, so the tokens can differ between keep and
drop at B > 1 (measured on the CPU stub, `tests/integration/test_batch_loop_planner.py`); how
often that happens on real weights is what this mode reports, not something assumed.

Replicate mode (`replicate`, CLI `--replicate`): token identity of two runs of the SAME decoder,
settings, items and realized batch size, made at different times, on different VMs or under
different experiment/spec names and git SHAs (e.g. the checkpoint 4 rerun of PARD against the
checkpoint 3 run). It is labelled `comparison: "replicate"` in the report and never presented as
check d (nothing here varies the batch size). The agreement fields are those of check d. Both
sides are dLLM batched or both HF generate; it refuses different realized batch sizes, model
keys or revisions, any other differing token-determining setting, different `finished_rows`
(both sides must record the same value, or none) and, unless `intersect` is given (same meaning
as in check d), different item sets. Experiment names and git SHAs are not compared; each side's
provenance is in the report as in check d. A difference here is run-to-run nondeterminism (or a
code or environment change), not an effect of batching; the mode does not tell which.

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
  call, so 1 (loaded, but `compare` refuses it). A result.json without `tokens`, or a token row
  without `id` / `reveal_fwd`, is refused (ValueError naming the file).

`first_diff_token[id]` is the index into the generated tokens of the first differing token, None
when identical; when one output is a prefix of the other it is the index of the first missing
token (the shorter length; `ar_gate.first_divergence`). `median_first_diff` is the median over
the differing items (a float when the count is even), None when every item is identical.
`first_diff_fwd[id]` (only when the OTHER side is a run directory of the batched engine, whose
`reveal_fwd` is the batch forward index): the `reveal_fwd` of the first differing token on the
OTHER side; None when identical or when the other output is the shorter one (it has no token
there). Otherwise `first_diff_fwd` is None.

Block of the first difference (`first_diff_block`, `first_diff_sub_block`; item id -> int, None
when the item is identical or no side records its prompt length): with `p = prompt_len +
first_diff_token` the absolute position, block = `p // 32` and sub-block = `(p % 32) // 8`
(Fast-dLLM v2 block 32, sub-block 8; the geometry is taken from the spec, not read from the
run; None for AR sides, which have no blocks). `prompt_len` is the timing file's
`per_batch[].prompt_lens` (one int per row, in the order of `ids`) or the length of a run
directory's `prompt_ids`; the reference side wins when both have it. When a pure length
difference makes `first_diff_token` the first missing token, the block is that of the first
missing position. This only reads stored outputs; the timed loop is untouched.

Shared items (`intersect`, CLI `--intersect`): by default the two sides must hold the same
items (strict, the refusal names the ids). With `intersect=True` the comparison runs on the
items both sides hold and the report lists the others, sorted, in `excluded_reference` and
`excluded_other` (both always present, empty in strict mode); an empty intersection is refused.
It is never applied silently.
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

# Fast-dLLM v2 geometry (spec values) for the block of the first difference
BLOCK_SIZE = 32
SUB_BLOCK_SIZE = 8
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
DECODERS = {"batched": "batched-loop", "hf-generate": "hf-generate"}
# the grouping rule of a side that records none: a timing file (the vectorized threshold rule) or
# a manifest without `planner.grouping`
CO_REVEAL = {"rule": "co-reveal", "params": {}}
SPEED_DECODERS = {"dllm-batched": "batched-loop", "ar-only": "hf-generate"}
EQUIVALENCE_NOTE = (
    "the timing file's vectorized selection 'threshold' (tau) is taken as the same decoder as "
    "the run directory's planner path with count rule 'threshold' and the same tau; this "
    "equivalence is tested on the CPU stub (Task 4) and unmeasured on GPU"
)


def _dtype(value: Any) -> str | None:
    return None if value is None else str(value).removeprefix("torch.")


def _stop_ids(value: Any) -> list[int] | None:
    return None if value is None else sorted(int(i) for i in value)


# `regime.conf_scale` of a run without one (`runs/profiles.nemotron_regime` writes it only when set)
DEFAULT_CONF_SCALE = 1.0


def adapter_identity(adapter: Mapping[str, Any] | None) -> dict[str, Any]:
    """A LoRA adapter's token-determining identity: the manifest's `model.adapter` fingerprint and
    scope. A run without an adapter (and every timing file: the speed scripts load none) is the
    canonical `{fingerprint: None, scope: None}`, a non-None value so that both sides always carry
    the key (a key on one side only would drop out of the shared keys and pass unchecked)."""
    adapter = adapter or {}
    return {"fingerprint": adapter.get("fingerprint"), "scope": adapter.get("scope")}


def _drop_none(values: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in values.items() if v is not None}


def agreement(
    reference: Mapping[str, Sequence[int]],
    other: Mapping[str, Sequence[int]],
    *,
    other_reveal_fwd: Mapping[str, Sequence[int]] | None = None,
    prompt_lens: Mapping[str, int] | None = None,
    intersect: bool = False,
) -> dict[str, Any]:
    """Token-identity agreement of two outputs mappings (item id -> generated ids). Strict by
    default: different item sets are refused (ValueError naming the ids), as are empty inputs.
    With `intersect=True` only the shared items are compared and the rest are listed in
    `excluded_reference` / `excluded_other`; an empty intersection is refused.
    `prompt_lens` (item id -> prompt length) gives the block and sub-block of the first
    difference (module docstring)."""
    only_ref = sorted(set(reference) - set(other))
    only_other = sorted(set(other) - set(reference))
    if (only_ref or only_other) and not intersect:
        raise ValueError(
            f"the two sides hold different items: only in reference: {only_ref}, "
            f"only in other: {only_other}"
        )
    items = sorted(set(reference) & set(other))
    if not items:
        raise ValueError("no item to compare")
    first = {i: first_divergence(list(reference[i]), list(other[i])) for i in items}
    diffs = [j for j in first.values() if j is not None]
    n = len(items)
    block: dict[str, int | None] = {}
    sub_block: dict[str, int | None] = {}
    for i in items:
        j = first[i]
        if j is None or prompt_lens is None or i not in prompt_lens:
            block[i] = sub_block[i] = None
        else:
            p = prompt_lens[i] + j
            block[i], sub_block[i] = p // BLOCK_SIZE, (p % BLOCK_SIZE) // SUB_BLOCK_SIZE
    out: dict[str, Any] = {
        "intersect": intersect,
        "excluded_reference": only_ref,
        "excluded_other": only_other,
        "n_items": n,
        "n_identical": n - len(diffs),
        "share_identical": (n - len(diffs)) / n,
        "first_diff_token": first,
        "first_diff_block": block,
        "first_diff_sub_block": sub_block,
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
    decoder: str  # "batched-loop", "hf-generate" or an engine name compare refuses ("loop")
    model: str | None
    batch: int | None  # realized batch size
    batch_requested: int | None
    outputs: dict[str, list[int]]
    reveal_fwd: dict[str, list[int]] | None = None  # batched run directories only
    prompt_lens: dict[str, int] | None = None  # item id -> prompt length, when recorded
    repeat_mismatch: list[str] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)
    compared: dict[str, Any] = field(default_factory=dict)  # token-determining, canonical form

    def describe(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "kind": self.kind,
            "scope": self.scope,
            "family": self.family,
            "decoder": self.decoder,
            "model": self.model,
            "batch": self.batch,
            "batch_requested": self.batch_requested,
            "repeat_mismatch": list(self.repeat_mismatch),
            "settings": dict(self.settings),
            "compared_settings": dict(self.compared),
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
    lens: dict[str, int] = {}
    lens_complete = True
    for entry in data["per_batch"]:
        if entry.get("prompt_lens") is None:
            lens_complete = False
        else:
            lens.update(zip(entry["ids"], map(int, entry["prompt_lens"]), strict=True))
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
    family = SPEED_SCOPES[scope]
    planner = None
    if family == "dllm":
        selection = data.get("selection", "threshold")
        planner = (
            {"count": "threshold", "params": {"tau": data.get("tau")}, "grouping": dict(CO_REVEAL)}
            if selection == "threshold"
            else {"selection": selection, "tau": data.get("tau")}
        )
    compared = _drop_none(
        {
            "max_new_tokens": data.get("max_new_tokens"),
            "dtype": _dtype(data.get("dtype")),
            "revision": data.get("revision"),
            "stop_ids": _stop_ids(data.get("stop_ids")),
            "block_cache": data.get("block_cache"),
            "small_block": data.get("small_block"),
            "fixed_length": data.get("fixed_length"),
            "planner": planner,
            # token-determining (D2): the speed scripts never scale, so a dLLM file is at 1.0
            "conf_scale": data.get("conf_scale", DEFAULT_CONF_SCALE) if family == "dllm" else None,
            "adapter": adapter_identity(None),  # the speed scripts load no adapter
        }
    )
    return Source(
        path=str(path),
        kind="speed-json",
        scope=scope,
        family=family,
        label=scope,
        decoder=SPEED_DECODERS[scope],
        model=data.get("model"),
        batch=data.get("batch"),
        batch_requested=data.get("batch_requested"),
        outputs=outputs,
        prompt_lens=lens if lens_complete and lens else None,
        repeat_mismatch=sorted(mismatch),
        settings={k: data[k] for k in SPEED_SETTINGS if k in data},
        compared=compared,
    )


def _grouping(planner: Mapping[str, Any]) -> dict[str, Any]:
    """The grouping rule of a manifest's planner with its params; co-reveal when the manifest
    has no grouping block."""
    grouping = planner.get("grouping") or {}
    if "rule" not in grouping:
        return dict(CO_REVEAL)
    return {"rule": grouping["rule"], "params": dict(grouping.get("params") or {})}


def _load_run_dir(path: Path) -> Source:
    manifest = read_manifest(path)
    model = manifest.get("model") or {}
    engine = (manifest.get("regime") or {}).get("engine") or {}
    name = engine.get("name", "loop")
    batched = name == "batched"
    outputs: dict[str, list[int]] = {}
    fwds: dict[str, list[int]] = {}
    lens: dict[str, int] = {}
    sizes = []
    for result_path in sorted((path / "samples").glob("*/result.json")):
        result = read_result(result_path.parent)
        try:
            item, ids, tokens = result["sample_id"], list(result["output_ids"]), result["tokens"]
            token_ids = [t["id"] for t in tokens]
            fwd = [t["reveal_fwd"] for t in tokens]
        except (KeyError, TypeError) as err:
            raise ValueError(f"{result_path}: malformed result.json (missing {err})") from err
        if token_ids != ids:
            raise ValueError(f"{result_path}: token rows do not match output_ids")
        outputs[item] = ids
        fwds[item] = fwd
        if isinstance(result.get("prompt_ids"), list):
            lens[item] = len(result["prompt_ids"])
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
    regime = manifest.get("regime") or {}
    count = (manifest.get("planner") or {}).get("count") or {}
    max_new = regime.get("max_new_tokens", (regime.get("decoding") or {}).get("max_new_tokens"))
    compared = _drop_none(
        {
            "max_new_tokens": max_new,
            "dtype": _dtype((manifest.get("dtype") or {}).get("effective")),
            "revision": model.get("revision"),
            "stop_ids": _stop_ids(model.get("stop_ids")),
            "block_cache": engine.get("block_cache"),
            "small_block": engine.get("small_block"),
            # the bench's hf-generate engine never sets min_new_tokens (harness config only)
            "fixed_length": False if name == "hf-generate" else None,
            "planner": (
                {
                    "count": count["rule"],
                    "params": dict(count.get("params") or {}),
                    "grouping": _grouping(manifest.get("planner") or {}),
                }
                if "rule" in count
                else None
            ),
            # token-determining (D2, Nemotron PARD): recorded only when set; absent is the official
            # softmax, written out so both sides always carry the key (a key on one side only
            # would drop out of the shared keys and pass unchecked)
            "conf_scale": (
                regime.get("conf_scale", DEFAULT_CONF_SCALE) if family == "dllm" else None
            ),
            # LoRA weights change the tokens: two runs with one model key and revision but other
            # adapters are other models (a replicate mismatch would be no reproducibility failure)
            "adapter": adapter_identity(model.get("adapter")),
        }
    )
    settings = {k: v for k, v in engine.items() if k != "batches"} if engine else {"name": "loop"}
    settings = {**settings, **compared}
    return Source(
        path=str(path),
        kind="run-dir",
        scope=None,
        family=family,
        label=f"a run directory of a {paradigm} model (engine {name})",
        decoder=DECODERS.get(name, name),
        model=model.get("key"),
        batch=batch,
        batch_requested=engine.get("batch_size", 1 if not engine else None),
        outputs=outputs,
        reveal_fwd=fwds if batched else None,
        prompt_lens=lens if len(lens) == len(outputs) else None,
        settings=settings,
        compared=compared,
    )


def _check_finished_rows(reference: Source, other: Source) -> None:
    """`finished_rows` is exempt from the compared settings only where keep == drop: when the
    reference side is the B = 1 side. Refuses a differing pair otherwise."""
    ref_rows = reference.settings.get("finished_rows")
    other_rows = other.settings.get("finished_rows")
    if ref_rows is None or other_rows is None or ref_rows == other_rows:
        return
    sizes = f"reference batch {reference.batch}, other batch {other.batch}"
    head = f"refusing to compare finished_rows {ref_rows!r} (reference) with {other_rows!r} (other)"
    if reference.batch != 1 and other.batch != 1:
        raise ValueError(
            f"{head}: keep and drop give the same tokens only when one side is at B = 1 "
            f"({sizes}); compare equal finished_rows instead"
        )
    if reference.batch != 1:
        raise ValueError(
            f"{head}: the reference side must be the B = 1 side ({sizes}); put the B = 1 file first"
        )


def _check_pair(reference: Source, other: Source, *, what: str) -> list[str]:
    """The checks both modes share: same kind of model, same model key, both batch decoders, the
    same decoder, equal token-determining settings. Returns the keys both sides record."""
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
    for side, src in (("reference", reference), ("other", other)):
        if src.decoder not in DECODERS.values():
            raise ValueError(
                f"refusing {side} {src.path}: {src.label} is not a batch decoder (decode() or "
                f"the AR trace loop); {what}"
            )
    if reference.decoder != other.decoder:
        raise ValueError(
            f"refusing to compare different decoders: reference {reference.decoder}, "
            f"other {other.decoder}"
        )
    shared = sorted(set(reference.compared) & set(other.compared))
    differ = [k for k in shared if reference.compared[k] != other.compared[k]]
    if differ:
        detail = "; ".join(
            f"{k}: reference {reference.compared[k]!r}, other {other.compared[k]!r}" for k in differ
        )
        raise ValueError(f"refusing to compare different settings ({', '.join(differ)}): {detail}")
    return shared


DEFINITIONS = {
    "first_diff_token": "index into the generated tokens of the first differing token; "
    "None if identical; a pure length difference gives the index of the first missing "
    "token",
    "median_first_diff": "median of first_diff_token over the differing items; None if none differ",
    "first_diff_fwd": "reveal_fwd (batch forward index) of the first differing token on "
    "the OTHER side, only when it is a batched run directory; None per item when "
    "identical or the other output is the shorter one",
    "first_diff_block": "p // 32 with p = prompt_len + first_diff_token; None if identical, "
    "if no side records prompt lengths, or if the sides are AR (the blocks are Fast-dLLM v2's)",
    "first_diff_sub_block": "(p % 32) // 8 with the same p; None under the same conditions",
    "intersect": "True when only the items both sides hold were compared",
    "excluded_reference": "sorted ids only the reference holds (intersect mode only)",
    "excluded_other": "sorted ids only the other side holds (intersect mode only)",
    "output_ids": "generated ids only (no prompt), cut after the first stop id",
    "repeat_mismatch": "timing-file items whose outputs differ between repeats; repeat 0 "
    "is the one compared",
    "compared_settings": "token-determining settings in a canonical form shared by "
    "timing files and run directories; settings_compared lists the keys both sides "
    "record, all equal (else the comparison is refused)",
}


def _prompt_lens(reference: Source, other: Source) -> dict[str, int] | None:
    """Prompt lengths per item, the reference side first; None when neither side has them."""
    if reference.prompt_lens is None:
        return other.prompt_lens
    if other.prompt_lens is None:
        return reference.prompt_lens
    return {**other.prompt_lens, **reference.prompt_lens}


def _report(
    reference: Source, other: Source, shared: list[str], *, intersect: bool = False
) -> dict[str, Any]:
    notes = []
    if reference.kind != other.kind and reference.decoder == "batched-loop":
        notes.append(EQUIVALENCE_NOTE)
    result = agreement(
        reference.outputs,
        other.outputs,
        other_reveal_fwd=other.reveal_fwd,
        # the 32 / 8 block geometry is Fast-dLLM v2's: AR (HF generate) outputs have no blocks
        prompt_lens=None if reference.family == "ar" else _prompt_lens(reference, other),
        intersect=intersect,
    )
    return {
        "reference": reference.describe(),
        "other": other.describe(),
        **result,
        "first_diff_fwd_side": "other" if other.reveal_fwd is not None else None,
        "settings_compared": shared,
        "notes": notes,
        "definitions": dict(DEFINITIONS),
    }


def compare(reference: Source, other: Source, *, intersect: bool = False) -> dict[str, Any]:
    """The full report of check d: both sides' provenance plus `agreement` of their outputs.
    `intersect=True` compares the shared items and lists the excluded ids."""
    shared = _check_pair(
        reference,
        other,
        what="check d compares the batched loop with itself or HF generate with itself",
    )
    _check_finished_rows(reference, other)
    return _report(reference, other, shared, intersect=intersect)


def keep_vs_drop(reference: Source, other: Source) -> dict[str, Any]:
    """Token agreement of `finished_rows` keep (reference) against drop (other) at the SAME
    realized batch size: the smoke's drop sensitivity row. Not check d: both sides are batched
    and the only difference is the row-removal schedule. Refuses anything else (see the module
    docstring). The report is labelled `comparison: "keep-vs-drop"` and carries both batch sizes."""
    shared = _check_pair(
        reference,
        other,
        what="keep-vs-drop compares two runs of the batched loop",
    )
    if reference.family != "dllm" or reference.decoder != "batched-loop":
        raise ValueError(
            f"refusing keep-vs-drop for {reference.label}: both sides must be Fast-dLLM v2 "
            "batched runs (a dllm-batched timing file or a batched run directory)"
        )
    ref_rows = reference.settings.get("finished_rows")
    other_rows = other.settings.get("finished_rows")
    if ref_rows is None or other_rows is None:
        raise ValueError(
            "refusing keep-vs-drop: both sides must record finished_rows "
            f"(reference {ref_rows!r}, other {other_rows!r})"
        )
    if (ref_rows, other_rows) != ("keep", "drop"):
        raise ValueError(
            f"refusing keep-vs-drop: the reference must be 'keep' and other 'drop' "
            f"(reference {ref_rows!r}, other {other_rows!r})"
        )
    if reference.batch is None or reference.batch != other.batch:
        raise ValueError(
            "refusing keep-vs-drop: both sides must have the same realized batch size "
            f"(reference batch {reference.batch}, other batch {other.batch})"
        )
    report = _report(reference, other, shared)
    return {
        "comparison": "keep-vs-drop",
        "reference_batch": reference.batch,
        "other_batch": other.batch,
        **report,
    }


def replicate(reference: Source, other: Source, *, intersect: bool = False) -> dict[str, Any]:
    """Token agreement of two runs of the same decoder at the SAME realized batch size (module
    docstring, "Replicate mode"). Not check d. Refuses different batch sizes, models,
    token-determining settings or `finished_rows`, and different item sets unless `intersect`.
    The report is labelled `comparison: "replicate"` and carries both batch sizes."""
    shared = _check_pair(
        reference,
        other,
        what="replicate compares two runs of the batched loop or two runs of HF generate",
    )
    if reference.batch is None or reference.batch != other.batch:
        raise ValueError(
            "refusing replicate: both sides must have the same realized batch size "
            f"(reference batch {reference.batch}, other batch {other.batch})"
        )
    ref_rows = reference.settings.get("finished_rows")
    other_rows = other.settings.get("finished_rows")
    if ref_rows != other_rows:
        raise ValueError(
            "refusing replicate: both sides must have the same finished_rows "
            f"(reference {ref_rows!r}, other {other_rows!r})"
        )
    report = _report(reference, other, shared, intersect=intersect)
    return {
        "comparison": "replicate",
        "reference_batch": reference.batch,
        "other_batch": other.batch,
        **report,
    }
