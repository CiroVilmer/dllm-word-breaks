"""Reader of `scripts/ft_diagnostics.py timing --config ...` outputs (ft-es speed plan, phase 3;
`vault/10-research/investigations/2026-12-05-ft-es-speed-plan.md`, sections "Fase 2", "Fase 3"
and "Lecturas de fidelidad y de velocidad"). CPU only: no model, no GPU; the tokenizer is loaded
(tokenizer only) to decode the outputs for the answer extractor.

Inputs (written by `run_timing_configs`): the timing CSV (one row per (pass, config, batch):
`elapsed_s`, `n_samples`, `batch_sig`, `peak_mem_gib`), `<stem>-manifest.json` (configs, passes,
frozen batches, cells, provenance; `complete` must be true) and one `<stem>-pass<P>-config<I>.jsonl`
per (pass, config), named by the manifest, with one line per item (`commit_diag.item_records` plus
`pass` and `config_id`). Refused (`SpeedReportError`): a missing file, an incomplete manifest, a CSV
row or JSONL line that does not match the manifest's (pass, config, batch) grid, an item listed
twice or missing, a JSONL line tagged with another pass or config than its file, an item whose
prompt ids differ between configs or passes, a read-back `lora_impl` other than the requested one.

Per item (same definitions as the ft-es checkpoint 1 report, `analysis/ft_es.py` and
`analysis/items.py`):

- generated ids = `output_ids[prompt_len:]` (the decoder cuts after the first stop, inclusive);
  content tokens (`n_content`) = generated ids before the first stop id; empty = `n_content == 0`;
- NFE per answer = `nfe_total` = sum of `nfe_by_role` (prefill included), as `Counters.nfe_total`;
- accuracy = `items.mgsm_final_columns` (the `final_answer` extractor over the decoded generated
  ids, `clean_up_tokenization_spaces=False`, as `trace/sample.py` writes `output_text`; compared
  with the gold number by `same_number`); the extractor is not validated against human labels;
- tokens per forward = `n_content / nfe_total`, an empty output counting 0: ft_es's
  `tpf_all_items` (checkpoint 1's "all-item metric"). Checkpoint 1's primary `tpf_content` =
  `n_content / nfe_to_last_content` needs each token's reveal forward (`steps.jsonl`), which the
  timing JSONL does not store (`record_steps: false`), so it cannot be read here;
- cap hit = `stopped_by == "length"`; batch forwards = the row's `batch_fwd`.

Aggregates: `ft_es.side_by_side` (value and marginal 95 % CI per cell) and `ft_es.difference_row`
(paired difference and 95 % CI), i.e. `contrasts.bootstrap_contrast`, paired by item id,
percentile, `ft_es.N_RESAMPLES` resamples and seed `ft_es.SEED` by default. Each pass is read on its
own: a cell is one (pass, config). Exception, `CLUSTERED_METRICS`: `batch_forwards` is one value per
frozen batch (every item of a batch carries the same `batch_fwd`), so its interval resamples whole
frozen batches (cluster bootstrap, `contrasts.bootstrap_contrast` over one unit per batch with the
stats (sum of `batch_fwd` over the batch's items, number of items): the estimate stays the per-item
mean, each batch weighted by its size) and the same batch draws serve both sides of a paired
comparison. Its value, difference and counts are those of the item-level rows; only `ci_lo` and
`ci_hi` come from the batch resamples. With few batches (7 for 200 items at batch size 32) that
interval is coarse: it rests on that many independent units, not on the item count. The other
metrics are not clustered: items within a batch share the batch's time and forwards, but their
own outputs are per item.

Speed: per (config, pass) total seconds (sum of the batches' `elapsed_s`), seconds per sample and
the ratio to the reference config of the same pass; the mean over passes is the mean of the passes'
totals, and its ratio is mean total / reference mean total.

Comparisons (each with a fixed comparator, plan "Lecturas"): `variant` = a non-default lora_impl
against `peft-fp32` of the same model and policy; `policy` = a (decode_rows, finished_rows) other
than (all, keep) against (all, keep) of the same model and lora_impl; `model` = every config of an
adapter key (any lora_impl) against the base key `ft_es.BASE_MODEL` with the same policy (the
plan's phase 3 ratio against M0); plus any explicit pair.
A pair whose comparator is not in the run is listed as skipped. Per pair and pass: the paired
differences, the time ratio a / b, the share of identical generated ids (and of identical content
ids) and, where they differ, the first differing position (0 = first generated token; a strict
prefix differs at the shorter length) summarised by n, min, quartiles, mean and max.
Repeatability: per config, each pass p > 1 against pass 1 (identity, first difference, time ratio).
Reference run (optional): a stored bench run's `samples/<id>/result.json` (`prompt_ids` and
`output_ids` apart) against each (config, pass): prompt identity, output and content identity,
first difference.

No acceptance thresholds: the plan fixes none before the data (decision of Ciro, 2026-12-05); this
module reports and does not judge. Not reviewed by a human.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dllm_planners.analysis import ft_es

N_RESAMPLES = ft_es.N_RESAMPLES
SEED = ft_es.SEED
BASE_MODEL = ft_es.BASE_MODEL
DEFAULT_LORA_IMPL = "peft-fp32"  # commit_diag.DEFAULT_LORA_IMPL (not imported: it pulls torch)
DEFAULT_POLICY = ("all", "keep")  # (decode_rows, finished_rows) a policy is compared against

CSV_FIELDS = (
    "pass",
    "config_id",
    "model",
    "lora_impl",
    "decode_rows",
    "finished_rows",
    "batch_index",
    "n_samples",
    "elapsed_s",
    "batch_sig",
)
RECORD_KEYS = (
    "pass",
    "config_id",
    "item_id",
    "batch_index",
    "output_ids",
    "prompt_len",
    "stopped_by",
    "nfe_by_role",
    "tokens_processed",
    "batch_fwd",
    "row_present_fwd",
    "row_active_fwd",
)
METRICS = (
    "accuracy",
    "tpf_all_items",
    "nfe",
    "cap_hits",
    "empty",
    "content_tokens",
    "batch_forwards",
)
METRIC_LABELS = {
    "accuracy": "accuracy (final_answer, unvalidated)",
    "tpf_all_items": "tokens per forward (n_content / nfe_total)",
    "nfe": "NFE per answer (prefill incl.)",
    "cap_hits": "cap hits",
    "empty": "empty outputs",
    "content_tokens": "content tokens",
    "batch_forwards": "batch forwards",
}

# metric -> the row column naming the cluster (frozen batch) its value is constant within
CLUSTERED_METRICS = {"batch_forwards": "batch_index"}

DecodeText = Callable[[str, Sequence[int]], str]  # (model key, generated ids) -> text


class SpeedReportError(ValueError):
    """The inputs are missing, incomplete or inconsistent: nothing is written."""


def batch_sig(batch: Sequence[str]) -> str:
    """`commit_diag.batch_sig` (same digest; not imported: commit_diag pulls torch)."""
    return hashlib.sha256("\n".join(batch).encode("utf-8")).hexdigest()[:16]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- loading -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    index: int
    config_id: str
    model: str
    lora_impl: str
    decode_rows: str
    finished_rows: str

    @property
    def policy(self) -> tuple[str, str]:
        return (self.decode_rows, self.finished_rows)

    @property
    def label(self) -> str:
        return (
            f"{ft_es.model_label(self.model)} {self.lora_impl} "
            f"{self.decode_rows}/{self.finished_rows}"
        )


@dataclass
class TimingRun:
    csv_path: Path
    manifest: dict[str, Any]
    configs: list[Config]
    passes: int
    batches: list[list[str]]
    batch_rows: dict[tuple[int, str, int], dict[str, Any]]  # (pass, config_id, batch) -> row
    records: dict[tuple[int, str], dict[str, dict[str, Any]]]  # (pass, config_id) -> item -> rec
    files: list[Path] = field(default_factory=list)  # every input file read

    @property
    def item_ids(self) -> list[str]:
        return [i for b in self.batches for i in b]

    def config(self, config_id: str) -> Config:
        for c in self.configs:
            if c.config_id == config_id:
                return c
        raise SpeedReportError(f"no config {config_id!r} in the timing run")


def _sibling(path: Path, suffix: str) -> Path:
    return path.with_name(f"{path.stem}-{suffix}")


def _opt_float(text: str | None) -> float | None:
    return None if text in (None, "") else float(text)


def load_timing(csv_path: Path) -> TimingRun:
    """Read and cross-check the CSV, the manifest and the per-(pass, config) JSONLs."""
    csv_path = Path(csv_path)
    manifest_path = _sibling(csv_path, "manifest.json")
    for path in (csv_path, manifest_path):
        if not path.is_file():
            raise SpeedReportError(f"missing timing file {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("complete") is not True:
        raise SpeedReportError(
            f"{manifest_path}: complete is {manifest.get('complete')!r}, not true (a crashed or "
            "running timing job)"
        )
    for key in ("configs", "passes", "batches"):
        if key not in manifest:
            raise SpeedReportError(f"{manifest_path}: no {key!r} (not a timing --config manifest)")
    passes = int(manifest["passes"])
    batches = [list(map(str, b)) for b in manifest["batches"]]
    if passes < 1 or not batches or any(not b for b in batches):
        raise SpeedReportError(f"{manifest_path}: no passes or an empty batch")
    all_ids = [i for b in batches for i in b]
    if len(set(all_ids)) != len(all_ids):
        raise SpeedReportError(f"{manifest_path}: an item is in two frozen batches")
    configs = [
        Config(
            int(c["index"]),
            str(c["config_id"]),
            str(c["model"]),
            str(c["lora_impl"]),
            str(c["decode_rows"]),
            str(c["finished_rows"]),
        )
        for c in manifest["configs"]
    ]
    ids = [c.config_id for c in configs]
    if not configs or len(set(ids)) != len(ids):
        raise SpeedReportError(f"{manifest_path}: no config, or a config listed twice")
    files = [csv_path, manifest_path]

    # CSV: exactly one row per (pass, config, batch) of the manifest
    with csv_path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [f for f in CSV_FIELDS if f not in (reader.fieldnames or [])]
        if missing:
            raise SpeedReportError(f"{csv_path}: missing columns {missing}")
        raw_rows = list(reader)
    by_id = {c.config_id: c for c in configs}
    batch_rows: dict[tuple[int, str, int], dict[str, Any]] = {}
    for n, r in enumerate(raw_rows, start=2):
        key = (int(r["pass"]), r["config_id"], int(r["batch_index"]))
        where = f"{csv_path}:{n}"
        if key in batch_rows:
            raise SpeedReportError(f"{where}: (pass, config, batch) {key} listed twice")
        p, cid, b = key
        if not 1 <= p <= passes or cid not in by_id or not 0 <= b < len(batches):
            raise SpeedReportError(f"{where}: {key} is not in the manifest's grid")
        cfg = by_id[cid]
        if r["lora_impl"] != cfg.lora_impl:
            raise SpeedReportError(
                f"{where}: lora_impl read back {r['lora_impl']!r}, config asks {cfg.lora_impl!r}"
            )
        if (r["model"], r["decode_rows"], r["finished_rows"]) != (
            cfg.model,
            cfg.decode_rows,
            cfg.finished_rows,
        ):
            raise SpeedReportError(f"{where}: model or policy differs from the manifest's config")
        if int(r["n_samples"]) != len(batches[b]) or r["batch_sig"] != batch_sig(batches[b]):
            raise SpeedReportError(f"{where}: n_samples or batch_sig differs from frozen batch {b}")
        batch_rows[key] = {
            "elapsed_s": float(r["elapsed_s"]),
            "n_samples": int(r["n_samples"]),
            "peak_mem_gib": _opt_float(r.get("peak_mem_gib")),
        }
    grid = {
        (p, c.config_id, b)
        for p in range(1, passes + 1)
        for c in configs
        for b in range(len(batches))
    }
    if set(batch_rows) != grid:
        lacking = sorted(grid - set(batch_rows))
        raise SpeedReportError(
            f"{csv_path}: {len(lacking)} (pass, config, batch) rows missing, e.g. {lacking[0]}"
        )

    # JSONLs: one per (pass, config), named by the manifest
    batch_of = {i: b for b, batch in enumerate(batches) for i in batch}
    records: dict[tuple[int, str], dict[str, dict[str, Any]]] = {}
    for c, raw in zip(configs, manifest["configs"], strict=True):
        outputs = {int(k): v for k, v in (raw.get("outputs") or {}).items()}
        for p in range(1, passes + 1):
            if p not in outputs:
                raise SpeedReportError(
                    f"{manifest_path}: config {c.config_id!r} has no pass {p} output"
                )
            path = csv_path.with_name(str(outputs[p]))
            if not path.is_file():
                raise SpeedReportError(f"missing per-item output {path}")
            files.append(path)
            recs: dict[str, dict[str, Any]] = {}
            with path.open(encoding="utf-8") as fh:
                for n, line in enumerate(fh, start=1):
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    where = f"{path}:{n}"
                    lacking = [k for k in RECORD_KEYS if k not in rec]
                    if lacking:
                        raise SpeedReportError(f"{where}: missing keys {lacking}")
                    if int(rec["pass"]) != p or rec["config_id"] != c.config_id:
                        raise SpeedReportError(
                            f"{where}: tagged pass {rec['pass']} / {rec['config_id']!r}, the "
                            f"manifest names this file for pass {p} / {c.config_id!r}"
                        )
                    item = str(rec["item_id"])
                    if item in recs:
                        raise SpeedReportError(f"{where}: item {item!r} listed twice")
                    if item not in batch_of or batch_of[item] != int(rec["batch_index"]):
                        raise SpeedReportError(
                            f"{where}: item {item!r} with batch_index {rec['batch_index']} is not "
                            "in that frozen batch"
                        )
                    plen = int(rec["prompt_len"])
                    if not 0 < plen <= len(rec["output_ids"]):
                        raise SpeedReportError(f"{where}: prompt_len {plen} out of range")
                    recs[item] = rec
            if set(recs) != set(all_ids):
                raise SpeedReportError(
                    f"{path}: {len(set(all_ids) - set(recs))} item(s) of the frozen batches missing"
                )
            records[(p, c.config_id)] = recs

    # one prompt per item across every config and pass
    first = records[(1, configs[0].config_id)]
    for (p, cid), recs in records.items():
        for item, rec in recs.items():
            ref = first[item]
            if rec["output_ids"][: rec["prompt_len"]] != ref["output_ids"][: ref["prompt_len"]]:
                raise SpeedReportError(
                    f"item {item!r}: pass {p} / {cid!r} has other prompt ids than pass 1 / "
                    f"{configs[0].config_id!r}"
                )
    return TimingRun(csv_path, manifest, configs, passes, batches, batch_rows, records, files)


# --- inputs recorded by the timing job ---------------------------------------------------------


def check_dataset_identity(
    spec_record: Mapping[str, Any] | None,
    sha: str,
    *,
    find_spec: Callable[[str], Path | None],
    spec_cell_ids: Callable[[Path, str], Mapping[str, Collection[str]]],
    recorded_cell_ids: Mapping[str, str] | None = None,
) -> str:
    """Refuse (`SpeedReportError`) a scoring dataset (file sha256 `sha`) that is not the one the
    timing job ran, and return how it was verified. `spec_record` is the manifest's `spec` and
    `recorded_cell_ids` its `cell_ids` (model key -> bench cell id).

    1. The manifest records `dataset_sha256` (`ft_diagnostics.py timing --config` writes it): the
       dataset's sha must equal it.
    2. Older manifests record only the spec and the cell ids: the spec file at
       `find_spec(recorded path)` must exist and have the recorded `spec_sha` (its own sha256),
       and the cell ids the bench derives from that spec with the dataset `sha` instead of the
       one the spec names (`spec_cell_ids(path, sha)`: model key -> its cell ids) must contain
       every recorded cell id. A cell id hashes the dataset's sha256, so an edited dataset gives
       other ids even when the spec file is unchanged."""
    rec = spec_record or {}
    recorded = rec.get("dataset_sha256")
    if recorded:
        if recorded != sha:
            raise SpeedReportError(
                f"the dataset (sha256 {sha}) is not the one the timing job scored against "
                f"({rec.get('dataset_name')}, recorded sha256 {recorded})"
            )
        return f"matches the dataset sha256 recorded by the timing job ({rec.get('dataset_name')})"
    spec_sha = rec.get("spec_sha")
    if not spec_sha:
        raise SpeedReportError(
            "the timing manifest records neither a dataset sha256 nor a spec sha256: the dataset "
            "cannot be verified"
        )
    path = find_spec(str(rec.get("path", ""))) if rec.get("path") else None
    if path is None:
        raise SpeedReportError(
            f"the timing manifest records no dataset sha256 and its spec file {rec.get('path')!r} "
            "is not available: the dataset cannot be verified"
        )
    local = sha256_file(path)
    if local != spec_sha:
        raise SpeedReportError(
            f"the timing manifest records no dataset sha256 and {path} (sha256 {local}) is not "
            f"the spec it ran (recorded sha256 {spec_sha}): the dataset cannot be verified"
        )
    if not recorded_cell_ids:
        raise SpeedReportError(
            "the timing manifest records no dataset sha256 and no cell ids: the dataset cannot "
            "be verified"
        )
    expected = spec_cell_ids(path, sha)
    for model, cell_id in sorted(recorded_cell_ids.items()):
        if cell_id not in set(expected.get(model, ())):
            raise SpeedReportError(
                f"the dataset (sha256 {sha}) is not the dataset of the timing run: the bench "
                f"cell id of {model!r} from {path} with this dataset does not include the "
                f"recorded {cell_id!r}"
            )
    return (
        f"the cell ids recorded by the timing job ({len(recorded_cell_ids)} model(s)) are the ones "
        f"the bench derives from {path} (spec sha256 {local}, as recorded) with this dataset's "
        "sha256; the manifest has no dataset sha256"
    )


def check_tokenizer_identity(
    manifest: Mapping[str, Any],
    models: Iterable[str],
    get_entry: Callable[[str], Mapping[str, Any]],
) -> None:
    """Refuse when a model's current registry entry (`get_entry(key)`) names another `hf_id` or
    revision than the timing job recorded in `provenance.models`, or when nothing was recorded:
    the outputs are decoded with the tokenizer of the registry entry, so it must be the one the
    job ran (the reader refuses instead of loading the recorded revision, because the registry
    entry also fixes `trust_remote_code` and the loader the job used)."""
    recorded = (manifest.get("provenance") or {}).get("models") or {}
    for model in sorted(set(models)):
        rec = recorded.get(model) or {}
        want = (rec.get("hf_id"), rec.get("revision"))
        if not all(want):
            raise SpeedReportError(
                f"the timing manifest records no model id and revision for {model!r} "
                "(provenance.models): the tokenizer cannot be verified"
            )
        entry = get_entry(model)
        have = (entry.get("hf_id"), entry.get("revision"))
        if have != want:
            raise SpeedReportError(
                f"{model}: the registry now names {have[0]}@{have[1]}, the timing job ran "
                f"{want[0]}@{want[1]}; restore that registry entry to decode its outputs"
            )


# --- per item ------------------------------------------------------------------------------------


def generated(rec: Mapping[str, Any]) -> list[int]:
    return [int(t) for t in rec["output_ids"][int(rec["prompt_len"]) :]]


def content(ids: Sequence[int], stop_ids: Iterable[int]) -> list[int]:
    """Ids before the first stop id (`items.content_counts`: content = tokens before the first
    stop token)."""
    stops = set(stop_ids)
    k = next((i for i, t in enumerate(ids) if t in stops), len(ids))
    return list(ids[:k])


def item_metrics(
    rec: Mapping[str, Any],
    answer: Any,
    text: str,
    stop_ids: Iterable[int],
) -> dict[str, Any]:
    """The per-item columns (module doc) of one JSONL record; `text`: its decoded generated ids."""
    from dllm_planners.analysis.items import mgsm_final_columns

    gen = generated(rec)
    n_content = len(content(gen, stop_ids))
    by_role = {k: int(v) for k, v in rec["nfe_by_role"].items()}
    nfe_total = sum(by_role.values())
    final = mgsm_final_columns("mgsm", text, answer)
    return {
        "item_id": str(rec["item_id"]),
        "batch_index": int(rec["batch_index"]),
        "prompt_len": int(rec["prompt_len"]),
        "n_generated": len(gen),
        "n_content": n_content,
        "empty": n_content == 0,
        "stopped_by": rec["stopped_by"],
        "truncated": rec["stopped_by"] == "length",
        "nfe_total": nfe_total,
        "nfe_prefill": by_role.get("prefill", 0),
        "nfe_gen": by_role.get("decode", 0) + by_role.get("commit", 0),
        "tpf_all_items": n_content / nfe_total if nfe_total > 0 else None,
        "tokens_processed": int(rec["tokens_processed"]),
        "batch_fwd": int(rec["batch_fwd"]),
        "row_present_fwd": int(rec["row_present_fwd"]),
        "row_active_fwd": int(rec["row_active_fwd"]),
        "mgsm_final_answer": final["mgsm_final_answer"],
        "mgsm_final_correct": final["mgsm_final_correct"],
        "gold_answer": answer,
    }


# --- identity ------------------------------------------------------------------------------------


def first_difference(a: Sequence[int], b: Sequence[int]) -> int | None:
    """First index where a and b differ; a strict prefix differs at the shorter length; None when
    they are equal."""
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear interpolation between order statistics (numpy's default `linear`)."""
    pos = (len(sorted_values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def position_summary(positions: Sequence[int]) -> dict[str, Any]:
    keys = ("first_diff_min", "first_diff_q25", "first_diff_median", "first_diff_mean",
            "first_diff_q75", "first_diff_max")  # fmt: skip
    if not positions:
        return dict.fromkeys(keys)
    v = sorted(positions)
    return dict(
        zip(
            keys,
            (
                v[0],
                _quantile(v, 0.25),
                _quantile(v, 0.5),
                sum(v) / len(v),
                _quantile(v, 0.75),
                v[-1],
            ),
            strict=True,
        )
    )


def identity(
    a: Mapping[str, Sequence[int]], b: Mapping[str, Sequence[int]], stop_ids: Iterable[int]
) -> tuple[dict[str, Any], dict[str, int]]:
    """Identity of generated ids on the common items: counts, shares, first-difference summary,
    and item -> first differing position (differing items only)."""
    stops = set(stop_ids)
    common = sorted(set(a) & set(b))
    diffs: dict[str, int] = {}
    same_content = 0
    for item in common:
        pos = first_difference(a[item], b[item])
        if pos is not None:
            diffs[item] = pos
        if content(a[item], stops) == content(b[item], stops):
            same_content += 1
    n = len(common)
    same = n - len(diffs)
    row = {
        "n_paired": n,
        "identical_outputs": same,
        "identical_outputs_share": same / n if n else None,
        "identical_content": same_content,
        "identical_content_share": same_content / n if n else None,
        "n_differ": len(diffs),
        **position_summary(list(diffs.values())),
    }
    return row, diffs


# --- report --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Pair:
    a: str  # config id
    b: str  # comparator config id
    rule: str  # variant | policy | model | explicit


def default_reference(configs: Sequence[Config]) -> Config:
    """M0 with peft-fp32, decode_rows all and finished_rows keep when present, else the first."""
    for c in configs:
        if (
            c.model == BASE_MODEL
            and c.lora_impl == DEFAULT_LORA_IMPL
            and c.policy == DEFAULT_POLICY
        ):
            return c
    return configs[0]


def comparison_pairs(
    configs: Sequence[Config], explicit: Sequence[tuple[str, str]] = ()
) -> tuple[list[Pair], list[dict[str, str]]]:
    """The fixed comparators of the plan (module doc), then the explicit pairs; returns the pairs
    and the skipped ones (comparator not in the run)."""
    index = {(c.model, c.lora_impl, c.decode_rows, c.finished_rows): c for c in configs}
    pairs: list[Pair] = []
    skipped: list[dict[str, str]] = []

    def want(c: Config, key: tuple[str, str, str, str], rule: str) -> None:
        ref = index.get(key)
        if ref is None:
            skipped.append({"config": c.config_id, "rule": rule, "comparator": ",".join(key)})
        else:
            pairs.append(Pair(c.config_id, ref.config_id, rule))

    for c in configs:
        if c.lora_impl != DEFAULT_LORA_IMPL:
            want(c, (c.model, DEFAULT_LORA_IMPL, c.decode_rows, c.finished_rows), "variant")
        if c.policy != DEFAULT_POLICY:
            want(c, (c.model, c.lora_impl, *DEFAULT_POLICY), "policy")
        if c.model != BASE_MODEL:
            # same policy, every lora_impl: the plan's phase 3 ratio against M0 (the base key has
            # no adapter, so its only implementation is `DEFAULT_LORA_IMPL`)
            want(c, (BASE_MODEL, DEFAULT_LORA_IMPL, c.decode_rows, c.finished_rows), "model")
    ids = {c.config_id for c in configs}
    for a, b in explicit:
        for x in (a, b):
            if x not in ids:
                raise SpeedReportError(f"--pair: no config {x!r} in the timing run")
        if a == b:
            raise SpeedReportError(f"--pair: {a!r} against itself")
        pair = Pair(a, b, "explicit")
        if all((p.a, p.b) != (a, b) for p in pairs):
            pairs.append(pair)
    return pairs, skipped


@dataclass
class Report:
    tables: dict[str, tuple[Sequence[str], list[dict[str, Any]]]]
    summary: str
    meta: dict[str, Any]


def _cell(p: int, config_id: str) -> str:
    return f"p{p}|{config_id}"


def _cell_key(row: Mapping[str, Any]) -> str:
    return row["cell"]


def speed_rows(run: TimingRun, reference: Config) -> list[dict[str, Any]]:
    """Per config: total seconds, seconds per sample, ratio to `reference` and peak memory (max
    over the batches) per pass, and the mean over passes (module doc)."""
    totals = _totals(run)
    peaks: dict[tuple[int, str], float | None] = {}
    n_samples = sum(len(b) for b in run.batches)
    for (p, cid, _b), r in run.batch_rows.items():
        if r["peak_mem_gib"] is not None:
            peaks[(p, cid)] = max(peaks.get((p, cid)) or 0.0, r["peak_mem_gib"])
    ref_mean = sum(totals[(p, reference.config_id)] for p in range(1, run.passes + 1)) / run.passes
    out = []
    for c in run.configs:
        row: dict[str, Any] = {
            "config_id": c.config_id,
            "label": c.label,
            "model": c.model,
            "lora_impl": c.lora_impl,
            "decode_rows": c.decode_rows,
            "finished_rows": c.finished_rows,
            "n_samples": n_samples,
            "reference_config": reference.config_id,
        }
        for p in range(1, run.passes + 1):
            t = totals[(p, c.config_id)]
            row[f"total_s_p{p}"] = t
            row[f"s_per_sample_p{p}"] = t / n_samples
            row[f"ratio_to_reference_p{p}"] = t / totals[(p, reference.config_id)]
            row[f"peak_mem_gib_p{p}"] = peaks.get((p, c.config_id))
        mean = sum(totals[(p, c.config_id)] for p in range(1, run.passes + 1)) / run.passes
        row["total_s_mean"] = mean
        row["s_per_sample_mean"] = mean / n_samples
        row["ratio_to_reference_mean"] = mean / ref_mean
        out.append(row)
    return out


def _totals(run: TimingRun) -> dict[tuple[int, str], float]:
    t: dict[tuple[int, str], float] = {}
    for (p, cid, _b), r in run.batch_rows.items():
        t[(p, cid)] = t.get((p, cid), 0.0) + r["elapsed_s"]
    return t


def _cluster_rows(rows: Sequence[Mapping[str, Any]], metric: str) -> list[dict[str, Any]]:
    """One row per (cell, frozen batch) for the cluster bootstrap of `metric`: stats (sum of the
    metric over the batch's items, number of items), so the pooled ratio is the per-item mean."""
    column = {"batch_forwards": "batch_fwd"}[metric]
    cluster = CLUSTERED_METRICS[metric]
    sums: dict[tuple[str, int], list[float]] = {}
    for r in rows:
        acc = sums.setdefault((r["cell"], int(r[cluster])), [0.0, 0.0])
        acc[0] += float(r[column])
        acc[1] += 1.0
    return [{"item": f"batch{b}", "cell": cell, "stats": tuple(v)} for (cell, b), v in sums.items()]


def cluster_ci(
    rows: Sequence[Mapping[str, Any]],
    weights: Mapping[str, float],
    metric: str,
    *,
    n_resamples: int,
    seed: int,
) -> tuple[float | None, float | None]:
    """95 % percentile CI of the contrast `weights` (cell -> weight) of a clustered metric,
    resampling whole frozen batches; the same batch draws serve every cell of the contrast."""
    from dllm_planners.analysis import contrasts as C

    res = C.bootstrap_contrast(
        _cluster_rows([r for r in rows if r["cell"] in weights], metric),
        dict(weights),
        C.pooled_ratio("ratio", name=metric),
        n_resamples=n_resamples,
        seed=seed,
    )
    return res.ci_low, res.ci_high


def build_report(
    run: TimingRun,
    answers: Mapping[str, Any],
    decode_text: DecodeText,
    *,
    stop_ids: Sequence[int],
    reference_config: str | None = None,
    explicit_pairs: Sequence[tuple[str, str]] = (),
    reference_run: Path | None = None,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> Report:
    missing = [i for i in run.item_ids if i not in answers]
    if missing:
        raise SpeedReportError(
            f"{len(missing)} timed item(s) not in the dataset, e.g. {missing[0]!r}"
        )
    reference = run.config(reference_config) if reference_config else default_reference(run.configs)
    pairs, skipped = comparison_pairs(run.configs, explicit_pairs)
    totals = _totals(run)

    # per item
    item_rows: list[dict[str, Any]] = []
    gen: dict[tuple[int, str], dict[str, list[int]]] = {}
    for p in range(1, run.passes + 1):
        for c in run.configs:
            recs = run.records[(p, c.config_id)]
            gen[(p, c.config_id)] = {i: generated(r) for i, r in recs.items()}
            for item in run.item_ids:
                rec = recs[item]
                text = decode_text(c.model, generated(rec))
                m = item_metrics(rec, answers[item], text, stop_ids)
                item_rows.append(
                    {"pass": p, "config_id": c.config_id, "cell": _cell(p, c.config_id), **m}
                )
    by_pass = {p: [r for r in item_rows if r["pass"] == p] for p in range(1, run.passes + 1)}
    kw = {"cell_key": _cell_key, "n_resamples": n_resamples, "seed": seed}

    # quality, side by side
    quality: list[dict[str, Any]] = []
    for p, rows in by_pass.items():
        cells = [_cell(p, c.config_id) for c in run.configs]
        table = ft_es.side_by_side(rows, cells, METRICS, **kw)
        for line in table:
            if line["metric"] in CLUSTERED_METRICS:
                for cell in cells:
                    line[f"{cell}_ci_lo"], line[f"{cell}_ci_hi"] = cluster_ci(
                        rows, {cell: 1.0}, line["metric"], n_resamples=n_resamples, seed=seed
                    )
            for c, cell in zip(run.configs, cells, strict=True):
                quality.append(
                    {
                        "pass": p,
                        "config_id": c.config_id,
                        "label": c.label,
                        "metric": line["metric"],
                        "value": line[cell],
                        "ci_lo": line[f"{cell}_ci_lo"],
                        "ci_hi": line[f"{cell}_ci_hi"],
                        "n": line[f"{cell}_n"],
                        "null": line[f"{cell}_null"],
                    }
                )

    # comparisons
    differences: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    diverge: list[dict[str, Any]] = []
    for pair in pairs:
        ca, cb = run.config(pair.a), run.config(pair.b)
        mean_a = sum(totals[(p, pair.a)] for p in range(1, run.passes + 1)) / run.passes
        mean_b = sum(totals[(p, pair.b)] for p in range(1, run.passes + 1)) / run.passes
        for p, rows in by_pass.items():
            for metric in METRICS:
                d = ft_es.difference_row(rows, _cell(p, pair.a), _cell(p, pair.b), metric, **kw)
                if metric in CLUSTERED_METRICS:
                    d["ci_lo"], d["ci_hi"] = cluster_ci(
                        rows,
                        {_cell(p, pair.a): 1.0, _cell(p, pair.b): -1.0},
                        metric,
                        n_resamples=n_resamples,
                        seed=seed,
                    )
                differences.append(
                    {
                        "rule": pair.rule,
                        "a": pair.a,
                        "b": pair.b,
                        "label_a": ca.label,
                        "label_b": cb.label,
                        "pass": p,
                        **{k: v for k, v in d.items() if k not in ("comparison", "a", "b")},
                    }
                )
            ident, diffs = identity(gen[(p, pair.a)], gen[(p, pair.b)], stop_ids)
            pair_rows.append(
                {
                    "rule": pair.rule,
                    "a": pair.a,
                    "b": pair.b,
                    "label_a": ca.label,
                    "label_b": cb.label,
                    "pass": p,
                    "time_a_s": totals[(p, pair.a)],
                    "time_b_s": totals[(p, pair.b)],
                    "time_ratio": totals[(p, pair.a)] / totals[(p, pair.b)],
                    **ident,
                }
            )
            diverge += [
                {"kind": f"pair:{pair.rule}", "a": pair.a, "b": pair.b, "pass": p, "item_id": i,
                 "first_diff": pos}
                for i, pos in sorted(diffs.items())
            ]  # fmt: skip
        pair_rows.append(
            {
                "rule": pair.rule,
                "a": pair.a,
                "b": pair.b,
                "label_a": ca.label,
                "label_b": cb.label,
                "pass": "mean",
                "time_a_s": mean_a,
                "time_b_s": mean_b,
                "time_ratio": mean_a / mean_b,
            }
        )

    # repeatability
    repeat: list[dict[str, Any]] = []
    for c in run.configs:
        for p in range(2, run.passes + 1):
            ident, diffs = identity(gen[(p, c.config_id)], gen[(1, c.config_id)], stop_ids)
            repeat.append(
                {
                    "config_id": c.config_id,
                    "label": c.label,
                    "pass": p,
                    "against_pass": 1,
                    "time_s": totals[(p, c.config_id)],
                    "time_pass1_s": totals[(1, c.config_id)],
                    "time_ratio": totals[(p, c.config_id)] / totals[(1, c.config_id)],
                    **ident,
                }
            )
            diverge += [
                {"kind": "repeat", "a": c.config_id, "b": c.config_id, "pass": p, "item_id": i,
                 "first_diff": pos}
                for i, pos in sorted(diffs.items())
            ]  # fmt: skip

    # reference run
    ref_rows: list[dict[str, Any]] = []
    ref_meta: dict[str, Any] | None = None
    if reference_run is not None:
        ref_prompts, ref_outputs, ref_meta = read_reference_run(Path(reference_run), run.item_ids)
        for c in run.configs:
            for p in range(1, run.passes + 1):
                recs = run.records[(p, c.config_id)]
                prompt_same = sum(
                    1
                    for i in ref_outputs
                    if [int(t) for t in recs[i]["output_ids"][: recs[i]["prompt_len"]]]
                    == ref_prompts[i]
                )
                ident, diffs = identity(
                    {i: gen[(p, c.config_id)][i] for i in ref_outputs}, ref_outputs, stop_ids
                )
                ref_rows.append(
                    {
                        "config_id": c.config_id,
                        "label": c.label,
                        "pass": p,
                        "reference_run": ref_meta["run_dir"],
                        "identical_prompts": prompt_same,
                        **ident,
                    }
                )
                diverge += [
                    {"kind": "reference-run", "a": c.config_id, "b": ref_meta["run_dir"],
                     "pass": p, "item_id": i, "first_diff": pos}
                    for i, pos in sorted(diffs.items())
                ]  # fmt: skip

    speed = speed_rows(run, reference)
    item_fields = ["pass", "config_id"] + [
        k for k in item_rows[0] if k not in ("pass", "config_id", "cell")
    ]
    tables: dict[str, tuple[Sequence[str], list[dict[str, Any]]]] = {
        "speed.csv": (list(speed[0]), speed),
        "items.csv": (item_fields, item_rows),
        "quality.csv": (list(quality[0]), quality),
        "differences.csv": (_fields(differences, DIFF_FIELDS), differences),
        "pairs.csv": (PAIR_FIELDS, pair_rows),
        "repeatability.csv": (REPEAT_FIELDS, repeat),
        "first_diff_items.csv": (("kind", "a", "b", "pass", "item_id", "first_diff"), diverge),
    }
    if reference_run is not None:
        tables["reference_run.csv"] = (REF_FIELDS, ref_rows)
    meta = {
        "reference_config": reference.config_id,
        "pairs": [p.__dict__ for p in pairs],
        "pairs_skipped": skipped,
        "passes": run.passes,
        "n_items": len(run.item_ids),
        "configs": [c.__dict__ for c in run.configs],
        "stop_ids": list(stop_ids),
        "n_resamples": n_resamples,
        "seed": seed,
        "bootstrap": "contrasts.bootstrap_contrast via ft_es.side_by_side / difference_row: "
        "percentile 95 % CI, paired by item id, one cell per (pass, config)",
        "bootstrap_clustered": {
            m: f"ci_lo / ci_hi from a cluster bootstrap over the frozen batches "
            f"({len(run.batches)} clusters, `{col}`; stats = (sum, items) per batch, so the "
            "estimate is the per-item mean), the same batch draws on both sides of a paired "
            "comparison; value, difference and counts are the item-level ones"
            for m, col in CLUSTERED_METRICS.items()
        },
        "reference_run": ref_meta,
    }
    summary = render_summary(run, reference, speed, quality, differences, pair_rows, repeat,
                             ref_rows, meta)  # fmt: skip
    return Report(tables, summary, meta)


DIFF_FIELDS = (
    "rule", "a", "b", "label_a", "label_b", "pass", "metric", "value_a", "value_b", "difference",
    "ci_lo", "ci_hi", "n_paired", "null_a", "null_b", "unpaired_a", "unpaired_b", "a_only",
    "b_only", "n_resamples", "seed",
)  # fmt: skip
_IDENT_FIELDS = (
    "n_paired", "identical_outputs", "identical_outputs_share", "identical_content",
    "identical_content_share", "n_differ", "first_diff_min", "first_diff_q25",
    "first_diff_median", "first_diff_mean", "first_diff_q75", "first_diff_max",
)  # fmt: skip
PAIR_FIELDS = (
    "rule", "a", "b", "label_a", "label_b", "pass", "time_a_s", "time_b_s", "time_ratio",
    *_IDENT_FIELDS,
)  # fmt: skip
REPEAT_FIELDS = (
    "config_id", "label", "pass", "against_pass", "time_s", "time_pass1_s", "time_ratio",
    *_IDENT_FIELDS,
)  # fmt: skip
REF_FIELDS = ("config_id", "label", "pass", "reference_run", "identical_prompts", *_IDENT_FIELDS)


def _fields(rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> list[str]:
    extra = [k for r in rows[:1] for k in r if k not in fields]
    return [*fields, *extra]


def read_reference_run(
    run_dir: Path, item_ids: Sequence[str]
) -> tuple[dict[str, list[int]], dict[str, list[int]], dict[str, Any]]:
    """(item -> prompt ids, item -> output ids, meta) of a stored bench run, over the timed items
    it holds; refuses a run without `samples/` or without any timed item."""
    samples = run_dir / "samples"
    if not samples.is_dir():
        raise SpeedReportError(f"{run_dir}: no samples/ directory (not a bench run)")
    prompts: dict[str, list[int]] = {}
    outputs: dict[str, list[int]] = {}
    digest = hashlib.sha256()
    for item in sorted(item_ids):
        path = samples / item / "result.json"
        if not path.is_file():
            continue
        raw = path.read_bytes()
        digest.update(item.encode("utf-8") + b"\0" + hashlib.sha256(raw).digest())
        result = json.loads(raw.decode("utf-8"))
        if str(result.get("sample_id")) != item:
            raise SpeedReportError(f"{path}: holds sample {result.get('sample_id')!r}")
        prompts[item] = [int(t) for t in result["prompt_ids"]]
        outputs[item] = [int(t) for t in result["output_ids"]]
    if not outputs:
        raise SpeedReportError(f"{run_dir}: none of the timed items has a result.json")
    meta = {
        "run_dir": str(run_dir),
        "n_items": len(outputs),
        "n_timed_items_missing": len(item_ids) - len(outputs),
        "results_sha256": digest.hexdigest(),
        "results_sha256_rule": "sha256 over sorted item ids of (item id, NUL, sha256(result.json))",
    }
    return prompts, outputs, meta


# --- writing -------------------------------------------------------------------------------------


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _ci(value: Any, lo: Any, hi: Any, digits: int = 3) -> str:
    return f"{_fmt(value, digits)} [{_fmt(lo, digits)}, {_fmt(hi, digits)}]"


def render_summary(
    run: TimingRun,
    reference: Config,
    speed: Sequence[Mapping[str, Any]],
    quality: Sequence[Mapping[str, Any]],
    differences: Sequence[Mapping[str, Any]],
    pair_rows: Sequence[Mapping[str, Any]],
    repeat: Sequence[Mapping[str, Any]],
    ref_rows: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any],
) -> str:
    P = range(1, run.passes + 1)
    src_git = run.manifest.get("git") or {}
    lines = [
        "# Speed report (ft-es speed plan, phase 3)",
        "",
        "Measured by the timing job (`scripts/ft_diagnostics.py timing --config`); read by "
        "`scripts/speed_report.py`. Descriptive only, no acceptance thresholds. Not reviewed by a "
        "human.",
        "",
        f"- Timing CSV: `{run.csv_path.name}`; timing job git `{src_git.get('sha')}` (dirty "
        f"{src_git.get('dirty')}); {len(run.configs)} configs, {run.passes} pass(es), "
        f"{meta['n_items']} items in {len(run.batches)} frozen batches (batch size "
        f"{run.manifest.get('batch_size')}).",
        f"- Speed reference: `{reference.label}`.",
        f"- Intervals: 95 % percentile bootstrap paired by item, {meta['n_resamples']} resamples, "
        f"seed {meta['seed']}; each pass read on its own. Batch forwards (`quality.csv`, "
        f"`differences.csv`) resample the {len(run.batches)} frozen batches as clusters instead "
        "(one value per batch), same draws on both sides of a comparison.",
        "- Tokens per forward here = content tokens / NFE per answer (empty = 0), checkpoint 1's "
        "all-item metric; its primary `tpf_content` needs per-step traces the timing job does not "
        "store.",
        "- Accuracy uses the `final_answer` extractor, unvalidated against human labels.",
        "",
        "## Speed",
        "",
        "| config | "
        + " | ".join(f"s/sample p{p} | ratio p{p}" for p in P)
        + " | s/sample mean | ratio mean |",
        "|---|" + "---|---|" * run.passes + "---|---|",
    ]
    for r in speed:
        cells = " | ".join(
            f"{_fmt(r[f's_per_sample_p{p}'])} | {_fmt(r[f'ratio_to_reference_p{p}'])}" for p in P
        )
        lines.append(
            f"| {r['label']} | {cells} | {_fmt(r['s_per_sample_mean'])} | "
            f"{_fmt(r['ratio_to_reference_mean'])} |"
        )
    shown = ("accuracy", "tpf_all_items", "nfe", "cap_hits", "empty")
    for p in P:
        lines += [
            "",
            f"## Quality and forwards, pass {p} (value [95 % CI])",
            "",
            "| config | " + " | ".join(METRIC_LABELS[m] for m in shown) + " |",
            "|---|" + "---|" * len(shown),
        ]
        for c in run.configs:
            vals = {
                q["metric"]: q for q in quality if q["pass"] == p and q["config_id"] == c.config_id
            }
            digits = {"nfe": 2}
            lines.append(
                f"| {c.label} | "
                + " | ".join(
                    _ci(vals[m]["value"], vals[m]["ci_lo"], vals[m]["ci_hi"], digits.get(m, 3))
                    for m in shown
                )
                + " |"
            )
    if pair_rows:
        lines += [
            "",
            "## Comparisons (a against its fixed comparator b; paired by item)",
            "",
            "| rule | a | b | pass | time a/b | accuracy a−b | tpf a−b | NFE a−b | identical "
            "outputs | first diff median (n differ) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for pr in pair_rows:
            if pr["pass"] == "mean":
                lines.append(
                    f"| {pr['rule']} | {pr['label_a']} | {pr['label_b']} | mean | "
                    f"{_fmt(pr['time_ratio'])} | | | | | |"
                )
                continue
            d = {
                x["metric"]: x
                for x in differences
                if x["a"] == pr["a"] and x["b"] == pr["b"] and x["pass"] == pr["pass"]
            }

            def diff(m: str, digits: int = 3, d: Mapping[str, Any] = d) -> str:
                return _ci(d[m]["difference"], d[m]["ci_lo"], d[m]["ci_hi"], digits)

            lines.append(
                f"| {pr['rule']} | {pr['label_a']} | {pr['label_b']} | {pr['pass']} | "
                f"{_fmt(pr['time_ratio'])} | {diff('accuracy')} | {diff('tpf_all_items')} | "
                f"{diff('nfe', 2)} | {pr['identical_outputs']}/{pr['n_paired']} | "
                f"{_fmt(pr['first_diff_median'], 1)} ({pr['n_differ']}) |"
            )
    if meta["pairs_skipped"]:
        lines += ["", "Skipped comparisons (comparator not in the run):", ""]
        lines += [
            f"- {s['rule']}: `{s['config']}` (needs `{s['comparator']}`)"
            for s in meta["pairs_skipped"]
        ]
    if repeat:
        lines += [
            "",
            "## Repeatability (pass p against pass 1, same config)",
            "",
            "| config | pass | time ratio | identical outputs | first diff median (n differ) |",
            "|---|---|---|---|---|",
        ]
        for r in repeat:
            lines.append(
                f"| {r['label']} | {r['pass']} | {_fmt(r['time_ratio'])} | "
                f"{r['identical_outputs']}/{r['n_paired']} | "
                f"{_fmt(r['first_diff_median'], 1)} ({r['n_differ']}) |"
            )
    if ref_rows:
        lines += [
            "",
            f"## Against the reference run `{meta['reference_run']['run_dir']}`",
            "",
            "| config | pass | identical prompts | identical outputs | identical content | first "
            "diff median (n differ) |",
            "|---|---|---|---|---|---|",
        ]
        for r in ref_rows:
            lines.append(
                f"| {r['label']} | {r['pass']} | {r['identical_prompts']}/{r['n_paired']} | "
                f"{r['identical_outputs']}/{r['n_paired']} | {r['identical_content']}/"
                f"{r['n_paired']} | {_fmt(r['first_diff_median'], 1)} ({r['n_differ']}) |"
            )
    lines += ["", "Files: speed.csv, quality.csv, differences.csv, pairs.csv, repeatability.csv, "
              "first_diff_items.csv, items.csv" + (", reference_run.csv" if ref_rows else "")
              + ", manifest.json.", ""]  # fmt: skip
    return "\n".join(lines)


def write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if row.get(k) is None else row[k] for k in fields})


def write_report(report: Report, out_dir: Path, manifest: Mapping[str, Any]) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (fields, rows) in report.tables.items():
        write_csv(out_dir / name, fields, rows)
    (out_dir / "summary.md").write_text(report.summary, encoding="utf-8")
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8"
    )
