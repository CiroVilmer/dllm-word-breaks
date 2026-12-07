"""Speed, quality and output-identity reader of `ft_diagnostics.py timing --config` outputs
(ft-es speed plan, phase 3). CPU only: no model, no GPU (the tokenizer is loaded, tokenizer only,
to decode outputs for the answer extractor).

Usage:
    uv run python scripts/speed_report.py --timing runs/speed/ft-es-phase2/b32.csv \
        --dataset datasets/mgsm-cot-0shot-v1-main.jsonl --out-dir results/ft-es/speed/phase2-b32 \
        [--reference-config ID] [--pair A B ...] [--reference-run RUN_DIR] \
        [--stop-ids 11] [--n-resamples 10000] [--seed 0]

Reads the timing CSV, `<stem>-manifest.json` and the per-(pass, config) JSONLs it names, and writes
to `--out-dir`: `speed.csv` (per config: total seconds, seconds per sample, ratio to the reference
config, peak memory, per pass and the mean over passes), `quality.csv` (per pass and config:
accuracy, tokens per forward, NFE per answer, cap hits, empty outputs, content tokens, batch
forwards, each with a marginal 95 % CI), `differences.csv` (paired differences with 95 % CIs for
each config against its fixed comparator, per pass), `pairs.csv` (time ratio, identical outputs
and the first-difference summary per pair and pass, plus the time ratio of the pass means),
`repeatability.csv` (pass p against pass 1 of the same config), `first_diff_items.csv` (the first
differing position of every differing item), `items.csv` (per pass, config and item),
`reference_run.csv` with `--reference-run`, `summary.md` and `manifest.json` (inputs' sha256, git,
seed, resamples, pairs). `--reference-config` (default: M0 peft-fp32 all/keep when present, else
the first config) is the speed ratio's denominator; `--pair A B` adds a comparison of config A
against config B. `--stop-ids` defaults to Nemotron's stop id and is required for other models.
Refuses (exit 1, nothing written) inconsistent or incomplete inputs (`SpeedReportError`), a
dataset that is not MGSM, a dataset whose sha256 its meta file does not record, and a dataset
other than the one the timing job recorded (its `spec.dataset_sha256`; for a manifest without
it, the local spec file must exist with the recorded sha256 and name that dataset), and models
whose registry `hf_id` or revision differs from the recorded `provenance.models` (the tokenizer
would not be the job's). Definitions:
`dllm_planners.analysis.speed_report`. Not reviewed by a human.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # must run before huggingface_hub reads HF_HOME / HF_TOKEN

from dllm_planners.analysis import speed_report as S  # noqa: E402


def _nemotron_family(model: str) -> bool:
    from dllm_planners.models.registry import get_entry

    return model == S.BASE_MODEL or get_entry(model).get("adapter_of") == S.BASE_MODEL


def _default_stop_ids(run: S.TimingRun) -> list[int]:
    if not all(_nemotron_family(c.model) for c in run.configs):
        raise S.SpeedReportError("--stop-ids is required for models outside Nemotron's family")
    from dllm_planners.models.nemotron import STOP_ID

    return [STOP_ID]


def _find_spec(recorded: str) -> Path | None:
    """The spec file the manifest names: as recorded, else relative to the repo root."""
    path = Path(recorded)
    for candidate in (path, ROOT / path):
        if path.name and candidate.is_file():
            return candidate
    return None


def _spec_cell_ids(path: Path, dataset_sha: str) -> dict[str, list[str]]:
    """Model key -> the bench cell ids of the spec at `path`, computed with the scoring dataset's
    sha256 in place of the one of the dataset the spec names (a cell id hashes it)."""
    from dataclasses import replace

    from dllm_planners.bench.spec import expand, load_spec

    spec = replace(load_spec(path), dataset_sha=dataset_sha)
    ids: dict[str, list[str]] = {}
    for cell in expand(spec):
        ids.setdefault(cell.model, []).append(cell.cell_id)
    return ids


def _check_dataset(path: Path, run: S.TimingRun) -> tuple[dict[str, Any], dict[str, Any]]:
    """(item id -> gold answer, dataset record for the manifest). The dataset is verified against
    what the timing job recorded (`S.check_dataset_identity`)."""
    from dllm_planners.analysis.items import check_dataset_meta, dataset_condition
    from dllm_planners.data.io import read_dataset

    bench = dataset_condition(path.stem)[0]
    if bench != "mgsm":
        raise S.SpeedReportError(f"{path.name}: benchmark {bench!r}; the reader scores MGSM only")
    items, sha = read_dataset(path)
    check_dataset_meta(path.stem, sha, datasets_dir=path.parent)
    check = S.check_dataset_identity(
        run.manifest.get("spec"),
        sha,
        find_spec=_find_spec,
        spec_cell_ids=_spec_cell_ids,
        recorded_cell_ids=run.manifest.get("cell_ids"),
    )
    record: dict[str, Any] = {"path": str(path), "sha256": sha, "spec_check": check}
    return {i.id: i.answer for i in items}, record


def _decoder(
    run: S.TimingRun,
    *,
    get_entry: Callable[[str], Mapping[str, Any]] | None = None,
    load: Callable[[str, Mapping[str, Any]], Any] | None = None,
) -> S.DecodeText:
    """The text decoder over the registry's tokenizers, after checking that each model's registry
    entry is the `hf_id` and revision the timing job recorded (`S.check_tokenizer_identity`)."""
    if get_entry is None:
        from dllm_planners.models.registry import get_entry as registry_entry

        get_entry = registry_entry
    if load is None:
        from dllm_planners.runs.config import default_tokenizer_loader

        load = default_tokenizer_loader
    models = sorted({c.model for c in run.configs})
    # One registry lookup per model: the entry that is validated is the entry whose tokenizer
    # decodes, so a registry change after the check cannot mix tokenizer revisions.
    entries = {m: dict(get_entry(m)) for m in models}
    S.check_tokenizer_identity(run.manifest, models, entries.__getitem__)
    tokenizers: dict[tuple[str, str], Any] = {}  # models that share an entry share a tokenizer

    def decode(model: str, ids: Sequence[int]) -> str:
        entry = entries[model]
        key = (entry["hf_id"], entry["revision"])
        if key not in tokenizers:
            tokenizers[key] = load(model, entry)
        return tokenizers[key].decode(list(ids), clean_up_tokenization_spaces=False)

    return decode


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--timing", type=Path, required=True, help="the timing CSV (--out of timing)")
    ap.add_argument("--dataset", type=Path, required=True, help="the MGSM dataset JSONL")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--reference-config", help="config id of the speed ratio's denominator")
    ap.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"))
    ap.add_argument("--reference-run", type=Path, help="a stored bench run directory")
    ap.add_argument("--stop-ids", type=int, nargs="+")
    ap.add_argument("--n-resamples", type=int, default=S.N_RESAMPLES)
    ap.add_argument("--seed", type=int, default=S.SEED)
    args = ap.parse_args(argv)
    if args.n_resamples < 1:
        ap.error("--n-resamples must be >= 1")
    try:
        run = S.load_timing(args.timing)
        stop_ids = args.stop_ids or _default_stop_ids(run)
        answers, dataset = _check_dataset(args.dataset, run)
        report = S.build_report(
            run,
            answers,
            _decoder(run),
            stop_ids=stop_ids,
            reference_config=args.reference_config,
            explicit_pairs=[tuple(p) for p in args.pair],
            reference_run=args.reference_run,
            n_resamples=args.n_resamples,
            seed=args.seed,
        )
    except (S.SpeedReportError, ValueError) as err:
        print(f"refused: {err}", file=sys.stderr)
        return 1

    from dllm_planners.trace.manifest import git_info

    manifest = {
        "kind": "speed-report",
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "argv": list(argv) if argv is not None else sys.argv[1:],
        "git": git_info(),
        "inputs": {
            "timing": [{"path": str(p), "sha256": S.sha256_file(p)} for p in run.files],
            "timing_git": run.manifest.get("git"),
            "timing_spec": run.manifest.get("spec"),
            "dataset": dataset,
        },
        **report.meta,
        "outputs": sorted([*report.tables, "summary.md"]),
        "reviewed_by_human": False,
    }
    S.write_report(report, args.out_dir, manifest)
    print(f"wrote {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
