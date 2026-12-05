"""Training data for the Nemotron Spanish fine-tune (design §4).

Usage:
    uv run python scripts/ft_data.py prompts --out datasets/ft-es/prompts-v1.jsonl
    uv run python scripts/ft_data.py prompts --out datasets/ft-es/prompts-pilot-v1.jsonl --pilot
        [--seed 0] [--n-general 5000] [--alignment ordered|strict] [--offline]

`prompts` builds the Spanish prompt set (`dllm_planners.training.prompts`): GSM8K-train math
prompts from `Danielbrdz/gsm8k-ES` aligned by content to `openai/gsm8k`, plus Bactrian-X `es`
general prompts, screened against every MGSM test question and every FLORES+ dev / devtest
sentence (es and en), split train / val by duplicate group. `--pilot` writes the pilot subset
(1,200 train + 100 val, proportional by source) of that same deterministic set instead. Next to
`--out` it writes `<stem>.counts.json`: counts by source and reason, splits, parameters, the
pinned revisions and the sha256 of every source file, and a manifest (git SHA, dirty flag,
versions, machine). Sources are read from the HF cache or downloaded at the pinned revisions
(`--offline`: cache only); FLORES+ is gated (HF token in .env). Loads the fastText `lid.176`
model (`scripts/fetch_lid.py`); no GPU. Output goes under datasets/ft-es/ (gitignored): never
commit it.

    uv run python scripts/ft_data.py filter --run runs/<run_id> --dataset PROMPTS_JSONL
        [--out-dir datasets/ft-es] [--tag v1] [--allow-partial]
    uv run python scripts/ft_data.py audit --run runs/<run_id> --dataset PROMPTS_JSONL
        --out-dir datasets/ft-es/audit-v1 --key-dir datasets/ft-es/audit-v1-key [--n 50] [--seed 0]

`filter` turns an AR-mode generation run (`configs/experiments/ft-es-gen.yaml`, model
`nemotron-labs-diffusion-3b-ar`) into `train-<tag>.jsonl` / `val-<tag>.jsonl` with sha256
sidecars (`dllm_planners.training.filter`: too_long, capped, empty, not_spanish, wrong_answer, in
that order) and `filter-<tag>.manifest.json` (counts by source and reason, the input run and its
model revision, input sha256s, git, versions). It refuses a partial run unless `--allow-partial`.
`audit` writes the blinded math-extractor sheet (sheet.csv, INSTRUCTIONS.txt and
audit.manifest.json in `--out-dir`) and key.csv in `--key-dir`, which must be gitignored: the key
un-blinds the sheet; never share or commit it. Both load fastText `lid.176`; no GPU, no model.

    uv run python scripts/ft_data.py audit-score --sheet datasets/ft-es/audit-v1/sheet.csv
        --key datasets/ft-es/audit-v1-key/key.csv
        --manifest datasets/ft-es/audit-v1/audit.manifest.json
        --dataset datasets/ft-es/prompts-v1.jsonl
        --original-sheet datasets/ft-es/audit-v1-original/sheet.csv
        [--max-false-accept-rate 0.10] [--out F.json]

`audit-score` un-blinds a labelled sheet through its key (`training.filter.score_audit`): false
accepts among kept rows (human answer is not the gold), false rejects among `wrong_answer` rows
(human answer is the gold), extraction disagreements, Wilson 95 % intervals, and a verdict for
the data freeze: `incomplete` while a row is unlabelled, `block` above the false-accept rate,
else `pass`. It refuses a key that is not the export's (sha256 in the manifest), stratum counts
that differ from the export's, a sheet row whose question is not the text of the item the key
names, a dataset other than the one the export read, and a labelled row whose question or output
is not the original export's row (the unlabelled sheet, sha256 in the manifest: keep a copy of it
apart from the one being labelled). Its output names row ids only; the key
itself stays private. No GPU, no model.
"""

import argparse
import gzip
import hashlib
import json
import os
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # must run before huggingface_hub reads HF_HOME / HF_TOKEN


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(repo: str, filename: str) -> Path:
    import huggingface_hub

    from dllm_planners.training.prompts import REVISIONS

    path = Path(
        huggingface_hub.hf_hub_download(
            repo, filename, repo_type="dataset", revision=REVISIONS[repo]
        )
    )
    if REVISIONS[repo] not in path.parts:  # the snapshot folder is the commit SHA
        raise RuntimeError(f"{repo}/{filename}: {path} is not the snapshot {REVISIONS[repo]}")
    return path


def _parquet_rows(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": sys.version.split()[0]}
    for pkg in ("dllm-planners", "huggingface_hub", "pyarrow", "fasttext-wheel", "numpy"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def cmd_prompts(out: Path, pilot: bool, seed: int, n_general: int, alignment: str) -> int:
    from dllm_planners.data.benchmarks import hf_file
    from dllm_planners.metrics.lid import get_identifier
    from dllm_planners.trace.manifest import git_info
    from dllm_planners.training import prompts as P

    files: dict[str, Path] = {
        f"{P.GSM_ES}:{P.FILES[P.GSM_ES]}": _fetch(P.GSM_ES, P.FILES[P.GSM_ES]),
        f"{P.GSM_EN}:{P.FILES[P.GSM_EN]}": _fetch(P.GSM_EN, P.FILES[P.GSM_EN]),
        f"{P.BACTRIAN}:{P.FILES[P.BACTRIAN]}": _fetch(P.BACTRIAN, P.FILES[P.BACTRIAN]),
    }
    for fn in P.MGSM_FILES.values():
        files[f"{P.MGSM}:{fn}"] = hf_file(P.MGSM, fn)
    for fn in P.FLORES_FILES.values():
        files[f"{P.FLORES}:{fn}"] = hf_file(P.FLORES, fn)  # gated: GatedAccessError explains

    es_rows = _parquet_rows(files[f"{P.GSM_ES}:{P.FILES[P.GSM_ES]}"])
    en_rows = _parquet_rows(files[f"{P.GSM_EN}:{P.FILES[P.GSM_EN]}"])
    with gzip.open(files[f"{P.BACTRIAN}:{P.FILES[P.BACTRIAN]}"], "rt", encoding="utf-8") as fh:
        bx_rows = json.load(fh)
    mgsm = {
        lang: [r["question"] for r in _parquet_rows(files[f"{P.MGSM}:{fn}"])]
        for lang, fn in P.MGSM_FILES.items()
    }
    flores: dict[str, dict[str, list[str]]] = {}
    for (split, lang), fn in P.FLORES_FILES.items():
        with files[f"{P.FLORES}:{fn}"].open(encoding="utf-8") as fh:
            flores.setdefault(split, {})[lang] = [json.loads(x)["text"] for x in fh if x.strip()]
    banned = P.eval_banned_ngrams(mgsm, flores, flores_n=P.FLORES_N)

    identifier = get_identifier()
    items, counts = P.build_prompts(
        es_rows,
        en_rows,
        bx_rows,
        banned=banned,
        identifier=identifier,
        n_general=n_general,
        seed=seed,
        alignment_mode=alignment,
    )
    full_sha = P.dataset_sha256(items)
    record: dict = {"kind": "ft-es-prompts", "version": "v1", "pilot": pilot}
    if pilot:
        chosen = P.pilot_subset(items, seed=seed)
        record["full_set"] = {"n_items": len(items), "dataset_sha256": full_sha}
        record["pilot_counts"] = {
            s: {src: sum(1 for i in chosen if i.tags == (src, s)) for src in P.SOURCES}
            for s in ("train", "val")
        }
        items = chosen
    out = Path(out)
    P.write_items(items, out)
    record.update(
        {
            "file": out.name,
            "n_items": len(items),
            "dataset_sha256": P.dataset_sha256(items),
            "file_sha256": _sha256(out),
            "counts": counts,
            "banned": {
                "mgsm_questions": {lang: len(v) for lang, v in mgsm.items()},
                "flores_sentences": {
                    s: {lang: len(v) for lang, v in d.items()} for s, d in flores.items()
                },
                "n_ngrams": len(banned),
            },
            "revisions": dict(P.REVISIONS),
            "licenses": dict(P.LICENSES),
            "source_sha256": {key: _sha256(path) for key, path in files.items()},
            "manifest": {
                "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "argv": sys.argv[1:],
                "seed": seed,
                "alignment_mode": alignment,
                "git": git_info(),
                "versions": _versions(),
                "lid": identifier.info(),
                "machine": {"platform": platform.platform(), "processor": platform.processor()},
            },
        }
    )
    counts_path = out.with_name(f"{out.stem}.counts.json")
    counts_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    gsm, bx = counts["by_source"][P.SOURCE_GSM], counts["by_source"][P.SOURCE_BX]
    print(f"{P.SOURCE_GSM}: {gsm['rows']} rows, kept {gsm['kept']}, dropped {gsm['dropped']}")
    print(f"{P.SOURCE_BX}: examined {bx['examined']}, kept {bx['kept']}, dropped {bx['dropped']}")
    print(f"{out}: {len(items)} items, sha256 {record['dataset_sha256']}; counts in {counts_path}")
    if bx["kept"] < bx["requested"]:
        print(f"WARNING: only {bx['kept']} of {bx['requested']} general prompts passed the screens")
    return 0


AR_MODEL_KEY = "nemotron-labs-diffusion-3b-ar"


def _load_inputs(run: Path, dataset: Path) -> tuple[list, dict]:
    """The prompt items, and the provenance block `filter` and `audit` record. Refuses a run of
    another model than the AR key."""
    from dllm_planners.data.io import read_dataset
    from dllm_planners.trace import io as trace_io

    manifest = trace_io.read_manifest(run)
    model = manifest["model"]
    if model["key"] != AR_MODEL_KEY:
        raise SystemExit(
            f"{run}: model {model['key']!r}; training answers come from {AR_MODEL_KEY}"
        )
    items, items_sha = read_dataset(dataset)
    results = hashlib.sha256()  # over "<sample id>  <sha256 of its result.json>" lines, by id
    for path in sorted((run / "samples").glob("*/result.json")):
        results.update(f"{path.parent.name}  {_sha256(path)}\n".encode())
    inputs = {
        "run_id": manifest["run_id"],
        "run_dir": str(run),
        "run_manifest_sha256": _sha256(run / "manifest.json"),
        "run_results_sha256": results.hexdigest(),
        "run_git": manifest.get("git"),
        "run_experiment": manifest.get("experiment"),
        "run_seed": (manifest.get("sampling") or {}).get("seed"),
        "model": {k: model.get(k) for k in ("key", "hf_id", "revision", "stop_ids", "mask_id")},
        "dataset": {
            "path": str(dataset),
            "file_sha256": _sha256(dataset),
            "items_sha256": items_sha,
        },
    }
    return items, inputs


def _manifest(kind: str, inputs: dict, identifier, **extra) -> dict:
    from dllm_planners.trace.manifest import git_info

    return {
        "kind": kind,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "argv": sys.argv[1:],
        "inputs": inputs,
        **extra,
        "git": git_info(),
        "versions": _versions(),
        "lid": identifier.info(),
        "machine": {"platform": platform.platform(), "processor": platform.processor()},
    }


def _write_json(path: Path, obj: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def cmd_filter(run: Path, dataset: Path, out_dir: Path, tag: str, allow_partial: bool) -> int:
    from dllm_planners.metrics.lid import get_identifier
    from dllm_planners.training import filter as F

    items, inputs = _load_inputs(run, dataset)
    manifest_path = out_dir / f"filter-{tag}.manifest.json"
    if manifest_path.exists():
        print(f"{manifest_path} exists; the training files are frozen", file=sys.stderr)
        return 1
    identifier = get_identifier()
    result = F.filter_run(run, items, identifier=identifier)
    counts = result.counts
    if counts["n_missing"] and not allow_partial:
        print(
            f"{run}: {counts['n_missing']} items have no sample (a partial run); "
            "finish the run or pass --allow-partial",
            file=sys.stderr,
        )
        return 1
    paths = F.write_train(result.examples, out_dir, tag=tag)
    files = {
        p.name: {"sha256": F.sha256_file(p), "n_examples": len(p.read_bytes().splitlines())}
        for p in paths
    }
    record = _manifest(
        "ft-es-filter",
        inputs,
        identifier,
        tag=tag,
        allow_partial=allow_partial,
        params={"eos_id": F.EOS_ID, "max_len": F.MAX_LEN, "order": list(F.REASONS)},
        counts=counts,
        files=files,
    )
    _write_json(manifest_path, record)
    for src, c in counts["by_source"].items():
        print(f"{src}: {c['samples']} samples, kept {c['kept']}, rejected {c['rejected']}")
    for name, info in files.items():
        print(f"{out_dir / name}: {info['n_examples']} examples, sha256 {info['sha256']}")
    print(f"manifest: {manifest_path}")
    return 0


def _is_gitignored(folder: Path) -> bool:
    import subprocess

    probe = subprocess.run(
        ["git", "check-ignore", "-q", str(Path(folder).resolve() / "key.csv")],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


def cmd_audit(run: Path, dataset: Path, out_dir: Path, key_dir: Path, n: int, seed: int) -> int:
    from dllm_planners.metrics.lid import get_identifier
    from dllm_planners.training import filter as F

    if not _is_gitignored(key_dir):
        print(f"{key_dir} is not gitignored, and key.csv un-blinds the sheet", file=sys.stderr)
        return 1
    items, inputs = _load_inputs(run, dataset)
    identifier = get_identifier()
    result = F.filter_run(run, items, identifier=identifier)
    pools = {s: len(p) for s, p in F.audit_pools(result.kept, result.rejected).items()}
    sheet, key = F.export_audit(
        result.kept, result.rejected, n=n, seed=seed, out_dir=out_dir, key_dir=key_dir
    )
    drawn = {s: min(n, size) for s, size in pools.items()}
    record = _manifest(
        "ft-es-extractor-audit",
        inputs,
        identifier,
        seed=seed,
        n=n,
        pools=pools,
        drawn=drawn,
        inclusion_probability={s: (drawn[s] / size if size else None) for s, size in pools.items()},
        files={"sheet.csv": F.sha256_file(sheet), "key.csv": F.sha256_file(key)},
        key_path=str(key),
    )
    _write_json(out_dir / "audit.manifest.json", record)
    print(f"{sheet}: {sum(drawn.values())} rows {drawn}; key {key} (never share or commit it)")
    return 0


def cmd_audit_score(
    sheet: Path,
    key: Path,
    manifest: Path,
    dataset: Path,
    original: Path,
    max_rate: float,
    out: Path | None,
) -> int:
    from dllm_planners.data.io import read_dataset
    from dllm_planners.training import filter as F

    if out is not None and out.exists():
        print(f"{out} exists: refusing to overwrite it", file=sys.stderr)
        return 1
    try:
        record = json.loads(manifest.read_text(encoding="utf-8"))
        items, items_sha = read_dataset(dataset)
        want = ((record.get("inputs") or {}).get("dataset") or {}).get("items_sha256")
        if want != items_sha:
            raise ValueError(f"{dataset} is not the dataset this export read ({manifest})")
        report = F.score_audit(
            sheet,
            key,
            max_false_accept_rate=max_rate,
            manifest=record,
            questions={item.id: item.text for item in items},
            original=original,
        )
    except (ValueError, KeyError, OSError) as exc:
        print(f"audit-score: {exc}", file=sys.stderr)
        return 1
    report["inputs"] = {
        "sheet": {"path": str(sheet), "sha256": F.sha256_file(sheet)},
        "key": {"path": str(key), "sha256": F.sha256_file(key)},
        "manifest": {"path": str(manifest), "sha256": F.sha256_file(manifest)},
        "dataset": {"path": str(dataset), "items_sha256": items_sha},
        "original_sheet": {"path": str(original), "sha256": F.sha256_file(original)},
    }
    report["created_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    if out is not None:
        _write_json(out, report)
    for status, st in report["strata"].items():
        what = report["false_meaning"][status]
        rate = "n/a" if st["rate"] is None else f"{st['rate']:.3f}"
        print(
            f"{status}: {st['n_labelled']}/{st['n_rows']} labelled, {what} {st['n_false']} "
            f"(rate {rate}, wilson95 {st['wilson_95']}), extraction disagreements "
            f"{st['n_extraction_disagree']}, no answer {st['n_no_answer']}"
        )
    print(f"verdict: {report['verdict']} (blocks above {max_rate} false accepts among kept)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts", help="build the Spanish training prompt set")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true", help="write the pilot subset instead")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-general", type=int, default=5000)
    p.add_argument(
        "--alignment",
        choices=("ordered", "strict"),
        default="ordered",
        help="math alignment mode (training.prompts.alignment); default ordered",
    )
    p.add_argument("--offline", action="store_true", help="read the HF cache only")
    f = sub.add_parser("filter", help="AR generation run -> train / val files")
    f.add_argument("--run", type=Path, required=True)
    f.add_argument("--dataset", type=Path, required=True, help="the prompt set the run decoded")
    f.add_argument("--out-dir", type=Path, default=ROOT / "datasets" / "ft-es")
    f.add_argument("--tag", default="v1")
    f.add_argument("--allow-partial", action="store_true", help="accept items with no sample")
    a = sub.add_parser("audit", help="blinded sheet of the math extractor's verdicts")
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--dataset", type=Path, required=True)
    a.add_argument("--out-dir", type=Path, required=True, help="sheet.csv (give it to labellers)")
    a.add_argument("--key-dir", type=Path, required=True, help="key.csv (gitignored, never share)")
    a.add_argument("--n", type=int, default=50, help="kept and rejected rows, each")
    a.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("audit-score", help="un-blind a labelled audit sheet and score it")
    s.add_argument("--sheet", type=Path, required=True, help="the labelled sheet.csv")
    s.add_argument("--key", type=Path, required=True, help="its key.csv")
    s.add_argument("--manifest", type=Path, required=True, help="the export's audit.manifest.json")
    s.add_argument("--dataset", type=Path, required=True, help="the prompt set the export read")
    s.add_argument(
        "--original-sheet",
        type=Path,
        required=True,
        help="the unlabelled sheet.csv the export wrote (sha256 in the manifest)",
    )
    s.add_argument(
        "--max-false-accept-rate",
        type=float,
        default=0.10,
        help="block the data freeze above this rate among kept rows (default 0.10)",
    )
    s.add_argument("--out", type=Path, help="write the report as JSON (never overwritten)")
    args = parser.parse_args(argv)
    if args.cmd == "audit-score":
        return cmd_audit_score(
            args.sheet,
            args.key,
            args.manifest,
            args.dataset,
            args.original_sheet,
            args.max_false_accept_rate,
            args.out,
        )
    if args.cmd == "filter":
        return cmd_filter(args.run, args.dataset, args.out_dir, args.tag, args.allow_partial)
    if args.cmd == "audit":
        return cmd_audit(args.run, args.dataset, args.out_dir, args.key_dir, args.n, args.seed)
    if args.offline:  # before huggingface_hub is imported
        os.environ["HF_HUB_OFFLINE"] = "1"
    return cmd_prompts(args.out, args.pilot, args.seed, args.n_general, args.alignment)


if __name__ == "__main__":
    sys.exit(main())
