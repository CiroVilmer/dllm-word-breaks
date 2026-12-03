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
    args = parser.parse_args(argv)
    if args.offline:  # before huggingface_hub is imported
        os.environ["HF_HUB_OFFLINE"] = "1"
    return cmd_prompts(args.out, args.pilot, args.seed, args.n_general, args.alignment)


if __name__ == "__main__":
    sys.exit(main())
