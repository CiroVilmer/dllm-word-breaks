"""Build the benchmark datasets (MGSM, IFEval, MMLU-ProX-Lite, FLORES+) and check prompt lengths.

Usage:
    uv run python scripts/build_benchmarks.py build [NAME ...] [--offline] [--check]
    uv run python scripts/build_benchmarks.py lengths [NAME ...] [--json PATH]
    uv run python scripts/build_benchmarks.py subsample SOURCE --pairs N --seed S --out OUT.jsonl

NAME is one of mgsm-cot-0shot, mgsm-cot-8shot, mgsm11-cot-0shot (MGSM in its 11 languages, same
pairs and split as mgsm-cot-0shot), ifeval, mmluprox-lite-cot-0shot,
flores-plus-devtest (default: all). `build` downloads the pinned dataset revisions (or reads them
from the HF cache; `--offline` forbids the network) and writes, per NAME, `<NAME>-v1.jsonl`, its
`-pilot` / `-main` splits and subsamples, and `<NAME>-v1.meta.json` (revisions, licenses, prompt
choice, deviations, split seed and pair keys, the sha256 of every file) under datasets/.
FLORES+ is gated and its card asks not to re-host it where crawlers can reach it: its JSONL files
go to datasets/gated/ (gitignored) and only its metadata is committed. Without access to it, a
run with no NAME skips it with a SKIPPED line (so everything else still builds or checks), and a
run that names it fails with how to request access. `--check` writes nothing
and exits 1 unless the rebuild reproduces the sha256 recorded in each metadata file (how anyone
with FLORES+ access verifies their copy). `lengths` prints prompt-token statistics per model x
benchmark x language with the chat template (tokenizers only, no weights) and the items whose
prompt + cap exceeds the model's context. `subsample` writes N es/en pairs of a built file drawn
at random with seed S (`benchmarks.random_pairs`) and a `.meta.json` beside it (source sha256,
seed, pair keys); it never overwrites a different file. Code: `dllm_planners.data.benchmarks`,
`dllm_planners.data.prompt_lengths`.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # must run before huggingface_hub / datasets read HF_HOME

DATASETS = ROOT / "datasets"
GATED_DIR = DATASETS / "gated"
AUTHOR_SUBSAMPLE = "scripts/build_benchmarks.py subsample"

# model key, pairs_with (AR only), shown as
LENGTH_MODELS = [
    ("fast-dllm-v2-7b", None),
    ("dream-7b-instruct", None),
    ("llada-8b-instruct", None),
    ("llama-3-8b-instruct-ar", "llada-8b-instruct"),
]
# Qwen2.5-7B-Instruct reads its paired dLLM's ids (prompt source dllm-ids), so its counts are
# those of fast-dllm-v2-7b and dream-7b-instruct; only its context limit differs (32768).


def meta_path(name: str) -> Path:
    from dllm_planners.data.benchmarks import VERSION

    return DATASETS / f"{name}-{VERSION}.meta.json"


def cmd_build(names: list[str], check: bool, explicit: bool) -> int:
    """`explicit`: the names were given. A gated benchmark without access then fails; with the
    default (all) names it is skipped with a warning, so a clone without FLORES+ access can still
    build or check everything it is allowed to read."""
    from dllm_planners.data import benchmarks as bm

    failed = False
    for name in names:
        try:
            bench = bm.BUILDERS[name]()
        except bm.GatedAccessError as err:
            if explicit:
                print(f"{name}: ERROR: {err}", file=sys.stderr)
                failed = True
            else:
                print(f"{name}: SKIPPED, NOT {'checked' if check else 'built'}: {err}")
            continue
        out_dir = GATED_DIR if bench.gated else DATASETS
        if check:
            with tempfile.TemporaryDirectory() as tmp:
                meta = bm.write_benchmark(bench, Path(tmp))
            recorded = json.loads(meta_path(name).read_text(encoding="utf-8"))
            same = {f: i["sha256"] for f, i in meta["files"].items()} == {
                f: i["sha256"] for f, i in recorded["files"].items()
            }
            print(f"{name}: {'reproduced' if same else 'DIFFERS from'} {meta_path(name).name}")
            failed |= not same
            continue
        meta = bm.write_benchmark(bench, out_dir)
        bm.write_metadata(meta, meta_path(name))
        for fname, info in meta["files"].items():
            rel = (out_dir / fname).relative_to(ROOT).as_posix()
            print(f"{rel}: {info['n_items']} items, {info['bytes']} bytes, sha256 {info['sha256']}")
    return 1 if failed else 0


def find_dataset(name: str) -> Path:
    from dllm_planners.data.benchmarks import file_name

    for folder in (DATASETS, GATED_DIR):
        path = folder / file_name(name)
        if path.is_file():
            return path
    raise FileNotFoundError(f"{file_name(name)} not built (run `build {name}` first)")


def cmd_lengths(names: list[str], json_out: Path | None) -> int:
    from dllm_planners.data.io import read_dataset
    from dllm_planners.data.prompt_lengths import (
        CAPS,
        CONTEXT_LIMITS,
        NOT_RUN,
        length_stats,
        model_counter,
    )

    datasets = {name: read_dataset(find_dataset(name))[0] for name in names}
    rows = []
    print("model | benchmark | lang | n | median | p95 | max | cap | context | over")
    for model, pair in LENGTH_MODELS:
        count = model_counter(model, pair)
        for name, items in datasets.items():
            cap, context = CAPS[name], CONTEXT_LIMITS[model]
            for s in length_stats(items, count, cap, context):
                note = " (not run)" if (name, model) in NOT_RUN else ""
                print(
                    f"{model}{note} | {name} | {s.lang} | {s.n} | {s.median:g} | {s.p95:.1f} | "
                    f"{s.max} | {cap} | {context} | {len(s.over)}"
                )
                rows.append(
                    {
                        "model": model,
                        "pairs_with": pair,
                        "benchmark": name,
                        "run": (name, model) not in NOT_RUN,
                        "lang": s.lang,
                        "n": s.n,
                        "median": s.median,
                        "p95": s.p95,
                        "max": s.max,
                        "cap": cap,
                        "context": context,
                        "over": list(s.over),
                    }
                )
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0


def subsample_meta_path(out: Path) -> Path:
    return out.with_name(out.name.removesuffix(".jsonl") + ".meta.json")


def cmd_subsample(source: Path, n_pairs: int, seed: int, out: Path) -> int:
    """Write `n_pairs` random pairs (seed `seed`) of the built file `source` to `out`, with a
    `.meta.json` beside it. Refuses a different existing `out` (rerunning with the same arguments
    is a no-op, so a resumed run can call it again). A FLORES+ source must write under
    datasets/gated/ (its text must not be committed)."""
    from dllm_planners.data import benchmarks as bm
    from dllm_planners.data.io import canonical_bytes, dataset_sha256, read_dataset

    if out.suffix != ".jsonl":
        print(f"ERROR: --out must end in .jsonl: {out}", file=sys.stderr)
        return 1
    if source.resolve().is_relative_to(GATED_DIR) and not out.resolve().is_relative_to(GATED_DIR):
        print(f"ERROR: a gated source must write under {GATED_DIR}: {out}", file=sys.stderr)
        return 1
    items, source_sha = read_dataset(source)
    chosen = bm.random_pairs(items, n_pairs, seed)
    data = canonical_bytes(chosen)
    if out.is_file() and out.read_bytes() != data:
        print(f"ERROR: {out} exists with different contents; not overwritten", file=sys.stderr)
        return 1

    def rel(path: Path) -> str:
        path = path.resolve()
        return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)

    meta = {
        "name": out.name.removesuffix(".jsonl"),
        "status": "draft, not reviewed by a human",
        "built_by": AUTHOR_SUBSAMPLE,
        "source": rel(source),
        "source_sha256": source_sha,
        "seed": seed,
        "n_pairs": n_pairs,
        "method": (
            "random.Random(seed).sample(sorted pair keys of the source, n_pairs); both languages "
            "of each drawn pair, in id order"
        ),
        "pairs": sorted({i.pair for i in chosen if i.pair}),
        "sha256": dataset_sha256(chosen),
        "n_items": len(chosen),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    bm.write_metadata(meta, subsample_meta_path(out))
    print(
        f"{rel(out)}: {len(chosen)} items ({n_pairs} pairs of {rel(source)}, seed {seed}), "
        f"sha256 {meta['sha256']}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("names", nargs="*", default=[])
    b.add_argument("--offline", action="store_true", help="read the HF cache only")
    b.add_argument("--check", action="store_true", help="verify the recorded sha256, write nothing")
    ln = sub.add_parser("lengths")
    ln.add_argument("names", nargs="*", default=[])
    ln.add_argument("--json", type=Path, default=None)
    ss = sub.add_parser("subsample", help="seeded random pairs of a built file")
    ss.add_argument("source", type=Path)
    ss.add_argument("--pairs", type=int, required=True)
    ss.add_argument("--seed", type=int, required=True)
    ss.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.cmd == "subsample":
        return cmd_subsample(args.source, args.pairs, args.seed, args.out)
    if args.cmd == "build" and args.offline:  # before huggingface_hub / datasets are imported
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    from dllm_planners.data.benchmarks import BUILDERS

    names = list(args.names) or list(BUILDERS)
    unknown = [n for n in names if n not in BUILDERS]
    if unknown:
        parser.error(f"unknown benchmark(s): {', '.join(unknown)}")
    if args.cmd == "build":
        return cmd_build(names, args.check, explicit=bool(args.names))
    return cmd_lengths(names, args.json)


if __name__ == "__main__":
    sys.exit(main())
