"""Run a prompt dataset through a grid of models x planner settings x seeds (an experiment spec).

Usage:
    uv run python scripts/bench.py plan configs/experiments/h001-smoke.yaml     # no GPU, no model
        [--check-prompts]                       # also prompt lengths (loads the tokenizer only)
    uv run python scripts/bench.py run configs/experiments/h001-smoke.yaml \
        [--only-model qwen3-0.6b-mdlm] [--only-cell CELL_ID ...] [--max-hours 2] [--limit 5] \
        [--allow-provenance-change] [--no-report] [--allow-shrink]            # decodes on GPU
    uv run python scripts/bench.py status configs/experiments/h001-smoke.yaml
    uv run python scripts/bench.py score configs/experiments/h001-smoke.yaml     # no GPU
    uv run python scripts/bench.py aggregate configs/experiments/h001-smoke.yaml
    uv run python scripts/bench.py report configs/experiments/h001-smoke.yaml    # score + aggregate
    uv run python scripts/bench.py export-annotation configs/experiments/h001-smoke.yaml \
        --flagged 100 --random 100
    uv run python scripts/bench.py rows configs/experiments/<exp>.yaml \
        [--complete-only] [--allow-shrink]                                    # no GPU

`plan` validates every cell before any model loads and estimates the hours; `run` is resumable
(rerun the same command after a crash); `status` prints done / total samples per cell. One run
directory per cell under --runs-dir (default runs/). Code: `dllm_planners.bench`.
A resume refuses to continue a run if the git sha, the dirty flag, the effective dtype, the
GPU name or the torch / transformers version changed since its last session (samples would
mix conditions); --allow-provenance-change records a new session in the manifest and
continues. --limit N keeps a topic-stratified subset (round-robin over the dataset tags).

`score` writes the broken-word rows of every cell to results/<exp>/metrics/<run_id>.jsonl
(`dllm_planners.metrics.broken_words`, provisional definitions); `aggregate` writes
results/<exp>/summary.csv, results/<exp>/paired.csv and results/<exp>/report.json (the one
file the benchmark viewer reads: `dllm_planners.analysis.report`; every metric in it is
provisional and unreviewed) (each cell against its group's
one-token-per-step reference, prompt by prompt: `dllm_planners.analysis.paired`; for Dream the
reference, steps == max_new_tokens, is only the lowest-parallelism cell, not exactly one token
per step), and
`report` runs `score` then `aggregate`. It refuses (exit 1) when a run directory belongs to
another cell, or when the runs on this machine cover fewer samples of a cell than the existing
report.json scored (a fresh or partial clone: runs/ is not committed, results/ is);
--allow-shrink overrides the second rule. A refused or failed finalize never deletes or changes
report.json, summary.csv or paired.csv: it writes results/<exp>/finalize_failed.json, which the
API shows as stale. `run` does the same after the decode (also after a --max-hours stop; a
scoring error is printed and does not change the exit status; --no-report skips it).
`export-annotation` writes a blinded results/<exp>/annotation.csv plus its key
(`dllm_planners.analysis.aggregate`). <exp> is the spec's `name`; --results-dir defaults to
results/.

`rows` writes results/<exp>/items.csv, one row per (cell, item) behind the versioned column list
`dllm_planners.analysis.items.RESULTS_COLUMNS_V0` (a draft contract, not reviewed): it scores task
quality now (lm-eval replay for items with a `task`, chrF++ for FLORES+), reads the
broken_words@2 rows (run `score --metric broken_words@2` first, else those columns are null), and
the analytic cost from the pinned config.json in the HF cache (else null). Only benchmark
datasets (`data/benchmarks.py` names, sha256 checked against their .meta.json) are accepted. It
refuses (exit 1, file untouched) while a cell has no run directory or is partial, or when the
existing items.csv holds rows the new one would lose; --allow-shrink writes the complete cells
only (a partial cell never gets rows). --complete-only does the same for the first reason (a
spec that is intentionally partial, e.g. a cell dropped for the budget): it writes the complete
cells, prints the excluded ones, and still refuses when the existing items.csv would lose rows.
items.csv is gitignored until the team decides whether item rows are committed. No other command
writes or reads items.csv.

`score`, `aggregate` and `export-annotation` take `--metric broken_words@2` (opt-in; the default
is broken_words@1, and `report` / `run` only ever use broken_words@1): es, en, de, fr, ru, bn,
sw and te, with each sample's language from its dataset item
(`dllm_planners.metrics.broken_words_v2`; items in ja, zh or th are skipped and counted, their
word-break columns are null). Its rows
go to results/<exp>/metrics/broken_words@2/, its summary to
results/<exp>/summary_broken_words_v2.csv, its sheet (one language, --lang) to
results/<exp>/annotation_v2_<lang>.csv; it needs the Hunspell dictionaries
(`uv run python scripts/fetch_dictionaries.py`). `score --metric broken_words@2 --tau T
--taus T1,T2` sets the primary Zipf tau and the other tau values stored per row; aggregate and
the sheet can only use those (any other tau needs a rescore).

`score` and `aggregate` also take `--metric language_fidelity@1` and `--metric grammar@1` (opt-in,
Spanish and English, one row per sample, language from the dataset item; no annotation sheet).
`language_fidelity@1` (`dllm_planners.metrics.language_fidelity`): LCB's line-level language check
with fastText lid.176, rows in results/<exp>/metrics/language_fidelity@1/, summary
results/<exp>/summary_language_fidelity.csv (readings strip_math and lcb, subsets all and
same_lang); it needs the model (`uv run python scripts/fetch_lid.py`) and, for IFEval items, the
lm-eval docs (HF datasets cache) to know which ones ask for another response language.
`grammar@1` (`dllm_planners.metrics.grammar`): LanguageTool matches per 100 words of a per-language
category set on a local server (primary set `per_language`, secondary `literal`), rows in
results/<exp>/metrics/grammar@1/, summary results/<exp>/summary_grammar.csv; it needs Java >= 17
and the pinned release (`uv run python scripts/fetch_languagetool.py`).
"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # must run before torch/transformers read HF_HOME

import torch  # noqa: E402

from dllm_planners.bench.execute import BenchError, run  # noqa: E402
from dllm_planners.bench.plan import plan, plan_lines, status_lines  # noqa: E402
from dllm_planners.bench.spec import SpecError, load_spec  # noqa: E402
from dllm_planners.metrics.base import DEFAULT_RESULTS_ROOT  # noqa: E402

V1, V2 = "broken_words@1", "broken_words@2"
LF, GR = "language_fidelity@1", "grammar@1"
LANG_METRICS = (LF, GR)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("plan", "validate the spec and estimate the remaining hours (no model is loaded)"),
        ("run", "decode the missing samples (GPU)"),
        ("status", "done / total samples per cell"),
        ("score", "broken-word rows of every finished sample (no GPU, no model)"),
        ("aggregate", "results/<exp>/summary.csv, paired.csv and report.json from the scored rows"),
        ("report", "score, then aggregate: summary.csv, paired.csv and report.json (no GPU)"),
        ("export-annotation", "blinded annotation sheet of flagged and random words"),
        ("rows", "per-item results rows, results/<exp>/items.csv (no GPU; scores quality)"),
    ):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("spec", type=Path, help="configs/experiments/<exp>.yaml")
        if name in ("score", "aggregate", "report", "export-annotation", "run", "rows"):
            cmd.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_ROOT)
        if name == "rows":
            cmd.add_argument(
                "--complete-only",
                action="store_true",
                help=(
                    "write the rows of the complete cells and list the cells left out (missing "
                    "or partial: a partial cell never gets rows) instead of refusing; still "
                    "refused if the existing items.csv has rows the new file would lose"
                ),
            )
        if name in ("report", "run", "rows"):
            cmd.add_argument(
                "--allow-shrink",
                action="store_true",
                help=(
                    "overwrite results/<exp> even if the runs here cover fewer scored cells or "
                    "samples than the existing report.json (otherwise refused)"
                ),
            )
        if name != "export-annotation":
            cmd.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
        if name in ("score", "aggregate", "export-annotation"):
            choices = (V1, V2) if name == "export-annotation" else (V1, V2, *LANG_METRICS)
            cmd.add_argument(
                "--metric",
                choices=choices,
                default=V1,
                help=f"which scorer (default {V1}; the others are opt-in)",
            )
        if name == "export-annotation":
            cmd.add_argument("--flagged", type=int, required=True, help="OOV or duplicate words")
            cmd.add_argument("--random", type=int, required=True, help="other multi-token words")
            cmd.add_argument("--lang", choices=("es", "en"), help=f"{V2} only: sheet language")
            cmd.add_argument("--tau", type=float, help=f"{V2} only: Zipf tau of the flags")
        if name == "score":
            cmd.add_argument(
                "--tau", type=float, help=f"{V2} only: primary Zipf tau (default its TAU)"
            )
            cmd.add_argument(
                "--taus",
                help=f"{V2} only: comma-separated tau values also stored per row (default TAUS)",
            )
        if name == "rows":
            cmd.add_argument(
                "--datasets-dir",
                type=Path,
                default=None,
                help="where the benchmark .meta.json files are (default: the repo's datasets/)",
            )
        if name == "plan":
            cmd.add_argument(
                "--check-prompts",
                action="store_true",
                help=(
                    "also check every prompt against the model context (Dream: 2048), loading "
                    "only the tokenizer, from the HF cache or the network; `run` always does this"
                ),
            )
        if name == "run":
            cmd.add_argument(
                "--no-report",
                action="store_true",
                help="do not score and aggregate (summary.csv, paired.csv, report.json) after",
            )
            cmd.add_argument("--only-model", help="run only the cells of this model key")
            cmd.add_argument(
                "--only-cell",
                action="append",
                metavar="CELL_ID",
                help=(
                    "run only the cell with this cell_id (as `plan` prints it); repeatable; the "
                    "spec, cell ids and run ids stay the frozen spec's; an unknown id is refused"
                ),
            )
            cmd.add_argument(
                "--max-hours",
                type=float,
                help="stop after the sample in progress once this session has run this long",
            )
            cmd.add_argument(
                "--limit",
                type=int,
                help=(
                    "this session only: decode at most N items of each cell, a topic-stratified "
                    "subset (round-robin over the item tags, in id order); an hf-generate cell "
                    "with batch size B > 1 runs its first ceil(N / B) canonical batches instead: "
                    "the longest prompts (mostly Spanish), not a stratified subset"
                ),
            )
            cmd.add_argument(
                "--allow-provenance-change",
                action="store_true",
                help=(
                    "resume a run even if the git sha, dirty flag, dtype, GPU or torch / "
                    "transformers version changed; the change is recorded in manifest.sessions"
                ),
            )
    return parser


def score(args: argparse.Namespace, spec) -> int:
    from dllm_planners.api.errors import TokenizerUnavailable

    kwargs: dict = {}
    tau, taus = getattr(args, "tau", None), getattr(args, "taus", None)
    metric = getattr(args, "metric", V1)
    if metric != V2 and (tau is not None or taus is not None):
        print(f"score failed: --tau and --taus need --metric {V2}", file=sys.stderr)
        return 1
    if metric == LF:
        from dllm_planners.metrics.language_fidelity import score_experiment
    elif metric == GR:
        from dllm_planners.metrics.grammar import score_experiment
    elif metric == V2:
        from dllm_planners.metrics.broken_words_v2 import score_experiment

        if tau is not None:
            kwargs["tau"] = tau
        if taus is not None:
            try:
                kwargs["taus"] = tuple(float(t) for t in taus.split(",") if t.strip())
            except ValueError:
                print(f"score failed: --taus must be numbers, got {taus!r}", file=sys.stderr)
                return 1
    else:
        from dllm_planners.metrics.broken_words import score_experiment

    try:
        report = score_experiment(
            spec, runs_dir=args.runs_dir, results_root=args.results_dir, **kwargs
        )
    except (ValueError, OSError, TokenizerUnavailable) as err:
        print(f"score failed: {err}", file=sys.stderr)
        return 1
    print(f"scored {len(report.scored)} run(s), {report.n_samples} sample(s)")
    for skipped_lang, n in sorted(getattr(report, "skipped", {}).items()):
        print(f"  skipped {n} sample(s) in {skipped_lang}: no whitespace word boundaries")
    for run_id in report.missing:
        print(f"  no run directory yet: {run_id}")
    for run_id in report.mismatched:
        print(f"  NOT scored, belongs to another cell: {run_id}")
    return 1 if report.mismatched else 0


def analyse(args: argparse.Namespace, spec, parser: argparse.ArgumentParser) -> int:
    from dllm_planners.analysis.aggregate import aggregate, export_annotation
    from dllm_planners.metrics.broken_words import spec_cells

    if args.command == "score":
        return score(args, spec)
    if getattr(args, "metric", V1) == V2:
        return analyse_v2(args, spec, parser)
    if getattr(args, "metric", V1) in LANG_METRICS:
        return analyse_lang(args, spec)
    if args.command == "report":
        from dllm_planners.bench.execute import finalize

        path = finalize(
            spec,
            runs_dir=args.runs_dir,
            results_root=args.results_dir,
            allow_shrink=args.allow_shrink,
            mark_refusal=False,
        )
        return 0 if path else 1
    try:
        if args.command == "aggregate":
            path = aggregate(
                spec.name,
                results_root=args.results_dir,
                cells=spec_cells(spec),
                log=print,
                spec=spec,
                runs_dir=args.runs_dir,
            )
            print(
                f"wrote {path}, {path.with_name('paired.csv')} and {path.with_name('report.json')}"
            )
            return 0
        if args.flagged < 0 or args.random < 0:
            parser.error("--flagged and --random must be >= 0")
        if args.lang is not None or args.tau is not None:
            parser.error(f"--lang and --tau need --metric {V2}")
        path = export_annotation(
            spec.name,
            args.flagged,
            args.random,
            results_root=args.results_dir,
            cells=spec_cells(spec),
        )
    except FileNotFoundError as err:
        print(err, file=sys.stderr)
        return 1
    print(
        f"wrote {path} (labels: see annotation_labels.txt; key: annotation_key.csv; "
        "pool sizes: annotation_pools.csv)"
    )
    return 0


def analyse_v2(args: argparse.Namespace, spec, parser: argparse.ArgumentParser) -> int:
    from dllm_planners.analysis.broken_words_v2 import aggregate_v2, export_annotation_v2
    from dllm_planners.metrics.broken_words import spec_cells
    from dllm_planners.metrics.broken_words_v2 import TAU

    try:
        if args.command == "aggregate":
            path = aggregate_v2(spec.name, results_root=args.results_dir, cells=spec_cells(spec))
            print(f"wrote {path}")
            return 0
        if args.flagged < 0 or args.random < 0:
            parser.error("--flagged and --random must be >= 0")
        if args.lang is None:
            parser.error(f"--lang is required with --metric {V2}")
        path = export_annotation_v2(
            spec.name,
            args.lang,
            args.flagged,
            args.random,
            tau=TAU if args.tau is None else args.tau,
            results_root=args.results_dir,
            cells=spec_cells(spec),
        )
    except (FileNotFoundError, ValueError) as err:
        print(err, file=sys.stderr)
        return 1
    print(f"wrote {path} (key, pool sizes and labels next to it, suffixed _v2_{args.lang})")
    return 0


def rows(args: argparse.Namespace, spec) -> int:
    from dllm_planners.analysis.items import (
        ITEMS_NAME,
        ItemsError,
        build_item_rows,
        excluded_cells,
        shrink_problems,
        write_items_csv,
    )
    from dllm_planners.metrics.base import experiment_dir

    path = experiment_dir(spec.name, args.results_dir) / ITEMS_NAME
    try:
        report = build_item_rows(
            spec,
            runs_dir=args.runs_dir,
            results_root=args.results_dir,
            datasets_dir=args.datasets_dir,
        )
        for warning in report.warnings:
            print(f"  warning: {warning}")
        problems = shrink_problems(report, path, complete_only=args.complete_only)
        if problems and not args.allow_shrink:
            print(
                "rows refused: " + "; ".join(problems) + f"; {path} was left as it was "
                "(--allow-shrink writes the complete cells only)",
                file=sys.stderr,
            )
            return 1
        if not report.rows:
            print("rows failed: no complete cell (nothing written)", file=sys.stderr)
            return 1
        write_items_csv(path, report.rows)
    except (ItemsError, ValueError, KeyError, OSError, NotImplementedError) as err:
        print(f"rows failed: {err}", file=sys.stderr)
        return 1
    print(f"wrote {path}: {len(report.rows)} row(s) from {len(report.cells)} cell(s)")
    if args.complete_only or args.allow_shrink:
        excluded = excluded_cells(report)
        print(f"excluded {len(excluded)} cell(s) (no rows):")
        for line in excluded:
            print(f"  {line}")
    return 0


def analyse_lang(args: argparse.Namespace, spec) -> int:
    """`aggregate --metric language_fidelity@1|grammar@1` (the parser offers no other command)."""
    from dllm_planners.metrics.broken_words import spec_cells

    if args.metric == LF:
        from dllm_planners.analysis.language_fidelity import aggregate_language_fidelity as agg
    else:
        from dllm_planners.analysis.grammar import aggregate_grammar as agg
    try:
        path = agg(spec.name, results_root=args.results_dir, cells=spec_cells(spec))
    except (FileNotFoundError, ValueError) as err:
        print(err, file=sys.stderr)
        return 1
    print(f"wrote {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        spec = load_spec(args.spec)
    except (OSError, SpecError, ValueError) as err:
        parser.error(str(err))
    if args.command == "plan":
        p = plan(spec, runs_dir=args.runs_dir, check_prompts=args.check_prompts)
        print("\n".join(plan_lines(p)))
        return 1 if p.problems else 0
    if args.command == "status":
        print("\n".join(status_lines(plan(spec, runs_dir=args.runs_dir))))
        return 0
    if args.command in ("score", "aggregate", "report", "export-annotation"):
        return analyse(args, spec, parser)
    if args.command == "rows":
        return rows(args, spec)
    if args.limit is not None and args.limit < 1:
        parser.error(f"--limit must be >= 1, got {args.limit}")
    if args.max_hours is not None and args.max_hours < 0:
        parser.error(f"--max-hours must be >= 0, got {args.max_hours}")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    try:
        report = run(
            spec,
            runs_dir=args.runs_dir,
            only_model=args.only_model,
            only_cells=args.only_cell,
            max_hours=args.max_hours,
            limit=args.limit,
            allow_provenance_change=args.allow_provenance_change,
            results_root=None if args.no_report else args.results_dir,
            allow_shrink=args.allow_shrink,
            log=lambda msg: print(msg, flush=True),
        )
    except BenchError as err:
        print(err, file=sys.stderr)
        return 1
    print(f"decoded {report.decoded} sample(s), {report.loads} model load(s), {report.stopped_by}")
    for run_id in report.oom:
        print(f"OUT OF MEMORY: {run_id} (runs/{run_id}/oom.json; skipped until it is removed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
