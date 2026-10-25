"""Run a prompt dataset through a grid of models x planner settings x seeds (an experiment spec).

Usage:
    uv run python scripts/bench.py plan configs/experiments/h001-smoke.yaml     # no GPU, no model
        [--check-prompts]                       # also prompt lengths (loads the tokenizer only)
    uv run python scripts/bench.py run configs/experiments/h001-smoke.yaml \
        [--only-model qwen3-0.6b-mdlm] [--max-hours 2] [--limit 5]           # decodes on GPU
    uv run python scripts/bench.py status configs/experiments/h001-smoke.yaml

`plan` validates every cell before any model loads and estimates the hours; `run` is resumable
(rerun the same command after a crash); `status` prints done / total samples per cell. One run
directory per cell under --runs-dir (default runs/). Code: `dllm_planners.bench`.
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("plan", "validate the spec and estimate the remaining hours (no model is loaded)"),
        ("run", "decode the missing samples (GPU)"),
        ("status", "done / total samples per cell"),
    ):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("spec", type=Path, help="configs/experiments/<exp>.yaml")
        cmd.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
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
            cmd.add_argument("--only-model", help="run only the cells of this model key")
            cmd.add_argument(
                "--max-hours",
                type=float,
                help="stop after the sample in progress once this session has run this long",
            )
            cmd.add_argument(
                "--limit",
                type=int,
                help="this session only: decode at most the first N items of each cell",
            )
    return parser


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
            max_hours=args.max_hours,
            limit=args.limit,
            log=lambda msg: print(msg, flush=True),
        )
    except BenchError as err:
        print(err, file=sys.stderr)
        return 1
    print(f"decoded {report.decoded} sample(s), {report.loads} model load(s), {report.stopped_by}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
