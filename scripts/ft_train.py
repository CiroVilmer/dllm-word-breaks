"""Train one arm of the Spanish LoRA fine-tune of Nemotron-Labs-Diffusion-3B (plan Task 7).

    uv run python scripts/ft_train.py --arm m1|m2 --data datasets/ft-es/train-<tag>.jsonl \
        --out artifacts/ft-es/<run> [--val-data PATH] [--lr F] [--max-steps N] \
        [--micro-batch N] [--max-grad-norm F | --no-grad-clip] [--stop-at HH:MM] [--resume]

GPU job: human-run, ask the group first. Loads the base model (bf16, CUDA) from the local HF
cache; the data files are checked against their sha256 sidecars. Writes manifest.json, log.jsonl,
the checkpoints ckpt-p25..p100 and the resumable snapshot under state/ (training/trainer.py).

SIGTERM (the lab's 07:00 cut) or SIGINT, and `--stop-at`, stop at the next micro-batch boundary:
the partial accumulation is dropped, the last completed step is saved, and the exit code is 3.
Continue with the same arguments plus `--resume`. Exit code 4: a non-finite loss or gradient
stopped the run. Exit code 0 also when the run diverged (the summary says so; S1's LR rule is
applied by a human).
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # must run before huggingface_hub reads HF_HOME / HF_TOKEN


def main(argv: list[str] | None = None) -> int:
    from dllm_planners.training.trainer import (
        EXIT_NONFINITE,
        EXIT_STOPPED,
        TrainConfig,
        train,
    )

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", required=True, choices=["m1", "m2"])
    ap.add_argument("--data", required=True, type=Path, help="train-<tag>.jsonl")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--val-data", type=Path, help="default: the sibling val-<tag>.jsonl")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-steps", type=int, help="the horizon in optimizer updates")
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--max-grad-norm", type=float, default=1.0, help="L2 clip (default 1.0)")
    ap.add_argument("--no-grad-clip", action="store_true", help="no gradient clipping")
    ap.add_argument("--stop-at", help="HH:MM local time: stop gracefully (exit 3)")
    ap.add_argument("--resume", action="store_true", help="continue from out/state/LATEST")
    args = ap.parse_args(argv)

    cfg = TrainConfig(
        arm=args.arm,
        data=args.data,
        out_dir=args.out,
        val_data=args.val_data,
        lr=args.lr,
        max_steps=args.max_steps,
        micro_batch=args.micro_batch,
        max_grad_norm=None if args.no_grad_clip else args.max_grad_norm,
        stop_at=args.stop_at,
        resume=args.resume,
    )
    stop = threading.Event()

    def request_stop(signum, _frame):
        print(f"signal {signum}: stopping at the next micro-batch boundary", file=sys.stderr)
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    summary = train(cfg, stop=stop)
    print(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in asdict(summary).items()}))
    if summary.nonfinite:
        return EXIT_NONFINITE
    if summary.stopped:
        return EXIT_STOPPED
    return 0


if __name__ == "__main__":
    sys.exit(main())
