"""Serve the read-only trace API on 127.0.0.1: one process, no model loaded (ADR-0012).

Usage:
    uv run python scripts/serve.py [--runs-dir PATH] [--port 8000]

The web app reaches it through the Next.js rewrite /api/:path* (web/next.config.ts).
"""

import argparse
from pathlib import Path

import uvicorn

from dllm_planners.api.app import DEFAULT_RUNS_DIR, create_app

HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    # One process: the default of a single worker. The app object is passed directly, so
    # uvicorn runs no more than one copy of it.
    uvicorn.run(create_app(args.runs_dir), host=HOST, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
