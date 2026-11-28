"""Serve the read-only trace API on 127.0.0.1: one process, no model loaded (ADR-0012).

With `--chat-model KEY` it also serves the chat routes under /api/chat (ADR-0015, proposed): one
worker thread decodes the requests with that model, loaded on the first request (on GPU: tell the
group first, the 4090 is shared). Generations are written under `--chat-dir`; open them in the
viewer with `--runs-dir <chat-dir>/runs`. Both Nemotron keys are refused: the chat server caches
one adapter and the Nemotron one keeps the first request's `max_new_tokens`.

Usage:
    uv run python scripts/serve.py [--runs-dir PATH] [--results-dir PATH] [--configs-dir PATH]
        [--datasets-dir PATH] [--port 8000] [--chat-model KEY [--chat-dir PATH]
        [--chat-max-batch N]]

The web app reaches it through the Next.js rewrite /api/:path* (web/next.config.ts).
"""

import argparse
from pathlib import Path

import uvicorn

from dllm_planners.api.app import (
    DEFAULT_CONFIGS_DIR,
    DEFAULT_DATASETS_DIR,
    DEFAULT_RESULTS_DIR,
    DEFAULT_RUNS_DIR,
    create_app,
)

HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--configs-dir", type=Path, default=DEFAULT_CONFIGS_DIR)
    parser.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--chat-model", default=None, help="registry key; enables /api/chat")
    parser.add_argument("--chat-dir", type=Path, default=DEFAULT_RUNS_DIR / "chat")
    parser.add_argument("--chat-max-batch", type=int, default=8)
    parser.add_argument(
        "--agent-sessions-dir", type=Path, default=None, help="default <runs-dir>/agent-sessions"
    )
    parser.add_argument(
        "--persona-sessions-dir",
        type=Path,
        default=None,
        help="default <runs-dir>/persona-sessions",
    )
    return parser


def build_chat_service(model_key: str, chat_dir: Path, max_batch: int):
    """The chat service with its worker started. Loads no model: the backend loads on the first
    request."""
    from dllm_planners.runs.profiles import PROFILES
    from dllm_planners.serving.backend import HarnessBackend, nemotron_refusal
    from dllm_planners.serving.service import ChatService
    from dllm_planners.serving.store import ServerStore
    from dllm_planners.serving.worker import Worker

    if model_key not in PROFILES:
        raise SystemExit(f"--chat-model must be one of {', '.join(PROFILES)}, got {model_key!r}")
    refusal = nemotron_refusal(model_key)
    if refusal is not None:
        raise SystemExit(f"--chat-model: {refusal}")
    store = ServerStore(chat_dir)
    worker = Worker(HarnessBackend(model_key), store, max_batch=max_batch)
    worker.start()
    return ChatService(worker, store, model_key)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    # One process: the default of a single worker. The app object is passed directly, so
    # uvicorn runs no more than one copy of it.
    chat = None
    if args.chat_model is not None:
        chat = build_chat_service(args.chat_model, args.chat_dir, args.chat_max_batch)
    app = create_app(
        args.runs_dir,
        results_dir=args.results_dir,
        configs_dir=args.configs_dir,
        datasets_dir=args.datasets_dir,
        chat=chat,
        chat_dir=args.chat_dir,
        agent_sessions_dir=args.agent_sessions_dir,
        persona_sessions_dir=args.persona_sessions_dir,
    )
    try:
        uvicorn.run(app, host=HOST, port=args.port, log_level="info")
    finally:
        if chat is not None:
            chat.worker.stop()


if __name__ == "__main__":
    main()
