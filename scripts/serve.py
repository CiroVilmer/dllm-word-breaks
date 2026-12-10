"""Serve the read-only trace API on 127.0.0.1: one process, no model loaded (ADR-0012).

With `--chat-model KEY` it also serves the chat routes under /api/chat (ADR-0015, proposed): one
worker thread decodes the requests with that model, loaded on the first request (on GPU: tell the
group first, the 4090 is shared). Generations are written under `--chat-dir`; open them in the
viewer with `--runs-dir <chat-dir>/runs`. Both Nemotron keys are refused: the chat server caches
one adapter and the Nemotron one keeps the first request's `max_new_tokens`.

With `--chat-stub` it serves the same chat routes over a CPU stand-in for Fast-dLLM v2
(`serving/stub.py`): the real tokenizer from the local HF cache, the real batched loop, and noise
made of word tokens instead of a model. For trying the chat page in a browser with no GPU; its
chats go to `runs/chat-stub` and are never data.

Usage:
    uv run python scripts/serve.py [--runs-dir PATH] [--results-dir PATH] [--configs-dir PATH]
        [--datasets-dir PATH] [--port 8000]
        [--chat-model KEY | --chat-stub [--chat-stub-delay-ms MS]]
        [--chat-dir PATH] [--chat-max-batch N]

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
DEFAULT_CHAT_DIR = DEFAULT_RUNS_DIR / "chat"
STUB_CHAT_DIR = DEFAULT_RUNS_DIR / "chat-stub"
STUB_MODEL_KEY = "fast-dllm-v2-1.5b"  # the stub stands in for it: same tokenizer and loop


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--configs-dir", type=Path, default=DEFAULT_CONFIGS_DIR)
    parser.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    chat = parser.add_mutually_exclusive_group()
    chat.add_argument("--chat-model", default=None, help="registry key; enables /api/chat")
    chat.add_argument(
        "--chat-stub",
        action="store_true",
        help="enables /api/chat over a CPU stub (no weights, noise text, for the web page)",
    )
    parser.add_argument(
        "--chat-stub-delay-ms", type=float, default=60.0, help="sleep per stub forward"
    )
    parser.add_argument("--chat-dir", type=Path, default=DEFAULT_CHAT_DIR)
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


def chat_dir_for(args: argparse.Namespace) -> Path:
    """`--chat-dir`, or `runs/chat-stub` for a stub left on the default, so stub noise never
    mixes with real chats."""
    if args.chat_stub and args.chat_dir == DEFAULT_CHAT_DIR:
        return STUB_CHAT_DIR
    return args.chat_dir


def stub_backend(delay_s: float):
    """The CPU stub behind the real backend. The tokenizer comes from the local HF cache only."""
    import transformers

    from dllm_planners.models.registry import get_entry
    from dllm_planners.serving.backend import HarnessBackend
    from dllm_planners.serving.stub import stub_loader

    entry = get_entry(STUB_MODEL_KEY)
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            entry["hf_id"],
            revision=entry["revision"],
            trust_remote_code=entry.get("trust_remote_code", False),
            local_files_only=True,
        )
    except OSError as exc:
        raise SystemExit(
            f"--chat-stub needs the {entry['hf_id']} tokenizer in the local HF cache: {exc}"
        ) from exc
    mask_id = int(entry["mask_token_id"])
    loader = stub_loader(
        tokenizer,
        mask_id=mask_id,
        stop_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
        pad_id=tokenizer.pad_token_id,
        vocab=max(len(tokenizer), mask_id + 1),
        delay_s=delay_s,
    )
    return HarnessBackend(STUB_MODEL_KEY, loader=loader)


def build_chat_service(
    model_key: str, chat_dir: Path, max_batch: int, *, backend=None, stub: bool = False
):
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
    worker = Worker(backend or HarnessBackend(model_key), store, max_batch=max_batch)
    worker.start()
    return ChatService(worker, store, model_key, stub=stub)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    # One process: the default of a single worker. The app object is passed directly, so
    # uvicorn runs no more than one copy of it.
    chat = None
    chat_dir = chat_dir_for(args)
    if args.chat_model is not None:
        chat = build_chat_service(args.chat_model, chat_dir, args.chat_max_batch)
    elif args.chat_stub:
        backend = stub_backend(args.chat_stub_delay_ms / 1000)
        chat = build_chat_service(
            STUB_MODEL_KEY, chat_dir, args.chat_max_batch, backend=backend, stub=True
        )
    app = create_app(
        args.runs_dir,
        results_dir=args.results_dir,
        configs_dir=args.configs_dir,
        datasets_dir=args.datasets_dir,
        chat=chat,
        chat_dir=chat_dir,
        agent_sessions_dir=args.agent_sessions_dir,
        persona_sessions_dir=args.persona_sessions_dir,
        warm_chat_stats=True,  # score the chat store's replies per planner in the background
    )
    try:
        uvicorn.run(app, host=HOST, port=args.port, log_level="info")
    finally:
        if chat is not None:
            chat.worker.stop()


if __name__ == "__main__":
    main()
