"""Simulated users: persona agents chat with the dLLM chat server in rounds (engineering project
phase 5, multi-agent). Exploratory runs for the course, never paper data.

`run` loads the persona model on the GPU on its first message: HUMAN-RUN, ask the group first
(the 4090 is shared). The weights (about 3 GB for the 1.5B default) load from the local HF cache
only; `--allow-download` lets them download, which needs approval first (AGENTS.md). It also needs
the chat server running:
    uv run python scripts/serve.py --chat-model fast-dllm-v2-1.5b

Usage:
    uv run python scripts/personas.py run [--personas FILE] [options]
    uv run python scripts/personas.py load <session>   # recompute load.json; no server, no GPU
    uv run python scripts/personas.py failures <session>... [--chat-dir runs/chat]   # failures.json

Each run writes `<sessions-dir>/<UTC stamp>/` with `personas.jsonl` (every persona message, post,
reply with its server record, warning and end, appended as it happens), `run.json` (config,
personas, models, server info, git, stop reason, missing replies) and `load.json` (queue wait,
batch sizes, throughput). The full traces stay in the server's chat store.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from dllm_planners.agents.chat import ChatModel
from dllm_planners.agents.client import DEFAULT_BASE_URL, ServerClient
from dllm_planners.agents.load import load_metrics
from dllm_planners.agents.orchestrator import Orchestrator, RunBudget
from dllm_planners.agents.personas import load_personas
from dllm_planners.agents.transcript import Transcript
from dllm_planners.runs.config import CO_REVEAL
from dllm_planners.trace.manifest import ROOT, git_info

DEFAULT_SESSIONS = ROOT / "runs" / "persona-sessions"
DEFAULT_CHAT_DIR = ROOT / "runs" / "chat"
DEFAULT_PERSONAS = ROOT / "configs" / "personas" / "starter.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = RunBudget()
    run = sub.add_parser("run", help="one simulated-users run against the chat server")
    run.add_argument("--personas", type=Path, default=DEFAULT_PERSONAS)
    run.add_argument("--base-url", default=DEFAULT_BASE_URL)
    run.add_argument("--persona-model", default="qwen2.5-1.5b-instruct-ar")
    run.add_argument("--device", default="cuda")
    run.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "fp16", "bf16"],
        help="auto picks from the GPU; with --device cpu it means bf16",
    )
    run.add_argument(
        "--swap-models",
        action="store_true",
        help="the persona model and the server's model take turns on the GPU each round, for "
        "two models that do not fit together (the server loads before each round's posts, so "
        "no reply's latency includes the load)",
    )
    run.add_argument("--max-new-tokens", type=int, default=256, help="per persona message")
    run.add_argument("--max-rounds", type=int, default=b.max_rounds)
    run.add_argument("--max-turns-total", type=int, default=b.max_turns_total)
    run.add_argument("--max-wall-s", type=float, default=b.max_wall_s)
    run.add_argument("--max-persona-tokens", type=int, default=b.max_persona_tokens)
    run.add_argument("--wait-timeout-s", type=float, default=b.wait_timeout_s)
    run.add_argument("--think-time-s", type=float, default=b.think_time_s)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument(
        "--planner", default="threshold-prefix", choices=["threshold", "topk", "threshold-prefix"]
    )
    run.add_argument("--tau", type=float, default=0.9)
    run.add_argument("--k", type=int, default=None)
    run.add_argument("--grouping", default=CO_REVEAL)
    run.add_argument("--server-max-new-tokens", type=int, default=128, help="per server reply")
    run.add_argument(
        "--planners",
        type=Path,
        default=None,
        help="YAML list of planners (planner, tau or k, grouping); persona i asks for planner "
        "(i + --planner-offset) mod their number, instead of --planner for everyone",
    )
    run.add_argument("--planner-offset", type=int, default=0)
    run.add_argument("--sessions-dir", type=Path, default=DEFAULT_SESSIONS)
    run.add_argument(
        "--allow-download",
        action="store_true",
        help="let transformers download missing weights (over 2 GB: ask first, AGENTS.md)",
    )
    ld = sub.add_parser("load", help="recompute load.json of a session (no server, no GPU)")
    ld.add_argument("session", type=Path)
    fl = sub.add_parser(
        "failures",
        help="flag every recorded reply with automatic detectors, write <session>/failures.json "
        "(no server, no GPU; needs fetch_dictionaries.py and fetch_lid.py)",
    )
    fl.add_argument("sessions", type=Path, nargs="+")
    fl.add_argument("--chat-dir", type=Path, default=DEFAULT_CHAT_DIR, help="the chat store")
    return parser


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def _settings(args: argparse.Namespace) -> dict:
    settings = {"planner": args.planner, "grouping": args.grouping}
    if args.tau is not None and args.planner != "topk":
        settings["tau"] = args.tau
    if args.k is not None:
        settings["k"] = args.k
    settings["max_new_tokens"] = args.server_max_new_tokens
    return settings


def persona_planners(path: Path, persona_ids: list[str], offset: int = 0) -> dict[str, dict]:
    """persona id -> its planner from a `planners:` YAML list, assigned in rotation: persona i gets
    entry (i + offset) mod n, so runs with offsets 0..n-1 give every persona every planner."""
    import yaml

    planners = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("planners") or []
    if not planners:
        raise SystemExit(f"{path}: no planners listed")
    allowed = {"planner", "tau", "k", "grouping"}
    for entry in planners:
        if not isinstance(entry, dict) or "planner" not in entry or set(entry) - allowed:
            raise SystemExit(f"{path}: each planner needs 'planner' and only {sorted(allowed)}")
    return {
        pid: {"grouping": CO_REVEAL, **planners[(i + offset) % len(planners)]}
        for i, pid in enumerate(persona_ids)
    }


def _dump(path: Path, obj) -> None:
    path.write_text(
        json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def write_load(session: Path) -> dict:
    run = json.loads((session / "run.json").read_text(encoding="utf-8"))
    events = Transcript(session / "personas.jsonl").events()
    metrics = load_metrics(events, wall_s=run["wall_s"], info=run["server"])
    _dump(session / "load.json", metrics)
    return metrics


def write_failures(sessions: list[Path], chat_dir: Path, *, scorers=None) -> dict:
    from dllm_planners.agents.failures import StoreTraces, default_scorers, session_failures

    scorers = scorers or default_scorers()
    traces = StoreTraces(chat_dir)
    out = {}
    for session in sessions:
        failures = session_failures(session, traces, scorers)
        _dump(session / "failures.json", failures)
        c = failures["counts"]
        print(
            f"{session}: {c['flagged']} of {c['scored']} replies flagged {c['by_kind']}; "
            f"{failures['persona_counts']['flagged']} persona echoes"
            + (
                f"; {c['replies'] - c['scored']} without a trace"
                if c["replies"] > c["scored"]
                else ""
            )
        )
        out[str(session)] = c
    return out


def main(
    argv: list[str] | None = None, *, model: ChatModel | None = None, http=None, scorers=None
) -> dict:
    args = build_parser().parse_args(argv)
    if args.command == "failures":
        return write_failures(args.sessions, args.chat_dir, scorers=scorers)
    if args.command == "load":
        write_load(args.session)
        print(args.session / "load.json")
        return {"session": str(args.session)}

    personas = load_personas(args.personas)
    if model is None:
        from dllm_planners.agents.hf_chat import HFChatModel

        model = HFChatModel(
            args.persona_model,
            device=args.device,
            dtype="bf16" if args.device == "cpu" and args.dtype == "auto" else args.dtype,
            max_new_tokens=args.max_new_tokens,
            allow_download=args.allow_download,
        )
    client = ServerClient(http) if http is not None else ServerClient.connect(args.base_url)
    budget = RunBudget(
        max_rounds=args.max_rounds,
        max_turns_total=args.max_turns_total,
        max_wall_s=args.max_wall_s,
        max_persona_tokens=args.max_persona_tokens,
        wait_timeout_s=args.wait_timeout_s,
        think_time_s=args.think_time_s,
    )
    session = args.sessions_dir / _stamp()
    session.mkdir(parents=True, exist_ok=False)
    transcript = Transcript(session / "personas.jsonl")
    settings = _settings(args)
    own = (
        persona_planners(args.planners, [p.id for p in personas], args.planner_offset)
        if args.planners
        else None
    )
    orch = Orchestrator(
        model,
        client,
        personas,
        settings,
        budget=budget,
        transcript=transcript,
        seed=args.seed,
        swap=args.swap_models,
        persona_settings=own,
    )
    result = orch.run()
    describe = getattr(model, "describe", None)
    run = {
        **asdict(result),
        "settings": settings,
        "persona_settings": own,
        "planners_file": str(args.planners) if args.planners else None,
        "planner_offset": args.planner_offset if args.planners else None,
        "budget": asdict(budget),
        "seed": args.seed,
        "swap_models": args.swap_models,
        "personas_file": str(args.personas),
        "personas": [asdict(p) for p in personas],
        "persona_model": describe() if describe else {"model_key": type(model).__name__},
        "server": getattr(orch, "info", {}),
        "base_url": args.base_url,
        "git": git_info(),
        "note": "exploratory simulated-users run for the course, never paper data",
    }
    _dump(session / "run.json", run)
    metrics = write_load(session)
    print(
        f"{result.stop_reason}: {result.rounds} rounds, {metrics['requests']['answered']} replies, "
        f"{len(result.missing)} missing -> {session}"
    )
    return {"session": str(session), "stop_reason": result.stop_reason}


if __name__ == "__main__":
    main()
