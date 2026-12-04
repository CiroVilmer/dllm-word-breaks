"""Our own research agent: a local instruct model in an explicit loop over the agent tools
(engineering project phase 4, no paid API).

Loads the agent model on the GPU on its first turn: HUMAN-RUN, ask the group first (the 4090 is
shared). The weights (about 15 GB for the 7B, 3 GB for the 1.5B) load from the local HF cache only;
`--allow-download` lets them download, which needs approval first (AGENTS.md).
Tasks that generate also need the chat server:
    uv run python scripts/serve.py --chat-model fast-dllm-v2-1.5b

Usage:
    uv run python scripts/agent.py run --task TEXT [options]
    uv run python scripts/agent.py eval [--tasks FILE] [--only ID] [options]

A `generate` past the free quota waits for a person: in this terminal (`--approve-via cli`, the
default) or on the web page's Agentes list (`--approve-via web`, through the chat server's
approval queue; no answer within `--approval-timeout-s` is a no). `--yes` approves everything.

Each session writes `<sessions-dir>/<UTC stamp>-<task id or adhoc>/` with `transcript.jsonl`
(every model input and output, tool call and result, token counts), `calls.jsonl` (the tool log)
and `answer.md`. `eval` puts its sessions under `<UTC stamp>-eval/` next to `grades.json`.
Agent numbers are exploratory, never paper results.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from dllm_planners.agents.chat import ChatModel
from dllm_planners.agents.client import DEFAULT_BASE_URL, ServerClient
from dllm_planners.agents.evaluation import grade, load_tasks
from dllm_planners.agents.guards import Limits, always, cli_approval, web_approval
from dllm_planners.agents.loop import AgentLoop, AgentResult
from dllm_planners.agents.tools import Budget, ToolBox
from dllm_planners.agents.transcript import Transcript
from dllm_planners.trace.manifest import ROOT

DEFAULT_SESSIONS = ROOT / "runs" / "agent-sessions"
DEFAULT_TASKS = ROOT / "configs" / "agent_eval" / "tasks.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--base-url", default=DEFAULT_BASE_URL)
    common.add_argument("--model", default="qwen2.5-7b-instruct-ar")
    common.add_argument("--device", default="cuda")
    common.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16"])
    common.add_argument("--max-new-tokens", type=int, default=1024)
    common.add_argument("--sessions-dir", type=Path, default=DEFAULT_SESSIONS)
    common.add_argument("--max-turns", type=int, default=Limits.max_turns)
    common.add_argument("--free-generations", type=int, default=Limits.free_generations)
    common.add_argument("--max-generations", type=int, default=20)
    common.add_argument("--max-gpu-s", type=float, default=600.0)
    common.add_argument("--yes", action="store_true", help="approve every generate (logged)")
    common.add_argument(
        "--approve-via",
        choices=["cli", "web"],
        default="cli",
        help="where a person approves a generate past the free quota: this terminal, or the "
        "Agentes page (needs serve.py with a chat model)",
    )
    common.add_argument("--approval-timeout-s", type=float, default=300.0)
    common.add_argument("--approval-poll-s", type=float, default=1.0)
    common.add_argument(
        "--allow-download",
        action="store_true",
        help="let transformers download missing weights (over 2 GB: ask first, AGENTS.md)",
    )
    run = sub.add_parser("run", parents=[common], help="one session on a free-form task")
    run.add_argument("--task", required=True)
    ev = sub.add_parser("eval", parents=[common], help="graded sessions on known-answer tasks")
    ev.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    ev.add_argument("--only", default=None, help="run one task id")
    return parser


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def _answer_md(task: str, result: AgentResult) -> str:
    return (
        f"# Agent answer\n\n**Task:** {task}\n\n"
        f"**Stop:** {result.stop_reason}; turns {result.turns}; agent tokens "
        f"{result.agent_tokens}; generations {result.generations}\n\n"
        "> Exploratory numbers, never paper results. Not reviewed by a human.\n\n"
        f"{result.answer if result.answer is not None else '_(no answer: stopped by a limit)_'}\n"
    )


def run_session(
    args: argparse.Namespace, task: str, session_dir: Path, model: ChatModel, client: ServerClient
) -> tuple[AgentResult, list[dict]]:
    session_dir.mkdir(parents=True, exist_ok=False)
    toolbox = ToolBox(
        client,
        Budget(max_generations=args.max_generations, max_gpu_s=args.max_gpu_s),
        log_path=session_dir / "calls.jsonl",
    )
    transcript = Transcript(session_dir / "transcript.jsonl")
    limits = Limits(max_turns=args.max_turns, free_generations=args.free_generations)
    if args.yes:
        approve, how = always(True), "yes-flag"
    elif args.approve_via == "web":
        session_id = session_dir.relative_to(args.sessions_dir).as_posix()
        approve = web_approval(
            client, session_id, timeout_s=args.approval_timeout_s, poll_s=args.approval_poll_s
        )
        how = "web"
    else:
        approve, how = cli_approval(), "cli"
    loop = AgentLoop(
        model,
        toolbox,
        limits=limits,
        approve=approve,
        transcript=transcript,
        session_info={"approve": how},
    )
    result = loop.run(task)
    (session_dir / "answer.md").write_text(_answer_md(task, result), encoding="utf-8")
    return result, transcript.events()


def main(argv: list[str] | None = None, *, model: ChatModel | None = None, http=None) -> dict:
    args = build_parser().parse_args(argv)
    if model is None:
        from dllm_planners.agents.hf_chat import HFChatModel

        model = HFChatModel(
            args.model,
            device=args.device,
            dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
            allow_download=args.allow_download,
        )
    client = ServerClient(http) if http is not None else ServerClient.connect(args.base_url)
    if args.command == "run":
        session = args.sessions_dir / f"{_stamp()}-adhoc"
        result, _ = run_session(args, args.task, session, model, client)
        print(f"{result.stop_reason}: {session / 'answer.md'}")
        return {"sessions": [str(session)]}

    tasks = load_tasks(args.tasks)
    if args.only is not None:
        tasks = [t for t in tasks if t.id == args.only]
        if not tasks:
            raise SystemExit(f"no task {args.only!r} in {args.tasks}")
    root = args.sessions_dir / f"{_stamp()}-eval"
    grades, sessions = [], []
    for task in tasks:
        session = root / task.id
        result, events = run_session(args, task.prompt, session, model, client)
        g = grade(task, result, events)
        grades.append({**asdict(g), "passed": g.passed, "stop_reason": result.stop_reason})
        sessions.append(str(session))
        verdict = "PASS" if g.passed else "FAIL"
        print(
            f"{verdict} {task.id}: conclusion={g.conclusion} traceable={g.traceable} "
            f"budget={g.budget} {'; '.join(g.notes)}"
        )
    path = root / "grades.json"
    path.write_text(json.dumps(grades, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"sessions": sessions, "grades": str(path)}


if __name__ == "__main__":
    main()
