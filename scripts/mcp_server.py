"""MCP server (stdio) over the agent tools, for Claude Code or any MCP client (spec phase 3).

It needs the local server running with the chat routes:
    uv run python scripts/serve.py --chat-model fast-dllm-v2-1.5b
then register it in Claude Code:
    claude mcp add dllm-tools -- uv run python scripts/mcp_server.py --base-url http://127.0.0.1:8000

Usage:
    uv run python scripts/mcp_server.py [--base-url URL] [--log PATH] [--max-generations N]
        [--max-gpu-s S] [--reset-budget]

Every tool call is logged to `--log` (one JSON line); a restart rebuilds the spent budget from it.
`--reset-budget` starts a new budget (a person's decision): it appends a reset line to the log,
and the generations before it no longer count. The log is kept.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mcp.server import MCPServer

from dllm_planners.agents.client import DEFAULT_BASE_URL, ServerClient
from dllm_planners.agents.mcp_server import build_mcp_server
from dllm_planners.agents.tools import Budget, ToolBox
from dllm_planners.trace.manifest import ROOT

DEFAULT_LOG = ROOT / "runs" / "agent-tools" / "calls.jsonl"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--max-generations", type=int, default=20)
    parser.add_argument("--max-gpu-s", type=float, default=600.0)
    parser.add_argument(
        "--reset-budget",
        action="store_true",
        help="start a new budget: earlier generations in --log no longer count",
    )
    return parser


def main(argv: list[str] | None = None) -> MCPServer:
    args = build_parser().parse_args(argv)
    if args.reset_budget:
        Budget.reset_log(args.log, reason="mcp_server.py --reset-budget")
    budget = Budget.from_log(args.log, args.max_generations, args.max_gpu_s)
    budget.hint = " (a person can restart the MCP server with --reset-budget)"
    toolbox = ToolBox(ServerClient.connect(args.base_url), budget, log_path=args.log)
    server = build_mcp_server(toolbox)
    server.toolbox = toolbox  # for tests and debugging
    server.run("stdio")
    return server


if __name__ == "__main__":
    main()
