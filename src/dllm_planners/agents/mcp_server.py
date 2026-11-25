"""The agent tools as an MCP server (`mcp` v2): one MCP tool per `tools.TOOLS` entry, same name,
description and arguments, each running `ToolBox.call`. Claude Code (or any MCP client) is then an
agent over the local dLLM server. Launcher: `scripts/mcp_server.py` (stdio)."""

from __future__ import annotations

import inspect
from typing import Any

from mcp.server import MCPServer

from dllm_planners.agents.tools import TOOLS, ToolBox, ToolSpec

INSTRUCTIONS = (
    "Tools over a local diffusion-LLM server (Fast-dLLM v2) for studying planners: which "
    "positions to unmask at each step, and whether Spanish words break. Only generate costs GPU, "
    "under a hard budget. Results of generate are exploratory; read_results gives the project's "
    "committed measurements."
)


def _tool_function(toolbox: ToolBox, spec: ToolSpec):
    """A function whose signature is the input model's fields, so the SDK derives the same JSON
    schema the phase 4 loop sees (`ToolSpec.json_schema`), and whose body is `ToolBox.call`."""
    params, annotations = [], {}
    for name, field in spec.input_model.model_fields.items():
        default = inspect.Parameter.empty if field.is_required() else field.default
        params.append(
            inspect.Parameter(
                name, inspect.Parameter.KEYWORD_ONLY, default=default, annotation=field.annotation
            )
        )
        annotations[name] = field.annotation

    def run(**arguments: Any) -> dict[str, Any]:
        return toolbox.call(spec.name, arguments)

    run.__name__ = spec.name
    run.__doc__ = spec.description
    run.__signature__ = inspect.Signature(params, return_annotation=dict[str, Any])
    run.__annotations__ = {**annotations, "return": dict[str, Any]}
    return run


def build_mcp_server(toolbox: ToolBox) -> MCPServer:
    server = MCPServer("dllm-tools", instructions=INSTRUCTIONS)
    for spec in TOOLS:
        server.add_tool(
            _tool_function(toolbox, spec),
            name=spec.name,
            description=spec.description,
            structured_output=True,
        )
    return server
