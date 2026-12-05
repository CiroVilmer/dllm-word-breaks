"""The agent tools as an MCP server (`mcp` v2): one MCP tool per `tools.TOOLS` entry, same name,
description and arguments, each running `ToolBox.call`. Claude Code (or any MCP client) is then an
agent over the local dLLM server. Launcher: `scripts/mcp_server.py` (stdio)."""

from __future__ import annotations

import inspect
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.tools.base import Tool
from pydantic import ConfigDict

from dllm_planners.agents.tools import TOOLS, ToolBox, ToolSpec

INSTRUCTIONS = (
    "Tools over a local diffusion-LLM server (Fast-dLLM v2) for studying planners: which "
    "positions to unmask at each step, and whether Spanish words break. Only generate costs GPU, "
    "under a hard budget. Results of generate are exploratory; read_results gives the project's "
    "committed measurements."
)


def _tool_function(toolbox: ToolBox, spec: ToolSpec):
    """A function whose signature is the input model's fields, so the SDK derives the same JSON
    schema the phase 4 loop sees (`ToolSpec.json_schema`), and whose body is `ToolBox.call`. An
    `{"error": ...}` result becomes an MCP tool error (`is_error=True`, the message as text)."""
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
        out = toolbox.call(spec.name, arguments)  # validated, run and logged once, as for phase 4
        if "error" in out:
            # an MCP client reads is_error, not our payload: a budget refusal or a 404 must not
            # look like a successful call (found testing with the real 1.5B model, 2026-12-05)
            raise ToolError(out["error"])
        return out

    run.__name__ = spec.name
    run.__doc__ = spec.description
    run.__signature__ = inspect.Signature(params, return_annotation=dict[str, Any])
    run.__annotations__ = {**annotations, "return": dict[str, Any]}
    return run


def _strict_tool(toolbox: ToolBox, spec: ToolSpec) -> Tool:
    """The SDK's tool, with its argument model made strict. The SDK validates arguments with a
    model that ignores unknown keys, so a misspelled field (`kk` for `k`) would be dropped and
    the call would run without it; here it is rejected, as `ToolBox.call` would."""
    tool = Tool.from_function(
        _tool_function(toolbox, spec),
        name=spec.name,
        description=spec.description,
        structured_output=True,
    )
    loose = tool.fn_metadata.arg_model
    strict = type(
        loose.__name__,
        (loose,),
        {"model_config": ConfigDict(arbitrary_types_allowed=True, extra="forbid")},
    )
    metadata = tool.fn_metadata.model_copy(update={"arg_model": strict})
    return tool.model_copy(
        update={"fn_metadata": metadata, "parameters": strict.model_json_schema(by_alias=True)}
    )


def build_mcp_server(toolbox: ToolBox) -> MCPServer:
    tools = [_strict_tool(toolbox, spec) for spec in TOOLS]
    return MCPServer("dllm-tools", instructions=INSTRUCTIONS, tools=tools)
