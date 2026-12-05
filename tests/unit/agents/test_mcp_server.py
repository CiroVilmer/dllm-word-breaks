import pytest
from mcp import Client

from dllm_planners.agents.client import ServerClient
from dllm_planners.agents.mcp_server import build_mcp_server
from dllm_planners.agents.tools import TOOLS, Budget, ToolBox
from tests.support.agent_fakes import make_server

GEN = {"prompt": "hola", "planner": "threshold-prefix", "tau": 0.9, "max_new_tokens": 64}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def server(tmp_path):
    http, worker = make_server(tmp_path)
    yield build_mcp_server(ToolBox(ServerClient(http), Budget()))
    worker.stop()


@pytest.mark.anyio
async def test_lists_every_tool(server):
    async with Client(server, raise_exceptions=True) as client:
        listed = await client.list_tools()
    assert {t.name for t in listed.tools} == {spec.name for spec in TOOLS}


@pytest.mark.anyio
async def test_tool_schema_matches_the_input_model(server):
    async with Client(server, raise_exceptions=True) as client:
        listed = await client.list_tools()
    generate = next(t for t in listed.tools if t.name == "generate")
    props = generate.input_schema["properties"]
    assert {"prompt", "planner", "tau", "max_new_tokens"} <= set(props)
    assert set(generate.input_schema["required"]) == {"prompt", "planner"}


@pytest.mark.anyio
async def test_generate_over_mcp(server):
    async with Client(server, raise_exceptions=True) as client:
        result = await client.call_tool("generate", GEN)
    assert not result.is_error
    assert result.structured_content["text"] and result.structured_content["run_id"]


@pytest.mark.anyio
async def test_invalid_arguments_come_back_as_a_readable_result(server):
    async with Client(server, raise_exceptions=True) as client:
        result = await client.call_tool("generate", {"prompt": "x", "planner": "pard"})
    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert result.is_error or "error" in (result.structured_content or {})
    assert "planner" in text or "planner" in str(result.structured_content)


@pytest.mark.anyio
async def test_unknown_field_is_rejected_over_mcp(server):
    async with Client(server, raise_exceptions=True) as client:
        listed = await client.list_tools()
        result = await client.call_tool("generate", {**GEN, "planner": "topk", "kk": 4})
    generate = next(t for t in listed.tools if t.name == "generate")
    assert generate.input_schema.get("additionalProperties") is False
    assert result.is_error
    assert "kk" in " ".join(getattr(c, "text", "") for c in result.content)


@pytest.mark.anyio
async def test_a_tool_error_is_an_mcp_error(tmp_path):
    """Budget refusals and unknown ids reach an MCP client as is_error=True with the message, not
    as a successful result carrying {"error": ...} (seen with the real 1.5B model, 2026-12-05)."""
    http, worker = make_server(tmp_path)
    toolbox = ToolBox(ServerClient(http), Budget(max_generations=0))
    try:
        async with Client(build_mcp_server(toolbox), raise_exceptions=True) as client:
            refused = await client.call_tool("generate", GEN)
            missing = await client.call_tool("get_trace_summary", {"request_id": "nope00000000"})
    finally:
        worker.stop()
    assert refused.is_error and "budget spent" in refused.content[0].text
    assert missing.is_error and "generate returned" in missing.content[0].text
