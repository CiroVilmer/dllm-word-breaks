"""The model interface and the Qwen2.5 tool-call parser (format measured from the pinned chat
template, research note 2026-11-25-agent-loop-local-model)."""

from dllm_planners.agents.chat import ChatReply, ToolCall, assistant_message, tool_definitions
from dllm_planners.agents.qwen_format import parse_tool_calls
from dllm_planners.agents.tools import TOOLS


def test_parses_one_call():
    text = '<tool_call>\n{"name": "read_results", "arguments": {"experiment": "x"}}\n</tool_call>'
    assert parse_tool_calls(text) == ("", [ToolCall("read_results", {"experiment": "x"})], [])


def test_parses_two_calls_in_order_and_keeps_text():
    text = (
        "Plan: look first.\n"
        '<tool_call>\n{"name": "list_planners", "arguments": {}}\n</tool_call>\n'
        "then\n"
        '<tool_call>{"name": "budget_status", "arguments": {}}</tool_call>\n'
        "done "
    )
    content, calls, malformed = parse_tool_calls(text)
    assert [c.name for c in calls] == ["list_planners", "budget_status"]
    assert content == "Plan: look first.\n\nthen\n\ndone"
    assert malformed == []


def test_malformed_json_is_reported_not_raised():
    content, calls, malformed = parse_tool_calls('<tool_call>{"name": "x", </tool_call>')
    assert calls == []
    assert len(malformed) == 1 and malformed[0].startswith("invalid JSON")


def test_missing_fields():
    missing = parse_tool_calls('<tool_call>{"arguments": {}}</tool_call>')[2]
    assert len(missing) == 1 and missing[0].startswith("missing name")
    bad = parse_tool_calls('<tool_call>{"name": "x", "arguments": "[]"}</tool_call>')[2]
    assert len(bad) == 1 and bad[0].startswith("arguments must be an object")
    assert '"arguments": "[]"' in bad[0]
    assert parse_tool_calls('<tool_call>{"name": "x"}</tool_call>')[1] == [ToolCall("x", {})]


def test_unclosed_block():
    content, calls, malformed = parse_tool_calls('<tool_call>{"name": "x", "arguments": {}}')
    assert calls == []
    assert len(malformed) == 1 and malformed[0].startswith("unclosed <tool_call>")


def test_tool_definitions_wrap_every_spec():
    defs = tool_definitions(TOOLS)
    assert [d["function"]["name"] for d in defs] == [s.name for s in TOOLS]
    for d, spec in zip(defs, TOOLS, strict=True):
        assert d["type"] == "function"
        assert d["function"]["description"] == spec.description
        assert d["function"]["parameters"] == spec.json_schema()


def test_assistant_message_keeps_dict_arguments():
    reply = ChatReply("hi", [ToolCall("read_results", {"experiment": "x"})], [], 1, 1, "raw")
    msg = assistant_message(reply)
    assert msg["role"] == "assistant" and msg["content"] == "hi"
    assert msg["tool_calls"][0]["function"]["arguments"] == {"experiment": "x"}
    assert "tool_calls" not in assistant_message(ChatReply("ok", [], [], 1, 1, "ok"))
