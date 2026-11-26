"""Parse the tool calls a Qwen2.5 instruct model writes.

The pinned chat template (identical for the 7B and the 1.5B) asks for one block per call:
`<tool_call>\\n{"name": <function-name>, "arguments": <args-json-object>}\\n</tool_call>`
[measured: research note 2026-11-25-agent-loop-local-model]. Qwen warns that generated calls can
be malformed [fuente: qwen.readthedocs.io "Function Calling", "Finally"], so nothing here raises:
every broken block becomes a readable problem the loop sends back to the model."""

from __future__ import annotations

import json
import re

from dllm_planners.agents.chat import ToolCall

OPEN = "<tool_call>"
_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def _parse_block(body: str) -> ToolCall | str:
    try:
        data = json.loads(body)
    except ValueError as exc:
        return f"invalid JSON in <tool_call>: {exc}"
    if not isinstance(data, dict):
        return "a tool call must be a JSON object with name and arguments"
    name = data.get("name")
    if not isinstance(name, str) or not name:
        return "missing name"
    arguments = data.get("arguments", {})
    if not isinstance(arguments, dict):
        return "arguments must be an object"
    return ToolCall(name, arguments)


def parse_tool_calls(text: str) -> tuple[str, list[ToolCall], list[str]]:
    """(content without the blocks, calls in order, problems in order)."""
    calls: list[ToolCall] = []
    malformed: list[str] = []
    for match in _BLOCK.finditer(text):
        parsed = _parse_block(match.group(1))
        if isinstance(parsed, ToolCall):
            calls.append(parsed)
        else:  # quote what the model wrote, so it can see its mistake
            malformed.append(f"{parsed}; the block was {match.group(1)[:200]!r}")
    content = _BLOCK.sub("", text)
    if OPEN in content:
        head, _, tail = content.partition(OPEN)
        malformed.append(f"unclosed <tool_call>: {tail.strip()[:200]!r}")
        content = head
    return content.strip(), calls, malformed
