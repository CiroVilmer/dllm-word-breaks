"""The model interface of the agent loop: `chat(messages, tools) -> ChatReply`.

Any backend (a local transformers model, a scripted fake, a hosted model if credits ever exist)
implements `ChatModel`. Messages follow the chat-template convention: `system`, `user`,
`assistant` (optionally with `tool_calls`) and `tool`. In the history, tool-call arguments stay
dicts: the Qwen2.5 template JSON-encodes them itself, so a string would be encoded twice
[measured: research note 2026-11-25-agent-loop-local-model]."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

from dllm_planners.agents.tools import ToolSpec


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChatReply:
    text: str  # content with the tool-call blocks removed, stripped
    tool_calls: list[ToolCall]
    malformed: list[str]  # one readable problem per tool-call block that did not parse
    prompt_tokens: int
    completion_tokens: int
    raw: str  # the decoded generation as the model wrote it


class ChatModel(Protocol):
    """`chat` is required. A backend may also define `count_tokens(messages, tools) -> int`, the
    size of the prompt `chat` would send; the loop then checks the prompt limit before sending
    (without it, only after the fact, from the previous reply's `prompt_tokens`)."""

    def chat(self, messages: list[dict], tools: list[dict]) -> ChatReply: ...


def tool_definitions(specs: Iterable[ToolSpec]) -> list[dict]:
    """The tools as the chat template expects them (OpenAI-style function wrapper)."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.json_schema(),
            },
        }
        for spec in specs
    ]


def assistant_message(reply: ChatReply) -> dict:
    """The history entry for a reply; `tool_calls` only when there are calls."""
    message: dict[str, Any] = {"role": "assistant", "content": reply.text}
    if reply.tool_calls:
        message["tool_calls"] = [
            {"type": "function", "function": {"name": c.name, "arguments": dict(c.arguments)}}
            for c in reply.tool_calls
        ]
    return message
