"""A scripted chat model for agent-loop tests: every reply is a fixed string, parsed like a real
Qwen2.5 generation, so the loop can be tested on CPU with no weights."""

from __future__ import annotations

import copy
import json

from dllm_planners.agents.chat import ChatReply
from dllm_planners.agents.qwen_format import parse_tool_calls


def call(name: str, arguments: dict | None = None) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments or {}})}\n</tool_call>"


class ScriptedChatModel:
    def __init__(self, replies: list[str], prompt_tokens: int = 100, completion_tokens: int = 20):
        self.replies = list(replies)
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.seen: list[list[dict]] = []  # every messages list the loop sent, copied
        self.tools_seen: list[list[dict]] = []

    def chat(self, messages: list[dict], tools: list[dict]) -> ChatReply:
        self.seen.append(copy.deepcopy(messages))
        self.tools_seen.append(tools)
        index = min(len(self.seen) - 1, len(self.replies) - 1)
        raw = self.replies[index]
        text, calls, malformed = parse_tool_calls(raw)
        return ChatReply(text, calls, malformed, self.prompt_tokens, self.completion_tokens, raw)
