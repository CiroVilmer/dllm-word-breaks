"""Guardrails of the agent loop, enforced in code (never in the prompt).

`Limits` bound one session. `ApprovalGate` is the human in the loop: the loop asks it before any
`generate` past the free quota, and only an explicit yes approves. A closed stdin or Ctrl-C is a
no, never a crash and never an approval."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# (tool name, arguments, 1-based number of this generate request in the session) -> approved?
ApprovalGate = Callable[[str, dict, int], bool]


@dataclass(frozen=True)
class Limits:
    max_turns: int = 12
    max_agent_tokens: int = 8000  # tokens the agent model generates in the session
    max_prompt_tokens: int = 24000  # the next turn is not sent past this prompt size
    free_generations: int = 3  # generate requests that need no approval
    max_tool_result_chars: int = 8000
    max_calls_per_reply: int = 4  # calls past this in one reply are sent back, not run
    allowed_tools: frozenset[str] | None = None  # None: every tool of tools.TOOLS


def always(answer: bool) -> ApprovalGate:
    def gate(_name: str, _arguments: dict, _number: int) -> bool:
        return answer

    return gate


def cli_approval(
    input_fn: Callable[[str], str] = input, print_fn: Callable[..., Any] = print
) -> ApprovalGate:
    def gate(name: str, arguments: dict, number: int) -> bool:
        print_fn(f"\nThe agent asks for {name} (generation {number} of this session):")
        print_fn(json.dumps(arguments, ensure_ascii=False, indent=2))
        try:
            answer = input_fn("Approve? [y/N] ")
        except (EOFError, KeyboardInterrupt):
            return False
        return answer.strip().lower() in {"y", "yes"}

    return gate
