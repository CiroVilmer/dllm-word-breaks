"""Guardrails of the agent loop, enforced in code (never in the prompt).

`Limits` bound one session. `ApprovalGate` is the human in the loop: the loop asks it before any
`generate` past the free quota, and only an explicit yes approves. A closed stdin or Ctrl-C is a
no, never a crash and never an approval. The gate is either a terminal prompt (`cli_approval`)
or a button on the web page (`web_approval`, through the chat server's approval queue,
`serving/approvals.py`); both fail closed."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

# (tool name, arguments, 1-based number of this generate request in the session) -> approved?
ApprovalGate = Callable[[str, dict, int], bool]


@dataclass(frozen=True)
class Limits:
    max_turns: int = 12
    max_agent_tokens: int = 8000  # tokens the agent model generates in the session
    max_prompt_tokens: int = 24000  # the next turn is not sent past this prompt size
    free_generations: int = 3  # generate requests that need no approval
    max_tool_result_chars: int = 8000
    max_calls_per_reply: int = 4  # calls past this in one reply are dropped (loop.trim_calls)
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


WEB_PAGE = "http://localhost:3000/agents"


def web_approval(
    server: Any,
    session: str,
    *,
    timeout_s: float = 300.0,
    poll_s: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    print_fn: Callable[..., Any] = print,
    grace_s: float | None = None,
) -> ApprovalGate:
    """Ask on the web page: create an approval on the chat server (`server` is the agent's
    `ServerClient`), then poll it until a person approves or rejects it on `/agents`. Fails
    closed: a rejection, an expiry, an unreachable server or any error is a no.

    The server's status is the verdict. This gate polls a little past the server's own expiry
    (`grace_s`) and reads the status once more before giving up, so a click just before the
    expiry is never "approved" on the queue but a no for the agent."""

    def gate(name: str, arguments: dict, number: int) -> bool:
        try:
            item = server.create_approval(
                session=session,
                tool=name,
                arguments=arguments,
                number=number,
                timeout_s=timeout_s,
            )
            print_fn(
                f"\nThe agent asks for {name} (generation {number} of this session): approve or "
                f"reject it at {WEB_PAGE} within {timeout_s:g} s (approval {item['id']})."
            )
            deadline = clock() + timeout_s + (2 * poll_s if grace_s is None else grace_s)
            status = item["status"]
            while status == "pending" and clock() < deadline:
                sleep(poll_s)
                status = server.approval(item["id"])["status"]
            if status == "pending":  # our deadline passed first: the server decides
                status = server.approval(item["id"])["status"]
            if status == "pending":
                log.warning("approval %s still pending past its expiry: a no", item["id"])
        except Exception:
            log.exception("web approval failed: counted as a rejection")
            return False
        return status == "approved"

    return gate
