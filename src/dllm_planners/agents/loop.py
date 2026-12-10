"""The agent loop, written out so each step can be read and explained (spec phase 4).

One turn: check the limits, send the history to the model, read the reply. A reply with no tool
call (and no broken one) is the answer. Otherwise the reply is trimmed (`trim_calls`), every kept
call and broken block becomes a tool message, in order, and the next turn starts. The model only
*asks* for actions; this loop decides what runs: the allowed-tool list, the free generate quota
and the human gate are checked here, in code, before `ToolBox.call`, which enforces the phase 3
budget on top."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from typing import Literal

from dllm_planners.agents.chat import (
    ChatModel,
    ToolCall,
    assistant_message,
    tool_definitions,
)
from dllm_planners.agents.guards import ApprovalGate, Limits, always
from dllm_planners.agents.tools import SPECS, ToolBox
from dllm_planners.agents.transcript import Transcript

StopReason = Literal["answered", "max_turns", "max_agent_tokens", "max_prompt_tokens"]

SYSTEM_PROMPT = """You are a research assistant for a project on decoding planners of diffusion \
language models (dLLMs) in Spanish and English. You work only through the tools you are given.

- First write a short plan (two or three lines), then call the tools you need.
- Call generate on its own: the request ids you need come in its result, so call compare or \
other tools on them in your next reply.
- Never repeat a call in the same reply.
- Every number in your answer must come from a tool result. Cite where it came from: the \
experiment and setting, or the request id and run id.
- Label each claim as measured (from a tool result) or hypothesis (your interpretation).
- Numbers from these tools are exploratory, never paper results.
- If a tool returns an error, read it and adjust; do not invent the missing value.
- When you are done, answer in plain text without calling a tool. If the task asks a question, end \
with one line `ANSWER: <short answer>` (for example `ANSWER: yes` or the setting name)."""


def trim_calls(calls: list[ToolCall], cap: int) -> tuple[list[ToolCall], list[dict]]:
    """The calls of one reply that run, and one `{"tool", "reason"}` per call that does not.

    A call after a `generate` in the same reply (other than another generate) is dropped
    (`after-generate`): the ids it needs come in that generate's result, which the model has not
    read yet, so it can only be guessing them. An exact repeat of a kept call is dropped
    (`repeat`), and so is every call past `cap` (`cap`). Greedy decoding can loop on one call
    until max_new_tokens; this keeps that tail out of the history instead of answering each."""
    kept: list[ToolCall] = []
    dropped: list[dict] = []
    seen: list[ToolCall] = []
    generated = False
    for tool_call in calls:
        if generated and tool_call.name != "generate":
            reason = "after-generate"
        elif tool_call in seen:
            reason = "repeat"
        elif len(kept) >= cap:
            reason = "cap"
        else:
            kept.append(tool_call)
            seen.append(tool_call)
            generated = generated or tool_call.name == "generate"
            continue
        dropped.append({"tool": tool_call.name, "reason": reason})
    return kept, dropped


@dataclass(frozen=True)
class AgentResult:
    answer: str | None
    stop_reason: StopReason
    turns: int
    agent_tokens: int
    generations: int  # generate calls that reached ToolBox (the budget may still refuse them)
    plan: str | None


def _truncate(content: str, limit: int) -> str:
    if len(content) <= limit:
        return content
    return f"{content[:limit]}... [truncated: {len(content)} chars]"


class AgentLoop:
    def __init__(
        self,
        model: ChatModel,
        toolbox: ToolBox,
        *,
        limits: Limits | None = None,
        approve: ApprovalGate | None = None,
        transcript: Transcript | None = None,
        system_prompt: str = SYSTEM_PROMPT,
        session_info: dict | None = None,
    ):
        self.model = model
        self.toolbox = toolbox
        self.limits = limits = limits if limits is not None else Limits()
        self.approve = approve if approve is not None else always(False)  # no human: deny
        self.transcript = transcript
        self.system_prompt = system_prompt
        self.session_info = session_info or {}  # extra fields of the `start` event
        allowed = limits.allowed_tools
        self.allowed = [name for name in SPECS if allowed is None or name in allowed]
        self.tools = tool_definitions(SPECS[name] for name in self.allowed)

    def _record(self, kind: str, **fields) -> None:
        if self.transcript is not None:
            self.transcript.write(kind, **fields)

    def _stop_reason(self, turns: int, agent_tokens: int, prompt_tokens: int) -> StopReason | None:
        if turns >= self.limits.max_turns:
            return "max_turns"
        if agent_tokens >= self.limits.max_agent_tokens:
            return "max_agent_tokens"
        if prompt_tokens > self.limits.max_prompt_tokens:
            return "max_prompt_tokens"
        return None

    def run(self, task: str) -> AgentResult:
        messages: list[dict] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task},
        ]
        describe = getattr(self.model, "describe", None)
        self._record(
            "start",
            task=task,
            limits=asdict(self.limits),
            tools=self.allowed,
            model=describe() if callable(describe) else type(self.model).__name__,
            **self.session_info,
        )
        turns = agent_tokens = prompt_tokens = 0
        self.generations = self.generate_requests = 0
        plan: str | None = None
        answer: str | None = None
        while True:
            stop = self._stop_reason(turns, agent_tokens, prompt_tokens)
            if stop is None and self._next_prompt_tokens(messages) > self.limits.max_prompt_tokens:
                stop = "max_prompt_tokens"
            if stop is not None:
                self._record("guard", stop_reason=stop)
                break
            self._record("model_input", turn=turns + 1, messages=messages)
            reply = self.model.chat(messages, self.tools)
            turns += 1
            agent_tokens += reply.completion_tokens
            prompt_tokens = reply.prompt_tokens
            self._record(
                "model_output",
                turn=turns,
                raw=reply.raw,
                text=reply.text,
                tool_calls=[asdict(c) for c in reply.tool_calls],
                malformed=reply.malformed,
                prompt_tokens=reply.prompt_tokens,
                completion_tokens=reply.completion_tokens,
            )
            if turns == 1 and reply.text:
                plan = reply.text
                self._record("plan", text=plan)
            if not reply.tool_calls and not reply.malformed:
                answer, stop = reply.text, "answered"
                break
            # A limit reached by this reply: the model would never read the results, so nothing
            # runs (a paid generate included).
            stop = self._stop_reason(turns, agent_tokens, 0)
            if stop is not None:
                for tool_call in reply.tool_calls:
                    self._record(
                        "tool_result",
                        tool=tool_call.name,
                        result={"error": f"not run: {stop} reached"},
                    )
                self._record("guard", stop_reason=stop)
                break
            # A trimmed reply goes into the history as if the model had stopped after its last
            # kept call: Qwen2.5 pairs tool responses with calls by position only (no ids), so
            # the history holds exactly the calls that get a response. Broken blocks have no
            # position; in a trimmed reply they come from the dropped tail, so they go too.
            kept, dropped = trim_calls(reply.tool_calls, self.limits.max_calls_per_reply)
            malformed = reply.malformed
            if dropped:
                malformed_dropped = len(malformed)
                malformed = []
                reply = replace(reply, tool_calls=kept, malformed=malformed)
                self._record("guard", trimmed=dropped, malformed_dropped=malformed_dropped)
            messages.append(assistant_message(reply))
            # The results of the calls come first, in call order, and the malformed-block errors
            # after them.
            results = []
            for tool_call in kept:
                self._record("tool_call", tool=tool_call.name, arguments=tool_call.arguments)
                out = self._execute(tool_call)
                self._record("tool_result", tool=tool_call.name, result=out)
                results.append(out)
            for problem in malformed:
                self._record("tool_result", tool=None, malformed=problem)
                results.append({"error": f"malformed tool call: {problem}"})
            for out in results:
                content = json.dumps(out, ensure_ascii=False, default=str)
                messages.append(
                    {
                        "role": "tool",
                        "content": _truncate(content, self.limits.max_tool_result_chars),
                    }
                )
        self._record(
            "end",
            stop_reason=stop,
            answer=answer,
            turns=turns,
            agent_tokens=agent_tokens,
            generations=self.generations,
        )
        return AgentResult(answer, stop, turns, agent_tokens, self.generations, plan)

    def _next_prompt_tokens(self, messages: list[dict]) -> int:
        count = getattr(self.model, "count_tokens", None)
        return count(messages, self.tools) if callable(count) else 0

    def _execute(self, tool_call: ToolCall) -> dict:
        """The guardrails, in order: allowed list, then the generate quota and human gate, then
        ToolBox (which validates the arguments and enforces the budget)."""
        if tool_call.name not in self.allowed:
            allowed = ", ".join(self.allowed)
            return {"error": f"tool {tool_call.name} is not allowed (allowed: {allowed})"}
        if tool_call.name == "generate":
            self.generate_requests += 1
            if not self._approved(tool_call.arguments, self.generate_requests):
                return {
                    "error": "denied by the human operator: this generate was not run and cost "
                    "nothing; answer with what you have or ask for less"
                }
            self.generations += 1
        return self.toolbox.call(tool_call.name, tool_call.arguments)

    def _approved(self, arguments: dict, number: int) -> bool:
        if number <= self.limits.free_generations:
            return True
        approved = self.approve("generate", arguments, number)
        self._record("guard", gate="generate", number=number, approved=approved)
        return approved
