"""Persona agents for simulated users (engineering project phase 5).

A persona is a user with a language, a topic, a style and a goal. A local instruct model plays it
through the phase 4 `ChatModel` interface, with no tools. Roles are reversed from the persona's
point of view: its own messages are `assistant` turns and the server's replies are `user` turns.
The persona ends its chat by writing `[END]` or when it reaches `max_turns`."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

from dllm_planners.agents.chat import ChatModel

END_MARKER = "[END]"
# A chat that is only a system message has no turn to answer, so a persona with no fixed opening
# gets this user turn first.
START_MESSAGE = "(start the conversation)"
LANGUAGE_NAMES = {"es": "Spanish", "en": "English"}


@dataclass(frozen=True)
class Persona:
    id: str
    lang: Literal["es", "en"]
    topic: str
    style: str
    goal: str
    max_turns: int
    opening: str | None = None  # fixed first message: round 1 then needs no persona model call


@dataclass
class PersonaState:
    persona: Persona
    history: list[dict] = field(default_factory=list)  # persona's view: its messages = assistant
    turns: int = 0  # messages sent to the server
    ended: str | None = None


@dataclass(frozen=True)
class PersonaMessage:
    text: str | None  # what to post; None when the reply was only the end marker
    end: bool
    prompt_tokens: int
    completion_tokens: int
    raw: str


def load_personas(path: Path) -> list[Persona]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    personas: list[Persona] = []
    seen: set[str] = set()
    for row in data["personas"]:
        p = Persona(
            id=str(row["id"]),
            lang=row["lang"],
            topic=str(row["topic"]),
            style=str(row["style"]),
            goal=str(row["goal"]),
            max_turns=int(row["max_turns"]),
            opening=row.get("opening"),
        )
        if p.id in seen:
            raise ValueError(f"duplicate persona id {p.id!r}")
        if p.lang not in LANGUAGE_NAMES:
            raise ValueError(f"persona {p.id!r}: lang must be es or en, got {p.lang!r}")
        if p.max_turns < 1:
            raise ValueError(f"persona {p.id!r}: max_turns must be >= 1, got {p.max_turns}")
        seen.add(p.id)
        personas.append(p)
    return personas


def persona_system_prompt(p: Persona) -> str:
    return (
        "You are role-playing a human user who is chatting with an AI assistant. Stay in the "
        "role: you are the user, never the assistant.\n"
        f"Topic: {p.topic}\nYour style: {p.style}\nYour goal: {p.goal}\n"
        f"Write only in {LANGUAGE_NAMES[p.lang]}. Write one short message per turn, as the user "
        "would type it, with no labels or quotes.\n"
        f"When your goal is met or the chat has nothing more to give, write {END_MARKER} at the "
        "end of your message."
    )


def record_sent(state: PersonaState, text: str) -> None:
    state.history.append({"role": "assistant", "content": text})
    state.turns += 1


def record_reply(state: PersonaState, text: str) -> None:
    state.history.append({"role": "user", "content": text})


def _messages(state: PersonaState) -> list[dict]:
    history = state.history or [{"role": "user", "content": START_MESSAGE}]
    return [{"role": "system", "content": persona_system_prompt(state.persona)}, *history]


def next_message(
    model: ChatModel, state: PersonaState, *, max_prompt_tokens: int
) -> PersonaMessage | str:
    """The persona's next message, or a stop reason (`max_turns`, `prompt_limit`) when it must
    stop before generating."""
    p = state.persona
    if state.turns >= p.max_turns:
        return "max_turns"
    if state.turns == 0 and not state.history and p.opening:
        return PersonaMessage(p.opening, False, 0, 0, p.opening)
    messages = _messages(state)
    count = getattr(model, "count_tokens", None)
    if count is not None and count(messages, []) > max_prompt_tokens:
        return "prompt_limit"
    reply = model.chat(messages, [])
    text = reply.text
    end = END_MARKER in text
    if end:
        text = text.split(END_MARKER, 1)[0]
    text = text.strip()
    return PersonaMessage(
        text or None, end, reply.prompt_tokens, reply.completion_tokens, reply.raw
    )
