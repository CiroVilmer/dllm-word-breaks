from pathlib import Path

import pytest

from dllm_planners.agents.personas import (
    END_MARKER,
    START_MESSAGE,
    Persona,
    PersonaMessage,
    PersonaState,
    load_personas,
    next_message,
    persona_system_prompt,
    record_reply,
    record_sent,
)
from tests.support.scripted_chat import ScriptedChatModel

STARTER = Path(__file__).resolve().parents[3] / "configs" / "personas" / "starter.yaml"


def persona(**kw) -> Persona:
    base = dict(id="p0", lang="es", topic="recetas", style="breve", goal="una receta", max_turns=3)
    return Persona(**{**base, **kw})


def write(tmp_path, body: str) -> Path:
    path = tmp_path / "p.yaml"
    path.write_text(body, encoding="utf-8")
    return path


ONE = "  - {{id: {id}, lang: {lang}, topic: t, style: s, goal: g, max_turns: {mt}}}\n"


def test_starter_loads_with_both_languages():
    personas = load_personas(STARTER)
    assert len(personas) >= 3
    assert {p.lang for p in personas} == {"es", "en"}
    assert any(p.opening for p in personas)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([("x", "es", 2), ("x", "en", 2)], "duplicate persona id 'x'"),
        ([("x", "fr", 2)], "lang"),
        ([("x", "es", 0)], "max_turns"),
    ],
)
def test_load_rejects_bad_personas(tmp_path, rows, message):
    body = "personas:\n" + "".join(ONE.format(id=i, lang=lang, mt=mt) for i, lang, mt in rows)
    with pytest.raises(ValueError, match=message):
        load_personas(write(tmp_path, body))


def test_system_prompt_names_the_persona_and_the_marker():
    text = persona_system_prompt(persona(lang="en", topic="football"))
    assert "football" in text and END_MARKER in text and "English" in text


def test_opening_is_used_without_calling_the_model():
    model = ScriptedChatModel(["unused"])
    msg = next_message(model, PersonaState(persona(opening="Hola")), max_prompt_tokens=1000)
    assert msg == PersonaMessage("Hola", False, 0, 0, "Hola")
    assert model.seen == []


def test_first_message_without_opening_gets_a_start_turn():
    model = ScriptedChatModel(["¿Me pasás una receta?"])
    msg = next_message(model, PersonaState(persona()), max_prompt_tokens=1000)
    assert msg.text == "¿Me pasás una receta?" and not msg.end
    assert [m["role"] for m in model.seen[0]] == ["system", "user"]
    assert model.seen[0][1]["content"] == START_MESSAGE


def test_role_reversal_in_messages():
    model = ScriptedChatModel(["Gracias"], prompt_tokens=7, completion_tokens=3)
    state = PersonaState(persona())
    record_sent(state, "A")
    record_reply(state, "B")
    msg = next_message(model, state, max_prompt_tokens=1000)
    assert model.seen[-1][1:] == [
        {"role": "assistant", "content": "A"},
        {"role": "user", "content": "B"},
    ]
    assert model.tools_seen[-1] == []
    assert (msg.prompt_tokens, msg.completion_tokens) == (7, 3)
    assert state.turns == 1


@pytest.mark.parametrize(
    ("raw", "text"),
    [("Gracias, listo. [END]", "Gracias, listo."), ("[END]", None), ("  [END]  ", None)],
)
def test_end_marker(raw, text):
    state = PersonaState(persona())
    record_sent(state, "A")
    record_reply(state, "B")
    msg = next_message(ScriptedChatModel([raw]), state, max_prompt_tokens=1000)
    assert msg.end and msg.text == text and msg.raw == raw


def test_max_turns_stops_before_generating():
    model = ScriptedChatModel(["x"])
    state = PersonaState(persona(max_turns=1))
    record_sent(state, "A")
    record_reply(state, "B")
    assert next_message(model, state, max_prompt_tokens=1000) == "max_turns"
    assert model.seen == []


def test_prompt_limit_stops_before_generating():
    class Counting(ScriptedChatModel):
        def count_tokens(self, messages, tools):
            return 500

    model = Counting(["x"])
    assert next_message(model, PersonaState(persona()), max_prompt_tokens=100) == "prompt_limit"
    assert model.seen == []


def test_demo_20_has_ten_per_language_and_four_to_six_turns():
    personas = load_personas(STARTER.parent / "demo-20.yaml")
    assert len(personas) == 20
    assert sum(p.lang == "es" for p in personas) == 10
    assert all(4 <= p.max_turns <= 6 for p in personas)
    assert all(p.opening for p in personas)
