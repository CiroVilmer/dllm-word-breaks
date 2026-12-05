"""Failure flags of recorded persona replies, with fake detectors (no dictionaries, no fastText)."""

import json

from dllm_planners.agents.failures import (
    Scorers,
    echo_flag,
    loop_flag,
    reply_flags,
    session_failures,
)


def fake_scorers(*, broken=(), passes=True):
    """`broken`: (word, subtype) pairs the broken-word detector reports for any reply."""

    def broken_rows(result, manifest, lang):
        rows = [{"kind": "sample"}]
        rows += [
            {"kind": "word", "word": w, "context": f"... {w} ...", "subtype": s, "broken": True}
            for w, s in broken
        ]
        rows.append({"kind": "word", "word": "bien", "broken": False, "subtype": None})
        return rows

    def language_row(result, manifest, lang):
        return {"response_pass": passes, "skipped": False, "n_lines": 1, "n_line_errors": 0}

    return Scorers(
        text=lambda result, manifest: result["output_text"],
        broken=broken_rows,
        language=language_row,
    )


def result(text="Hola, todo bien.", stopped_by="stop_token"):
    return {"output_text": text, "stopped_by": stopped_by}


def kinds(flags):
    return [f["kind"] for f in flags]


def test_a_clean_reply_has_no_flags():
    assert reply_flags(result(), {}, "es", fake_scorers()) == []


def test_limit_flags_a_reply_cut_by_max_new_tokens():
    assert kinds(reply_flags(result(stopped_by="length"), {}, "es", fake_scorers())) == ["limit"]


def test_broken_words_are_listed_with_their_context():
    flags = reply_flags(result(), {}, "es", fake_scorers(broken=[("dos", "duplicate")]))
    assert kinds(flags) == ["broken_word"]
    assert flags[0]["words"] == [
        {
            "word": "dos",
            "context": "... dos ...",
            "subtype": "duplicate",
            "start": None,
            "end": None,
        }
    ]


def test_wrong_language_when_fidelity_fails():
    flags = reply_flags(result(), {}, "es", fake_scorers(passes=False))
    assert kinds(flags) == ["wrong_language"]


def test_empty_reply_skips_the_other_detectors():
    flags = reply_flags(result(text="  \n "), {}, "es", fake_scorers(broken=[("x", "non_word")]))
    assert kinds(flags) == ["empty"]


def test_loop_needs_the_same_six_words_three_times():
    seq = "uno dos tres cuatro cinco seis "
    assert loop_flag(seq * 2) is None
    flag = loop_flag("Primero. " + seq * 3)
    assert flag["kind"] == "loop" and flag["repeats"] == 3
    assert flag["phrase"] == "uno dos tres cuatro cinco seis"


def test_echo_needs_forty_shared_characters():
    reply = "La ecuación tiene dos soluciones reales cuando el discriminante es positivo."
    assert echo_flag("Gracias, ¿y si es negativo?", reply) is None
    flag = echo_flag("soluciones reales cuando el discriminante es positivo. Y si no", reply)
    assert flag["kind"] == "persona_echo" and flag["chars"] >= 40


def write_session(tmp_path, events):
    session = tmp_path / "s1"
    session.mkdir()
    with (session / "personas.jsonl").open("w", encoding="utf-8") as fh:
        for e in events:
            fh.write(json.dumps(e) + "\n")
        fh.write("{not json\n")
    return session


class FakeStore:
    def __init__(self, results):
        self.results = results

    def trace(self, request_id):
        return self.results.get(request_id)


def test_session_failures_counts_replies_and_persona_echoes(tmp_path):
    reply_text = (
        "Una respuesta larga del modelo que la persona va a copiar entera sin cambiar nada."
    )
    events = [
        {"kind": "start", "personas": [{"id": "es-a", "lang": "es"}, {"id": "en-b", "lang": "en"}]},
        {"kind": "message", "persona": "es-a", "text": "Hola"},
        {"kind": "message", "persona": "en-b", "text": "Hi"},
        {"kind": "reply", "persona": "es-a", "request_id": "r1", "text": reply_text},
        {"kind": "reply", "persona": "en-b", "request_id": "r2", "text": "Hello"},
        {"kind": "message", "persona": "es-a", "text": reply_text[10:70]},
        {"kind": "reply", "persona": "en-b", "request_id": "r3", "text": "gone"},
    ]
    session = write_session(tmp_path, events)
    store = FakeStore(
        {
            "r1": (result(reply_text, "length"), {}),
            "r2": (result("Hello"), {}),
        }
    )
    out = session_failures(session, store, fake_scorers())
    assert out["replies"]["r1"]["flags"][0]["kind"] == "limit"
    assert out["replies"]["r1"]["lang"] == "es"
    assert out["replies"]["r2"]["flags"] == []
    assert out["replies"]["r3"]["flags"] == [] and out["replies"]["r3"]["missing_trace"] is True
    assert out["counts"]["replies"] == 3
    assert out["counts"]["scored"] == 2
    assert out["counts"]["flagged"] == 1
    assert out["counts"]["by_kind"]["limit"] == 1
    assert out["counts"]["by_lang"]["es"]["by_kind"] == {"limit": 1}
    # the echo is keyed by the event's index among the valid lines, as the sessions API numbers them
    assert list(out["persona_messages"]) == ["5"]
    assert out["persona_messages"]["5"]["flags"][0]["kind"] == "persona_echo"
    assert out["persona_counts"] == {"messages": 3, "flagged": 1, "by_kind": {"persona_echo": 1}}
    assert "sin revisión humana" in out["note"]


def test_flags_carry_the_spans_to_highlight():
    seq = "uno dos tres cuatro cinco seis"
    text = f"Primero. {seq} {seq}, y {seq}."
    loop = loop_flag(text)
    assert [text[a:b] for a, b in loop["spans"]] == [seq, seq, seq]
    reply = "La ecuación tiene dos soluciones reales cuando el discriminante es positivo."
    message = "Ok: soluciones reales cuando el discriminante es positivo. Y si no"
    a, b = echo_flag(message, reply)["spans"][0]
    assert message[a:b] in reply and b - a >= 40


def test_wrong_language_spans_are_the_failing_lines():
    text = "Hola, ¿cómo estás hoy?\nThis line is English text.\n\nOtra línea en castellano."
    scorers = fake_scorers(passes=False)
    scorers = Scorers(
        text=lambda result, manifest: text,
        broken=scorers.broken,
        language=scorers.language,
        line_fails=lambda line, lang: line.startswith("This"),
    )
    (flag,) = reply_flags(result(text), {}, "es", scorers)
    assert [text[a:b] for a, b in flag["spans"]] == ["This line is English text."]


def test_broken_word_spans_come_from_the_detector_rows():
    def broken(result, manifest, lang):
        return [
            {
                "kind": "word",
                "word": "dos",
                "context": "c",
                "subtype": "duplicate",
                "broken": True,
                "char_start": 12,
                "char_end": 15,
            }
        ]

    base = fake_scorers()
    scorers = Scorers(text=base.text, broken=broken, language=base.language)
    (flag,) = reply_flags(result("la ecuación dos dos"), {}, "es", scorers)
    assert (flag["words"][0]["start"], flag["words"][0]["end"]) == (12, 15)


def test_loop_label_matches_the_highlight_when_occurrences_overlap():
    """Inspector finding 2026-12-05: "la" x 14 said "se repite 9 veces" but highlighted 2 spans.
    Now the unit is "la", one span covers the run, and the count is 14."""
    text = "Dijo " + " ".join(["la"] * 14) + " y se fue."
    flag = loop_flag(text)
    assert flag["phrase"] == "la" and flag["repeats"] == 14
    assert [text[a:b] for a, b in flag["spans"]] == [" ".join(["la"] * 14)]
    no = loop_flag(" ".join(["no"] * 8))
    assert (no["phrase"], no["repeats"], len(no["spans"])) == ("no", 8, 1)


def test_loop_of_a_two_word_unit():
    text = " ".join(["muy bien"] * 5)
    flag = loop_flag(text)
    assert flag["phrase"] == "muy bien" and flag["repeats"] == 5 and len(flag["spans"]) == 1
