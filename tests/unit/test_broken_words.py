"""Broken-word scorer on hand-built traces (real Spanish words, chosen token splits and reveal
steps). Uses the real Spanish lexicon (pyspellchecker es + wordfreq); no model, no tokenizer."""

import random

import pytest

from dllm_planners.analysis.aggregate import bootstrap_replicates
from dllm_planners.metrics.broken_words import SCORER, score_sample
from dllm_planners.metrics.words import normalise, skip_reason
from tests.support.word_traces import STOP_TEXT, make_manifest, make_result, toks


def words(rows):
    return [r for r in rows if r["kind"] == "word"]


def by_word(rows):
    return {r["word"]: r for r in words(rows)}


def score(tokens, **kwargs):
    return score_sample(make_result(tokens, **kwargs), make_manifest())


def test_rows_carry_the_scorer_and_one_sample_row():
    rows = score(toks("La", (["casa"], [1])))
    assert all(r["scorer"] == SCORER == "broken_words@1" for r in rows)
    assert [r["kind"] for r in rows].count("sample") == 1


def test_co_revealed_requires_same_fwd():
    rows = score(
        toks(
            "El",
            (["equ", "ipo"], [3, 3]),  # same fwd: co-revealed
            (["gan", "ó"], [4, 5]),  # different fwds: not co-revealed
            (["parti", "do", "s"], [6, 7, 6]),  # two of three share a fwd: co-revealed
            "hoy",
        )
    )
    w = by_word(rows)
    assert w["equipo"]["co_revealed"] is True and w["equipo"]["pieces"] == 2
    assert w["ganó"]["co_revealed"] is False
    assert w["partidos"]["co_revealed"] is True and w["partidos"]["pieces"] == 3
    assert w["El"]["pieces"] == 1 and w["El"]["co_revealed"] is None
    assert w["hoy"]["multi_token"] is False


def test_oov_normalises_punctuation_and_skips_names_numbers():
    rows = score(
        toks(
            (["¿", "Có", "mo"], [1, 1, 1]),  # sentence start, punctuation stripped, in dict
            (["est", "ás?"], [2, 2]),  # a mixed token ("ás?") is a piece
            (["Ho", "la", "."], [3, 3, 4]),
            (["Mart", "ínez"], [5, 5]),  # sentence start after "." : scored
            "habló",
            "con",
            (["Gonz", "ález"], [6, 6]),  # capitalised mid-sentence: proper noun, skipped
            (["sob", "re"], [7, 7]),
            (["3", "er"], [8, 8]),  # digits: skipped
            (["12", "34"], [8, 8]),  # no letter at all: excluded
            (["ON", "U"], [9, 9]),  # acronym: skipped
            (["«", "pose", "sación", "»,"], [10, 10, 10, 10]),  # broken word in quotes
            (["—"], [11]),  # empty after normalisation: not a word
            (["gol", "aro", "."], [12, 12, 12]),
        )
    )
    w = by_word(rows)
    assert "—" not in w
    assert w["¿Cómo"]["norm"] == "cómo" and w["¿Cómo"]["oov"] is False
    assert w["estás?"]["norm"] == "estás" and w["estás?"]["oov"] is False
    assert w["Hola."]["oov"] is False
    assert w["Martínez"]["skip"] is None  # sentence start: scored (and Martínez is in wordfreq)
    assert w["González"]["skip"] == "proper_noun" and w["González"]["oov"] is None
    assert w["3er"]["skip"] == "digits" and w["3er"]["oov"] is None
    assert w["1234"]["skip"] == "no_letters" and w["1234"]["dup"] is None
    assert w["ONU"]["skip"] == "acronym" and w["ONU"]["oov"] is None
    assert w["«posesación»,"]["norm"] == "posesación"
    assert w["«posesación»,"]["oov"] is True
    assert w["«posesación»,"]["pieces"] == 2 and w["«posesación»,"]["n_tokens"] == 4
    assert w["¿Cómo"]["pieces"] == 2 and w["golaro."]["pieces"] == 2
    # every word checked above is multi-token over its non-punctuation pieces
    assert all(r["multi_token"] for r in words(rows) if r["word"] not in ("habló", "con"))
    assert w["golaro."]["oov"] is True
    assert w["sobre"]["oov"] is False
    # positions count only real words, in order
    positions = [r["position"] for r in words(rows)]
    assert positions == list(range(len(positions)))


def test_normalise_and_skip_rules():
    assert normalise("¡«Hola!»") == "hola"
    assert normalise("(…)") == ""
    assert skip_reason("París", sentence_start=False) == "proper_noun"
    assert skip_reason("París", sentence_start=True) is None
    assert skip_reason("UE", sentence_start=True) == "acronym"
    assert skip_reason("2x", sentence_start=False) == "digits"
    assert skip_reason("casa", sentence_start=False) is None


def test_sentence_start_after_newline_and_question_mark():
    rows = score(toks("Bien", "hecho?", (["Gr", "acias"], [5, 5])))
    assert by_word(rows)["Gracias"]["skip"] is None
    rows = score([("uno", 0), ("\n", 1), ("Dos", 2), (" tres", 3)])
    assert by_word(rows)["Dos"]["skip"] is None


def test_min_conf_zipf_and_pieces():
    rows = score([("El", 0, 0.8), (" equ", 1, 0.4), ("ipo", 1, 0.7)])
    w = by_word(rows)["equipo"]
    assert w["min_conf"] == pytest.approx(0.4)
    assert w["piece_texts"] == [" equ", "ipo"]
    assert w["zipf"] > 4


def test_dup_detects_equipo_equipo():
    rows = score(
        toks(
            "el",
            (["equ", "ipo"], [3, 4]),
            (["equ", "ipo."], [4, 6]),  # dup, and one piece shares fwd 4 with the first copy
            "Muy",
            (["muy"], [9]),  # dup ("Muy" == "muy" after normalisation), no shared fwd
            "bien",
        )
    )
    ws = words(rows)
    assert [r["dup"] for r in ws] == [None, False, True, False, True, False]
    assert ws[2]["dup_co_revealed"] is True and ws[2]["pair_co_revealed"] is True
    assert ws[4]["dup_co_revealed"] is False
    assert ws[1]["pair_co_revealed"] is False  # "el"(fwd 0) vs "equipo"(3, 4)


def test_scorer_ignores_text_after_stop():
    rows = score(
        toks("La", (["ca", "sa"], [1, 1])),
        after_stop=[(" xqzwv", 2), (" golaro", 3)],
    )
    assert [r["word"] for r in words(rows)] == ["La", "casa"]
    for r in words(rows):  # the context sentence has no terminal punctuation: still cut
        assert STOP_TEXT not in r["context"] and "xqzwv" not in r["context"]
    sample = next(r for r in rows if r["kind"] == "sample")
    assert sample["n_words"] == 2


def test_stop_token_glued_to_last_word_is_cut():
    rows = score(toks("La", (["ca", "sa", "."], [1, 1, 2])))
    assert by_word(rows)["casa."]["pieces"] == 2


def test_punctuation_token_is_not_a_piece():
    rows = score(toks("La", (["casa", "."], [1, 1]), "Y", (["bien", ".\n\n"], [3, 3])))
    for word in ("casa.", "bien."):
        w = by_word(rows)[word]
        assert w["pieces"] == 1 and w["multi_token"] is False
        assert w["co_revealed"] is None and w["oov"] is None
    # pair exposure ignores punctuation tokens too: "." shares fwd 5 with "Sí" but is no piece
    rows = score([("Es", 0), (" casa", 1), (".", 5), (" Sí", 5)])
    assert by_word(rows)["Sí"]["pair_co_revealed"] is False


def test_words_without_letters_are_not_counted_or_duplicated():
    rows = score(toks("|", "a", "|", "|", "b", "##", "##", (["=", "+"], [20, 20]), "fin"))
    w = words(rows)
    no_letters = [r for r in w if r["norm"] in ("|", "##", "=+")]
    assert no_letters and all(r["skip"] == "no_letters" for r in no_letters)
    assert not any(r["dup"] for r in w)  # "| |" and "## ##" are not duplicates
    sample = next(r for r in rows if r["kind"] == "sample")
    assert sample["n_words"] == 3  # a, b, fin


def test_last_word_cut_by_length_is_excluded():
    rows = score(toks("La", (["ca", "sa"], [1, 1]), (["gol", "ar"], [2, 2])), stop=False)
    w = by_word(rows)
    assert w["golar"]["skip"] == "cut_by_length" and w["golar"]["oov"] is None
    assert w["casa"]["skip"] is None


def test_word_with_special_piece_is_excluded():
    rows = score([("La", 0), (" ca", 1), ("<|mask|>", 1), (" bien", 2)])
    assert by_word(rows)["ca<|mask|>"]["skip"] == "special"


# Common Spanish words of several pieces; each is corrupted by substituting or deleting letters.
KNOWN = [
    "partícula",
    "atmósfera",
    "posición",
    "árbitro",
    "longitud",
    "equipo",
    "jugador",
    "pelota",
    "temperatura",
    "importante",
    "diferente",
    "gobierno",
    "ciudad",
    "historia",
    "problema",
    "ejemplo",
    "momento",
    "trabajo",
    "información",
    "desarrollo",
    "sociedad",
    "conocimiento",
    "naturaleza",
    "científico",
    "luz",
    "computadora",
    "ventana",
    "montaña",
    "estudiante",
    "universidad",
]


def corrupt(word: str, rng: random.Random) -> str:
    """Replace one interior letter by a consonant cluster or delete two letters (never only an
    accent: dropping an accent is a known false negative, see the report)."""
    if len(word) <= 4:
        return word + "rq"
    i = rng.randrange(1, len(word) - 2)
    if rng.random() < 0.5:
        return word[:i] + "zq" + word[i + 1 :]
    return word[:i] + word[i + 2 :]


# Corruptions (from `corrupt` with seed 0) that are real Spanish words, listed by hand: "monto"
# (an amount) and "pota" (a squid) [not checked against the RAE dictionary in this session; a
# human should confirm]. Only these leave the recall denominator; "cdad" (an abbreviation of
# "ciudad", not a word) stays in and counts as a miss.
REAL_WORD_CORRUPTIONS = {"pota", "monto"}


def test_injected_misspellings_are_flagged():
    rng = random.Random(0)
    corrupted = [corrupt(w, rng) for w in KNOWN]
    assert set(corrupted) >= REAL_WORD_CORRUPTIONS  # the hand list matches the seeded draw
    corrupted = [bad for bad in corrupted if bad not in REAL_WORD_CORRUPTIONS]
    tokens = []
    for i, bad in enumerate(corrupted):
        half = len(bad) // 2
        tokens += [((" " if i else "") + bad[:half], 2 * i), (bad[half:], 2 * i + 1)]
    rows = score(tokens)
    scored = [r for r in words(rows) if r["skip"] is None]
    assert len(scored) == len(corrupted) == len(KNOWN) - len(REAL_WORD_CORRUPTIONS)
    flagged = sum(bool(r["oov"]) for r in scored)
    assert flagged / len(scored) >= 0.9, [r["norm"] for r in scored if not r["oov"]]


def test_clean_words_are_not_flagged():
    tokens = []
    for i, w in enumerate(KNOWN):
        half = len(w) // 2
        tokens += [((" " if i else "") + w[:half], i), (w[half:], i)]
    rows = score(tokens)
    assert not any(r["oov"] for r in words(rows))


def test_bootstrap_clusters_by_prompt():
    # Prompt A: 10 multi-token words, all OOV; prompt B: 10, none. A word-level bootstrap would
    # give rates like 0.3 or 0.7; resampling whole prompts gives only 0, 0.5 or 1.
    units = {"A": {"num": 10, "den": 10}, "B": {"num": 0, "den": 10}}

    def rate(total):
        return total["num"] / total["den"] if total["den"] else None

    reps = bootstrap_replicates(units, [rate], n_resamples=2000, seed=0)[0]
    assert len(reps) == 2000
    assert set(reps) <= {0.0, 0.5, 1.0}
    assert set(reps) == {0.0, 0.5, 1.0}
    assert reps == bootstrap_replicates(units, [rate], n_resamples=2000, seed=0)[0]


def test_words_out_mismatch_is_an_error():
    result = make_result(toks("La", "casa"))
    result["totals"]["words_out"] = 5
    with pytest.raises(ValueError, match="words_out"):
        score_sample(result, make_manifest())


class TextTokenizer:
    """decode = concatenation of each id's text (enough for char_spans)."""

    def __init__(self, texts):
        self.texts = texts

    def decode(self, ids, **_kwargs):
        return "".join(self.texts[i] for i in ids)

    def convert_ids_to_tokens(self, ids):
        return [self.texts[i] for i in ids]


def test_old_trace_without_char_spans_loads_the_tokenizer(tmp_path):
    from dllm_planners.metrics.broken_words import score_run
    from tests.support.word_traces import write_run

    result = make_result(toks("El", (["equ", "ipo"], [1, 1]), (["gol", "aro"], [2, 3])))
    texts = {t["id"]: result["output_text"][slice(*t["char_span"])] for t in result["tokens"]}
    old = {
        **result,
        "tokens": [{k: v for k, v in t.items() if k != "char_span"} for t in result["tokens"]],
    }
    tok = TextTokenizer(texts)
    calls = []

    def loader(hf_id, revision, trust):
        calls.append((hf_id, revision, trust))
        return tok

    # a second sample (ids 100+i map to the same texts: the fake tokenizer is per run)
    second = make_result(
        toks("El", (["equ", "ipo"], [1, 2]), (["gol", "aro"], [3, 3])), sample_id="p2"
    )
    strip = [{k: v for k, v in t.items() if k != "char_span"} for t in second["tokens"]]
    old_second = {**second, "tokens": strip}
    new_run = write_run(tmp_path / "new", make_manifest("new"), [result, second])
    old_run = write_run(tmp_path / "old", make_manifest("new"), [old, old_second])
    assert score_run(old_run, tokenizer_loader=loader) == score_run(new_run)
    assert calls == [("fake/qwen3-0.6b-mdlm", "0" * 40, True)]  # once per run, two samples
    score_run(new_run, tokenizer_loader=loader)
    assert len(calls) == 1  # a complete trace never loads a tokenizer
