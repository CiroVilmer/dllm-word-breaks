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
            (["¿", "Cómo"], [1, 1]),  # sentence start, punctuation stripped: a word, in dict
            (["est", "ás?"], [2, 2]),
            (["Hola", "."], [3, 4]),
            (["Mart", "ínez"], [5, 5]),  # sentence start after "." : scored
            "habló",
            "con",
            (["Gonz", "ález"], [6, 6]),  # capitalised mid-sentence: proper noun, skipped
            (["sob", "re"], [7, 7]),
            (["12", "34"], [8, 8]),  # digits: skipped
            (["ON", "U"], [9, 9]),  # acronym: skipped
            (["«", "posesación", "»,"], [10, 10, 10]),  # broken word in quotes
            (["—"], [11]),  # empty after normalisation: not a word
            (["golaro", "."], [12, 12]),
        )
    )
    w = by_word(rows)
    assert "—" not in w
    assert w["¿Cómo"]["norm"] == "cómo" and w["¿Cómo"]["oov"] is False
    assert w["estás?"]["norm"] == "estás" and w["estás?"]["oov"] is False
    assert w["Hola."]["oov"] is False
    assert w["Martínez"]["skip"] is None  # sentence start: scored (and Martínez is in wordfreq)
    assert w["González"]["skip"] == "proper_noun" and w["González"]["oov"] is None
    assert w["1234"]["skip"] == "digits" and w["1234"]["oov"] is None
    assert w["ONU"]["skip"] == "acronym" and w["ONU"]["oov"] is None
    assert w["«posesación»,"]["norm"] == "posesación"
    assert w["«posesación»,"]["oov"] is True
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
    assert by_word(rows)["casa."]["pieces"] == 3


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


def test_injected_misspellings_are_flagged():
    from dllm_planners.metrics.words import get_lexicon

    lexicon = get_lexicon()
    rng = random.Random(0)
    corrupted = []
    for w in KNOWN:
        bad = corrupt(w, rng)
        assert lexicon.known(w) or lexicon.zipf(w) >= 1.5, w  # the clean word passes
        if lexicon.known(bad) or lexicon.zipf(bad) >= 1.5:  # corrupted into a real word: skip
            continue
        corrupted.append(bad)
    assert len(corrupted) >= 25
    tokens = []
    for i, bad in enumerate(corrupted):
        half = len(bad) // 2
        tokens += [((" " if i else "") + bad[:half], 2 * i), (bad[half:], 2 * i + 1)]
    rows = score(tokens)
    scored = [r for r in words(rows) if r["oov"] is not None]
    assert len(scored) == len(corrupted)
    flagged = sum(r["oov"] for r in scored)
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

    new_run = write_run(tmp_path / "new", make_manifest("new"), [result])
    old_run = write_run(tmp_path / "old", make_manifest("new"), [old])
    assert score_run(old_run, tokenizer_loader=loader) == score_run(new_run)
    assert calls == [("fake/qwen3-0.6b-mdlm", "0" * 40, True)]
    score_run(new_run, tokenizer_loader=loader)
    assert len(calls) == 1  # a complete trace never loads a tokenizer
