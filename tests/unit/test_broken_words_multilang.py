"""`broken_words@2` beyond Spanish and English: German, French, Russian, Bengali, Swahili and
Telugu (script-aware, unvalidated), and the languages without whitespace word boundaries that it
refuses. Fake-lexicon tests check the logic; the real-dictionary tests at the end run only when
the pinned Hunspell dictionaries are in the local cache (`scripts/fetch_dictionaries.py`)."""

import pytest

from dllm_planners.metrics import broken_words_v2 as v2
from dllm_planners.metrics import hunspell
from tests.support.fake_lexicon import EN_WORDS, ES_WORDS, FakeLexicon
from tests.support.word_traces import make_manifest, make_result, toks

DE_WORDS = {"Der", "der", "Das", "das", "Hund", "Haus", "ist", "groß", "im", "Garten", "sehr"}
FR_WORDS = {"la", "le", "maison", "est", "grande", "et", "camion", "rouge", "chat"}
RU_WORDS = {"мы", "дом", "большой", "город", "это", "наш", "и"}
BN_WORDS = {"আমি", "ভাত", "খাই", "বাংলাদেশ", "আমার", "দেশ"}
SW_WORDS = {"watoto", "wanacheza", "shuleni", "nyumba", "kubwa", "ni"}
TE_WORDS = {"నేను", "తెలుగు", "భాష", "చాలా", "మంచి", "పుస్తకం"}

LEX = FakeLexicon(
    {
        "es": ES_WORDS,
        "en": EN_WORDS,
        "de": DE_WORDS,
        "fr": FR_WORDS,
        "ru": RU_WORDS,
        "bn": BN_WORDS,
        "sw": SW_WORDS,
        "te": TE_WORDS,
    },
    prefix_words={
        "de": ["haus", "garten"],
        "fr": ["maison", "camion"],
        "ru": ["дом", "город"],
        "bn": ["বাংলাদেশ"],
        "sw": ["nyumba"],
        "te": ["తెలుగు"],
    },
)


def words(tokens, lang, lexicon=LEX, **kw):
    rows = v2.score_sample(make_result(tokens), make_manifest(), lang=lang, lexicon=lexicon, **kw)
    return [r for r in rows if r["kind"] == "word"]


def by_norm(rows):
    return {r["norm"]: r for r in rows}


def n_broken(rows):
    return sum(1 for r in rows if r["broken"])


def test_supported_and_unsupported_languages():
    assert v2.SUPPORTED_LANGS == ("es", "en", "de", "fr", "ru", "bn", "sw", "te")
    assert v2.UNSUPPORTED_LANGS == ("ja", "zh", "th")
    assert v2.DETECTOR == "det2" and v2.WORDS_STAMP == "letters+nlcut+det2"


@pytest.mark.parametrize("lang", ["ja", "zh", "th"])
def test_languages_without_spaces_between_words_raise(lang):
    with pytest.raises(ValueError, match="no whitespace word boundaries"):
        v2.score_sample(make_result(toks("x")), make_manifest(), lang=lang, lexicon=LEX)


def test_the_foreign_partner_is_english_except_for_english():
    assert v2.OTHER_LANG["en"] == "es" and v2.OTHER_LANG["es"] == "en"
    for lang in ("de", "fr", "ru", "bn", "sw", "te"):
        assert v2.OTHER_LANG[lang] == "en"
    # an English word in a French output is foreign, not broken
    w = by_norm(words(toks("le", (["wat", "er"], [1, 2])), "fr"))["water"]
    assert w["foreign"] is True and w["broken"] is False


# --- correct sentences and planted errors, one language at a time ---


def test_german_correct_sentence_and_capitalised_nouns_are_checked():
    rows = words(toks("Der", "Hund", "ist", "im", (["Gar", "ten"], [4, 5]), "sehr", "groß"), "de")
    assert n_broken(rows) == 0
    garten = by_norm(rows)["garten"]
    assert garten["skip"] is None and garten["in_lexicon"] is True  # no proper_noun skip in de


def test_german_truncation_haus_to_hau():
    rows = words(toks("Das", (["Ha", "us"], [1, 2]), "ist", (["Ha", "u"], [3, 3])), "de")
    hau = rows[3]
    assert hau["norm"] == "hau" and hau["skip"] is None
    assert hau["non_word"] is True and hau["truncation_of"] == "haus" and hau["broken"] is True


def test_proper_noun_skip_stays_on_outside_german():
    for lang, tokens in (
        ("es", toks("la", "casa", (["Barce", "lona"], [3, 4]))),
        ("fr", toks("la", "maison", (["Barce", "lona"], [3, 4]))),
    ):
        assert by_norm(words(tokens, lang))["barcelona"]["skip"] == "proper_noun"


def test_french_correct_sentence():
    rows = words(toks("la", (["mai", "son"], [1, 2]), "est", "grande"), "fr")
    assert n_broken(rows) == 0 and by_norm(rows)["maison"]["in_lexicon"] is True


def test_french_splice_mais_plus_a_donor_suffix():
    # "mais" (prefix of "maison") + "ion" (continuation of the donor "camion"): a splice
    tokens = toks("la", "maison", "et", "le", "camion", (["mais", "ion"], [6, 6]))
    w = by_norm(words(tokens, "fr"))["maision"]
    assert w["splice"] is True and w["subtype"] == "splice" and w["broken"] is True
    assert (w["splice_prefix"], w["splice_suffix"]) == ("mais", "ion")
    assert w["splice_donor"] == "camion" and w["splice_prefix_word"] == "maison"


def test_russian_correct_sentence_and_truncation():
    rows = words(toks("это", "наш", (["го", "род"], [2, 3])), "ru")
    assert n_broken(rows) == 0
    rows = words(toks("это", "наш", (["д", "о"], [2, 2])), "ru")
    w = by_norm(rows)["до"]
    assert w["skip"] is None and w["non_word"] is True and w["truncation_of"] == "дом"


def test_script_is_per_language():
    # a Latin word in a Russian output is in another script; a Cyrillic word in Spanish too
    rows = words(toks("это", (["wat", "er"], [1, 2]), "дом"), "ru")
    assert [r["skip"] for r in rows] == [None, "other_script", None]
    rows = words(toks("el", (["го", "род"], [1, 2]), "agua"), "es")
    assert rows[1]["skip"] == "other_script"
    # Swahili is written in Latin script: no other_script skip
    assert all(r["skip"] is None for r in words(toks("watoto", "wanacheza"), "sw"))


def test_bengali_vowel_signs_stay_inside_the_word():
    # ে (U+09C7) is a combining mark, not a letter: a \p{L}+ run would cut the word there
    rows = words(toks("আমি", (["বাংলা", "দেশ"], [1, 2])), "bn")
    assert [r["word"] for r in rows] == ["আমি", "বাংলাদেশ"]
    assert all(r["skip"] is None for r in rows) and n_broken(rows) == 0


def test_bengali_truncation():
    w = by_norm(words(toks("আমার", (["বাংলা", "দে"], [1, 1])), "bn"))["বাংলাদে"]
    assert w["non_word"] is True and w["truncation_of"] == "বাংলাদেশ" and w["broken"] is True


def test_telugu_correct_sentence_and_truncation():
    rows = words(toks("నేను", (["తెలు", "గు"], [1, 2]), "చాలా", "మంచి"), "te")
    assert [r["word"] for r in rows] == ["నేను", "తెలుగు", "చాలా", "మంచి"]
    assert n_broken(rows) == 0
    w = by_norm(words(toks("నేను", (["తెలు", "గ"], [1, 1])), "te"))["తెలుగ"]
    assert w["non_word"] is True and w["truncation_of"] == "తెలుగు"


def test_swahili_correct_sentence_and_truncation():
    rows = words(toks("watoto", (["wana", "cheza"], [1, 2]), "shuleni"), "sw")
    assert n_broken(rows) == 0
    w = by_norm(words(toks("ni", (["nyu", "mb"], [1, 1])), "sw"))["nyumb"]
    assert w["non_word"] is True and w["truncation_of"] == "nyumba"


def test_latin_words_keep_the_letter_run_split():
    # es/en words are still \p{L}+ runs: a combining mark (here U+0301) ends a Latin word
    rows = words(toks("café", "agua"), "es")
    assert [r["word"] for r in rows] == ["cafe", "agua"]


def test_wordfreq_is_not_used_where_it_lacks_the_language(tmp_path):
    # wordfreq answers 'sw' and 'te' with ENGLISH frequencies (nearest match): never ask it
    lex = v2.HunspellLexicon(tmp_path)
    for lang in ("sw", "te"):
        assert lex.zipf("the", lang) == 0.0
        assert lex.prefix_words(lang) == ()
    assert v2.ZIPF_LANGS == frozenset({"es", "en", "de", "fr", "ru", "bn"})


# --- the real dictionaries (skipped unless fetched) ---

REAL_LANGS = ("en", "de", "fr", "ru", "sw", "te")


def _cached() -> bool:
    return all((hunspell.DEFAULT_DICT_DIR / n).is_file() for n in hunspell.files_of(REAL_LANGS))


# Short truncations often pass at tau 1.5 on wordfreq alone ("Garte" Zipf 1.76 in de, "maiso"
# 1.53 in fr, "shul" 2.21 in en) or are real words ("Hau", "горд", "до"): the planted ones here
# are long-word truncations [measured: 2026-11-27, these dictionaries and wordfreq].
REAL_CASES = {
    # lang: (correct sentence, (a sentence with a planted broken word, its norm))
    "de": (
        toks("Die", "Kinder", "spielen", "im", (["Kinder", "garten"], [4, 5])),
        (toks("Die", "Kinder", "spielen", "im", (["Kinder", "gar"], [4, 4])), "kindergar"),
    ),
    "fr": (
        toks("le", "chat", "dort", "dans", "la", (["biblio", "thèque"], [5, 6])),
        (toks("le", "chat", "dort", "dans", "la", (["biblio", "thè"], [5, 5])), "bibliothè"),
    ),
    "ru": (
        toks("мы", "живём", "в", "большом", (["го", "роде"], [4, 5])),
        (toks("мы", "были", "в", (["библи", "оте"], [3, 3])), "библиоте"),
    ),
    "bn": (
        toks("আমি", "ভাত", "খাই", (["বাংলা", "দেশ"], [3, 4])),
        (toks("আমি", "ভাত", "খাই", (["বাংলা", "দে"], [3, 3])), "বাংলাদে"),
    ),
    "sw": (
        toks("watoto", (["wana", "cheza"], [1, 2]), "shuleni"),
        (toks("watoto", (["wana", "chez"], [1, 1]), "shuleni"), "wanachez"),
    ),
    "te": (
        toks("నేను", (["తెలు", "గు"], [1, 2]), "చాలా", "మంచి", "భాష"),
        (toks("నేను", (["తెలు", "గ"], [1, 1]), "చాలా"), "తెలుగ"),
    ),
}


@pytest.mark.skipif(not _cached(), reason="Hunspell dictionaries not fetched")
@pytest.mark.parametrize("lang", sorted(REAL_CASES))
def test_real_dictionaries(lang):
    lex = v2.HunspellLexicon()
    good, (bad, norm) = REAL_CASES[lang]
    rows = words(good, lang, lexicon=lex)
    assert n_broken(rows) == 0, [(r["word"], r["subtype"]) for r in rows if r["broken"]]
    w = by_norm(words(bad, lang, lexicon=lex))[norm]
    assert w["non_word"] is True and w["broken"] is True, w


# --- prefix lexicon (Codex finding 9) ---


def _fake_wordfreq(monkeypatch, wordlist):
    import sys
    import types

    mod = types.ModuleType("wordfreq")
    mod.iter_wordlist = lambda lang: iter(wordlist)  # type: ignore[attr-defined]
    mod.zipf_frequency = lambda w, lang: 4.0  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wordfreq", mod)


def test_bengali_prefix_lexicon_keeps_words_with_vowel_signs(tmp_path, monkeypatch):
    # a Bengali word with vowel signs and an anusvara (category M*) is not str.isalpha, but it
    # is one scorer word
    bangla = "বাংলা"
    assert not bangla.isalpha()
    bhat = "ভাত"
    split = "বা-ংলা"
    _fake_wordfreq(monkeypatch, [bangla, bhat, "00টি", "১", "a b", split])
    got = v2.HunspellLexicon(tmp_path).prefix_words("bn")
    assert bangla in got and bhat in got
    assert not {"00টি", "১", "a b", split} & set(got)


def test_es_en_prefix_lexicons_are_unchanged(tmp_path, monkeypatch):
    # es/en keep the exact `str.isalpha` + Zipf filter: same list as the old comprehension
    wordlist = ["económico", "niño", "a1", "don't", "x-y", "über", "é", "word"]
    _fake_wordfreq(monkeypatch, wordlist)
    for lang in ("es", "en"):
        old = tuple(sorted({w for w in wordlist if w.isalpha()}))
        assert v2.HunspellLexicon(tmp_path).prefix_words(lang) == old
