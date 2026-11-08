"""Edge cases of `broken_words@2` found in review: tau boundaries and a primary tau outside TAUS,
foreign by the other language's Zipf, splice conditions (donor in the lexicon, no prefix word,
donor after the word, one-word deformations, leading punctuation), skips read on the enclosing
chunk (URL, email, LaTeX, digits) and empty-text pieces. Fake lexicon; v1 is checked unchanged
where it matters."""

from dllm_planners.analysis.broken_words_v2 import summary_rows_v2
from dllm_planners.metrics import broken_words as v1
from dllm_planners.metrics import broken_words_v2 as v2
from tests.support.fake_lexicon import fake_lexicon
from tests.support.word_traces import make_manifest, make_result, toks

LEX = fake_lexicon()


def words(tokens, lang="es", lexicon=LEX, **kw):
    rows = v2.score_sample(make_result(tokens), make_manifest(), lang=lang, lexicon=lexicon, **kw)
    return [r for r in rows if r["kind"] == "word"]


def by_norm(rows):
    return {r["norm"]: r for r in rows}


def test_zipf_equal_to_tau_is_in_the_lexicon():
    lex = fake_lexicon(zipf={("es", "zorbal"): 1.5})
    w = by_norm(words(toks("el", (["zor", "bal"], [1, 1])), lexicon=lex))["zorbal"]
    assert w["by_tau"]["1.5"]["in_lexicon"] is True and w["by_tau"]["1.5"]["broken"] is False
    assert w["by_tau"]["2.0"]["in_lexicon"] is False and w["by_tau"]["2.0"]["non_word"] is True


def test_foreign_by_the_other_languages_zipf_only():
    lex = fake_lexicon(zipf={("en", "blorpy"): 1.8})
    w = by_norm(words(toks("el", (["blor", "py"], [1, 1])), lexicon=lex))["blorpy"]
    assert w["in_hunspell_other"] is False and w["zipf_other"] == 1.8
    assert w["by_tau"]["1.5"]["foreign"] is True and w["by_tau"]["1.5"]["broken"] is False
    assert w["by_tau"]["2.0"]["foreign"] is False and w["by_tau"]["2.0"]["non_word"] is True


def test_primary_tau_outside_taus_is_stored_and_summarised():
    rows = v2.score_sample(
        make_result(toks("el", (["econ", "óm"], [1, 1]))),
        make_manifest(),
        lang="es",
        lexicon=LEX,
        tau=1.8,
    )
    w = by_norm(r for r in rows if r["kind"] == "word")["económ"]
    assert set(w["by_tau"]) == {"1.5", "1.8", "2.0"}
    assert w["tau"] == 1.8 and w["broken"] is True and w["by_tau"]["1.8"]["broken"] is True
    assert sorted({s["tau"] for s in summary_rows_v2(rows)}) == [1.5, 1.8, 2.0]


def test_splice_donor_must_be_in_the_lexicon():
    # "xpresión" ends in "ión" but is not a word: no donor, so a plain non-word
    rows = words(toks("la", "temperatura", "y", "xpresión", (["temper", "ión"], [4, 4])))
    w = by_norm(rows)["temperión"]
    assert w["splice"] is False and w["non_word"] is True


def test_splice_needs_a_prefix_word():
    rows = words(toks("la", "presión", "sube", (["zq", "ión"], [3, 3])))
    w = by_norm(rows)["zqión"]
    assert w["splice"] is False and w["non_word"] is True


def test_splice_donor_can_come_after_the_word():
    rows = words(toks("la", "temperatura", (["temper", "ión"], [2, 2]), "y", "la", "presión"))
    w = by_norm(rows)["temperión"]
    assert w["splice"] is True and w["splice_donor"] == "presión"


def test_a_deformation_of_one_output_word_is_not_a_splice():
    lex = fake_lexicon(es={"análisis", "temperación"})
    # "foto|sis": "fotosíntesis" in the output starts with "foto" and ends with "sis"
    tokens = toks("la", "fotosíntesis", "y", "el", "análisis", (["foto", "sis"], [5, 5]))
    assert by_norm(words(tokens, lexicon=lex))["fotosis"]["splice"] is False
    # the prefix word must not end with the suffix either: "temperación" explains "temper|ión"
    tokens = toks("la", "temperación", "y", "la", "presión", (["temper", "ión"], [5, 5]))
    w = by_norm(words(tokens, lexicon=lex))["temperión"]
    assert w["splice"] is False and w["non_word"] is True


def test_splice_offsets_skip_leading_punctuation():
    tokens = toks("la", "temperatura", "y", "la", "presión", (["¿temper", "ión?"], [5, 5]))
    w = by_norm(words(tokens))["temperión"]
    assert (w["splice_prefix"], w["splice_suffix"]) == ("temper", "ión")


def test_urls_emails_latex_and_digits_are_read_on_the_enclosing_chunk():
    tokens = toks(
        "ver",
        (["https://exam", "ple.com/pagina"], [1, 1]),
        (["www.ejem", "plo.org"], [2, 2]),
        (["ana@cor", "reo.com"], [3, 3]),
        (["\\al", "pha"], [4, 4]),
        (["positivos", ".Sin"], [5, 5]),
        (["3", "cm"], [6, 6]),
        "agua",
    )
    rows = words(tokens)
    got = [(r["word"], r["skip"]) for r in rows]
    assert got == [
        ("ver", None),
        *[(w, "url") for w in ("https", "example", "com", "pagina", "www", "ejemplo", "org")],
        *[(w, "email") for w in ("ana", "correo", "com")],
        ("alpha", "latex"),
        # a missing space after a period: two words, the second starts a sentence (no skip)
        ("positivos", None),
        ("Sin", None),
        ("cm", "digits"),
        ("agua", None),
    ]
    assert all(r["non_word"] is None and r["broken"] is False for r in rows if r["skip"])
    sample = v2.score_sample(make_result(tokens), make_manifest(), lang="es", lexicon=LEX)[0]
    assert sample["n_words"] == len(rows) == 16  # skipped words still count as words
    v1_rows = [
        r for r in v1.score_sample(make_result(tokens), make_manifest()) if r["kind"] == "word"
    ]
    assert [r["skip"] for r in v1_rows[1:6]] == [None] * 5  # v1 unchanged


def test_empty_text_pieces_do_not_make_a_word_multi_token_in_v2():
    # a byte fragment ("") inside a word joins it, as a piece without text
    w = words(toks("dijo", (["a", "", "ño"], [1, 1, 2])))[1]
    assert w["word"] == "año" and w["pieces"] == 3 and w["n_empty_pieces"] == 1
    assert w["multi_token"] is True and w["reveal_fwds"] == [1, 2]
    # "¡" and a fragment before a word hold no letter: they are not part of "ya"
    tokens = toks("dijo", (["¡", "", "ya!"], [1, 1, 2]))
    w = words(tokens)[1]
    assert w["word"] == "ya" and w["pieces"] == 1 and w["n_empty_pieces"] == 0
    assert w["multi_token"] is False and w["co_revealed"] is None and w["reveal_fwds"] == [2]
    v1_word = [r for r in v1.score_sample(make_result(tokens), make_manifest())][2]
    assert v1_word["multi_token"] is True  # v1 unchanged
