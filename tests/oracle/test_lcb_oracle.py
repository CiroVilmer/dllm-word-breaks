"""`language_fidelity@1`'s `lcb` reading against LCB's own code (tests/support/official_lcb.py,
verbatim): the same kept lines, labels and probabilities, and the same per-response `lpr` /
`acc`, on edge cases (CRLF, tabs, the "\\nQ:" cut, punctuation, em dash, special tokens, control
characters, mixed languages, the threshold, empty). With a fake identifier always; with the real
lid.176.bin when it was fetched (`scripts/fetch_lid.py`)."""

import numpy as np
import pytest

from dllm_planners.metrics import language_fidelity as lf
from dllm_planners.metrics.lid import DEFAULT_LID_PATH
from tests.support import official_lcb
from tests.support.fake_identifier import FakeIdentifier

CASES = {
    "crlf": (
        "Primero calculamos los huevos que quedan.\r\n"
        "Then we multiply the remaining eggs by two.\r\n",
        "es",
    ),
    "tabs_spaces": ("\t  Janet tiene patos que ponen huevos todos los días   \n\n   ", "es"),
    "q_cut_faq": (
        "Aquí van las preguntas frecuentes sobre el tema.\nQ: What is the capital of France?\n"
        "A: The capital of France is Paris today.",
        "es",
    ),
    "q_cut_mid": (
        "El perro corre muy rápido por el parque\nQ: the dog runs very fast in the park",
        "es",
    ),
    "punct_glue": ("a , b , c , d , e", "en"),
    "four_after_punct": ("hello, world! -- how are-you?", "en"),
    "emdash": ("El perro—que corre—llega muy rápido al parque central", "es"),
    "special_tokens": ("Janet tiene patos que ponen huevos<|eot_id|><|endoftext|>", "es"),
    "unicode_punct": ("¿Qué hora es? ¡Son las cinco de la tarde, amigo mío!", "es"),
    "vt_ff": ("Janet tiene\x0bpatos que\x0cponen huevos todos los días", "es"),
    "pt_line": ("O cachorro corre muito rápido pelo parque todas as manhãs.", "es"),
    "mixed": (
        "El perro corre muy rápido por el parque cada mañana.\n"
        "The dog runs very fast in the park every morning.",
        "es",
    ),
    "near_threshold": ("ok ok ok ok ok", "en"),
    "math_dollars": (
        "Sea $x$ el número de huevos.\n$x + y = z + w + v$\nEntonces quedan nueve",
        "es",
    ),
    "empty": ("", "es"),
}


class LcbModel:
    """`lid_model` for LCB's `langid`: `predict(line)` -> ((label,), probs), as fastText's
    one-line predict returns them, backed by one of our identifiers."""

    def __init__(self, identifier):
        self.identifier = identifier

    def predict(self, line):
        label, prob = self.identifier.predict(line)
        return (f"__label__{label}",), np.array([prob])


def compare(identifier):
    ns = official_lcb.load(LcbModel(identifier))
    for name, (text, lang) in CASES.items():
        ref = ns["compute_metrics"]([text], lang)
        ref_lines = [
            line
            for line in ns["normalize"](text).split("\n")
            if len(ns["tokenize"](line, lang)) >= 5
        ]
        got = lf.score_text(text, lang, identifier, reading="lcb")
        assert [x["text"] for x in got["lines"]] == ref_lines, name
        assert [x["detected"] for x in got["lines"]] == [ns["langid"](x) for x in ref_lines], name
        if got["skipped"]:
            assert ref == {"acc": 1.0, "lpr": 1.0}, name  # LCB's value for no evaluated response
        else:
            assert ref["lpr"] == (1.0 if got["response_pass"] else 0.0), name
            assert ref["acc"] == pytest.approx(got["line_acc"], abs=1e-12), name


def test_lcb_reading_equals_lcb_with_a_fake_identifier():
    compare(FakeIdentifier.by_words())


@pytest.mark.skipif(not DEFAULT_LID_PATH.is_file(), reason="lid.176.bin not fetched")
def test_lcb_reading_equals_lcb_with_the_real_model():
    from dllm_planners.metrics.lid import FastTextIdentifier

    compare(FastTextIdentifier())


def test_the_primary_reading_does_not_cut_at_q_and_lcb_does():
    text, lang = CASES["q_cut_faq"]
    ident = FakeIdentifier.by_words()
    # lcb: LCB's cut keeps only the line before "\nQ:"
    assert lf.score_text(text, lang, ident, reading="lcb")["n_lines"] == 1
    # strip_math (decided: no cut): the FAQ's Q: and A: lines are scored too
    assert lf.Q_CUT is False
    assert lf.score_text(text, lang, ident, reading="strip_math")["n_lines"] == 3
    # still switchable
    assert lf.score_text(text, lang, ident, reading="strip_math", q_cut=True)["n_lines"] == 1
    # the lcb reading stays LCB verbatim whatever the option
    assert lf.score_text(text, lang, ident, reading="lcb", q_cut=False)["n_lines"] == 1
