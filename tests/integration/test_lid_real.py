"""`language_fidelity@1` with the real fastText `lid.176.bin` (skipped unless it was fetched with
`scripts/fetch_lid.py`). CPU only, about 1 s to load."""

import pytest

from dllm_planners.metrics import language_fidelity as lf
from dllm_planners.metrics.lid import DEFAULT_LID_PATH, FastTextIdentifier

pytestmark = pytest.mark.skipif(
    not DEFAULT_LID_PATH.is_file(), reason="lid.176.bin not fetched (scripts/fetch_lid.py)"
)

ES = "Janet tiene patos que ponen huevos todos los días y vende el resto en el mercado."
EN = "Janet has ducks that lay eggs every day and she sells the rest at the market."


@pytest.fixture(scope="module")
def ident():
    return FastTextIdentifier()


def test_clean_sentences_are_detected_above_the_threshold(ident):
    assert lf.langid(ident, lf.lcb_lines(ES)[0])[0] == "es"
    assert lf.langid(ident, lf.lcb_lines(EN)[0])[0] == "en"
    label, prob = ident.predict(lf.lcb_lines(ES)[0])
    assert label == "es" and prob > 0.9


def test_a_mixed_response_fails_and_the_line_accuracy_is_one_half(ident):
    got = lf.score_text(f"{ES}\n{EN}", "es", ident, reading="strip_math")
    assert got["n_lines"] == 2 and got["response_pass"] is False and got["line_acc"] == 0.5


def test_predictions_are_deterministic(ident):
    line = lf.lcb_lines(ES)[0]
    assert ident.predict(line) == ident.predict(line) == FastTextIdentifier().predict(line)


def test_info_records_the_model_and_package(ident):
    info = ident.info()
    assert info["lid_model"] == "lid.176.bin" and info["lid_package"] == "fasttext-wheel==0.9.2"


def test_known_limitation_inline_math_line_is_detected_as_another_language(ident):
    """Documented in metrics/language_fidelity.py: with the default inline_dollar="keep", a line
    of one-letter variables in a Spanish answer keeps 5 tokens and lid.176 calls it Polish. The
    "strip" rule drops the line. Pending the human's decision on the rule."""
    text = "Sea x el número de huevos que quedan cada día.\n$x + y = z + w + v$"
    keep = lf.score_text(text, "es", ident, reading="strip_math")
    assert [line["text"].split() for line in keep["lines"]][-1] == ["x", "y", "z", "w", "v"]
    assert keep["lines"][-1]["label"] == "pl" and keep["response_pass"] is False
    strip = lf.score_text(text, "es", ident, reading="strip_math", inline_dollar="strip")
    assert strip["n_lines"] == 1 and strip["response_pass"] is True
