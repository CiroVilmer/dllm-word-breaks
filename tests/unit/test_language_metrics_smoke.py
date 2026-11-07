"""scripts/language_metrics_smoke.py: its hand-made cases are well formed and its summary runs
(fake identifier; the real run needs lid.176.bin and is a human step)."""

import importlib.util

from dllm_planners.metrics import language_fidelity as lf
from dllm_planners.models.registry import ROOT
from tests.support.fake_identifier import FakeIdentifier


def load_script():
    spec = importlib.util.spec_from_file_location(
        "language_metrics_smoke", ROOT / "scripts" / "language_metrics_smoke.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cases_are_unique_and_in_supported_languages():
    smoke = load_script()
    for cases in (smoke.FIDELITY_CASES, smoke.GRAMMAR_CASES):
        names = [name for name, _, _ in cases]
        assert len(names) == len(set(names))
        assert {lang for _, lang, _ in cases} <= set(lf.LANGS)


def test_fidelity_summary_covers_both_readings():
    smoke = load_script()
    texts = [text for _, lang, text in smoke.FIDELITY_CASES if lang == "es"]
    got = smoke.fidelity_summary(texts, "es", FakeIdentifier.by_words())
    assert set(got) == set(lf.READINGS)
    assert got["strip_math"]["n"] == len(texts)
