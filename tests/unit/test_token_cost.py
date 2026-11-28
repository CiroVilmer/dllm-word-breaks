"""Per-language token cost on parallel questions (CPU, fake character tokenizer)."""

from __future__ import annotations

import math

import pytest

from dllm_planners.tokenization.fertility import TokenizerSpec
from dllm_planners.tokenization.token_cost import token_cost_table


def _char_spec() -> TokenizerSpec:
    return TokenizerSpec("chars", "rev", "fake", lambda t: [(i, i + 1) for i in range(len(t))])


def test_ratio_of_one_pair_and_reference_language():
    questions = {
        "en": {"mgsm-0000": "a" * 10},
        "de": {"mgsm-0000": "b" * 15},
    }
    rows = token_cost_table(questions, {"chars": _char_spec()}, n_resamples=50)
    by_lang = {r["lang"]: r for r in rows}
    assert by_lang["de"]["mean_ratio"] == pytest.approx(1.5)
    assert by_lang["de"]["median_ratio"] == pytest.approx(1.5)
    assert by_lang["en"]["mean_ratio"] == pytest.approx(1.0)
    assert by_lang["de"]["tokenizer_id"] == "chars"
    assert by_lang["de"]["pairs"] == 1


def test_mean_median_and_ci_over_pairs():
    questions = {
        "en": {"p0": "a" * 10, "p1": "a" * 10, "p2": "a" * 10},
        "de": {"p0": "b" * 10, "p1": "b" * 20, "p2": "b" * 60},
    }
    (row,) = [
        r
        for r in token_cost_table(questions, {"c": _char_spec()}, n_resamples=200)
        if r["lang"] == "de"
    ]
    assert row["mean_ratio"] == pytest.approx(3.0)
    assert row["median_ratio"] == pytest.approx(2.0)
    assert 1.0 <= row["ci_lo"] <= row["mean_ratio"] <= row["ci_hi"] <= 6.0


def test_pairs_missing_in_a_language_raise():
    questions = {"en": {"p0": "aa", "p1": "aa"}, "de": {"p0": "bb"}}
    with pytest.raises(ValueError, match="pair"):
        token_cost_table(questions, {"c": _char_spec()}, n_resamples=10)


def test_reference_language_required_and_deterministic():
    with pytest.raises(ValueError, match="en"):
        token_cost_table({"de": {"p": "x"}}, {"c": _char_spec()})
    q = {"en": {"a": "xx", "b": "yyy"}, "de": {"a": "xxxx", "b": "y"}}
    r1 = token_cost_table(q, {"c": _char_spec()}, n_resamples=100, seed=3)
    r2 = token_cost_table(q, {"c": _char_spec()}, n_resamples=100, seed=3)
    assert r1 == r2
    assert not any(math.isnan(r["mean_ratio"]) for r in r1)
