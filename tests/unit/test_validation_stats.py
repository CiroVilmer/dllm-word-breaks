"""Validation-gate statistics against hand-computed numbers."""

import pytest

from dllm_planners.analysis.validation import (
    Stratum,
    binary_kappa,
    binary_label,
    cohen_kappa,
    precision,
    stratified_recall,
    wilson_interval,
)


def test_wilson_interval_8_of_10():
    # p = 0.8, z = 1.96: centre 0.71674, half-width 0.22657
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-4) and hi == pytest.approx(0.9433, abs=1e-4)


def test_wilson_interval_edges():
    lo, hi = wilson_interval(0, 5)
    assert lo == 0.0 and hi == pytest.approx(0.4345, abs=1e-4)
    with pytest.raises(ValueError):
        wilson_interval(1, 0)


def test_binary_labels():
    assert binary_label("broken") is True and binary_label("duplicated") is True
    assert binary_label("ok") is False and binary_label("foreign") is False
    assert binary_label("unclear") is None and binary_label("") is None
    with pytest.raises(ValueError):
        binary_label("roto")


def test_precision_drops_not_judged_labels():
    labels = ["broken"] * 7 + ["duplicated", "ok", "foreign", "unclear", "name_or_number"]
    p = precision(labels)
    assert (p.k, p.n, p.estimate) == (8, 10, 0.8)
    assert p.lo == pytest.approx(0.4902, abs=1e-4)


def test_stratified_recall_weights_by_pool_size():
    # flagged: 100 in the pool, 40 of 50 judged broken -> 80; unflagged: 1000, 2 of 100 -> 20
    strata = [Stratum(100, 50, 40, True), Stratum(1000, 100, 2, False)]
    assert stratified_recall(strata) == pytest.approx(0.8)
    # an empty pool with no judged word is fine; a non-empty one is not
    assert stratified_recall([*strata, Stratum(0, 0, 0, True)]) == pytest.approx(0.8)
    with pytest.raises(ValueError):
        stratified_recall([*strata, Stratum(5, 0, 0, False)])
    assert stratified_recall([Stratum(10, 10, 0, True)]) is None


def test_cohen_kappa():
    a = [1, 1, 0, 0, 1, 0, 1, 1, 0, 1]
    b = [1, 0, 0, 0, 1, 0, 1, 1, 1, 1]
    # p_o = 0.8, p_e = (6*6 + 4*4) / 100 = 0.52 -> (0.8 - 0.52) / 0.48
    assert cohen_kappa(a, b) == pytest.approx(0.28 / 0.48)
    assert cohen_kappa([1, 1], [1, 1]) is None  # p_e == 1
    with pytest.raises(ValueError):
        cohen_kappa([1], [1, 0])


def test_binary_kappa_drops_unjudged_items():
    a = ["broken", "ok", "unclear", "foreign", "duplicated"]
    b = ["broken", "ok", "broken", "broken", "duplicated"]
    # kept: (T,T) (F,F) (F,T) (T,T): p_o = 0.75, p_e = (2*3 + 2*1) / 16 = 0.5 -> 0.5
    assert binary_kappa(a, b) == pytest.approx(0.5)
