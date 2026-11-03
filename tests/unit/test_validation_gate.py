"""Population estimates of the validation gate from a stratified sheet, against hand-computed
numbers: pool-size weighting, the effective-n Wilson interval, borrowed rates for cells without a
judged word, and unestimable strata."""

import csv

import pytest

from dllm_planners.analysis.validation import (
    Cell,
    cells_from_sheet,
    gate_estimates,
    wilson_interval_real,
)

T, F = True, False
A, B = ("m", "a", "0"), ("m", "b", "0")


def base_cells():
    return [
        Cell("flagged", A, 100, [T, T, T, F]),  # p = 0.75
        Cell("flagged", B, 10, [T, F]),  # p = 0.5
        Cell("random", A, 1000, [F] * 9 + [T]),  # p = 0.1
        Cell("random", B, 0, []),  # empty pool: weighs nothing
    ]


def test_precision_and_recall_are_weighted_by_pool_size():
    est = gate_estimates(base_cells(), n_resamples=200)
    # P = (100*0.75 + 10*0.5) / 110 (the flat k/n would be 4/6)
    assert est.precision == pytest.approx(80 / 110)
    # R = 80 / (80 + 1000*0.1)
    assert est.recall == pytest.approx(80 / 180)
    # Var = (100/110)^2 (1-4/100) 0.1875/4 + (10/110)^2 (1-2/10) 0.25/2
    var = (100 / 110) ** 2 * 0.96 * 0.1875 / 4 + (10 / 110) ** 2 * 0.8 * 0.125
    p = 80 / 110
    assert est.precision_n_eff == pytest.approx(p * (1 - p) / var)
    lo, hi = wilson_interval_real(p, p * (1 - p) / var)
    assert (est.precision_lo, est.precision_hi) == pytest.approx((lo, hi))
    assert est.precision_boot[0] <= est.precision <= est.precision_boot[1]
    assert est.recall_boot[0] <= est.recall <= est.recall_boot[1]
    assert est.borrowed == [] and est.unestimable == [] and est.n_judged == 16


def test_a_cell_without_judged_words_borrows_its_strata_rate():
    cells = [*base_cells(), Cell("flagged", ("m", "c", "0"), 5, [])]  # e.g. all `unclear`
    est = gate_estimates(cells, n_resamples=50)
    pooled = 4 / 6  # the flagged stratum's judged words
    assert est.precision == pytest.approx((75 + 5 + 5 * pooled) / 115)
    assert est.borrowed == [("flagged", ("m", "c", "0"))]


def test_a_stratum_without_any_judged_word_is_unestimable():
    cells = [Cell("flagged", A, 100, [T, F]), Cell("random", A, 1000, [])]
    est = gate_estimates(cells, n_resamples=50)
    assert est.recall is None and est.recall_boot == (None, None)
    assert est.unestimable == ["random"] and est.precision == pytest.approx(0.5)
    # flagged_other counts toward precision only
    cells = [
        Cell("flagged", A, 10, [T]),
        Cell("flagged_other", A, 30, [F]),
        Cell("random", A, 100, [F]),
    ]
    est = gate_estimates(cells, n_resamples=50)
    assert est.precision == pytest.approx(10 / 40) and est.recall == pytest.approx(1.0)


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_cells_from_a_labelled_sheet(tmp_path):
    sheet = [
        {"key": "w1", "word": "x", "context": "c", "label": "broken"},
        {"key": "w2", "word": "y", "context": "c", "label": "unclear"},
        {"key": "w3", "word": "z", "context": "c", "label": "ok"},
    ]
    key = [
        {"key": "w1", "stratum": "flagged", "model": "m", "setting": "a", "seed": "0"},
        {"key": "w2", "stratum": "flagged", "model": "m", "setting": "b", "seed": "0"},
        {"key": "w3", "stratum": "random", "model": "m", "setting": "a", "seed": "0"},
    ]
    pools = [
        {"stratum": s, "model": "m", "setting": st, "seed": "0", "pool_size": n, "n_selected": 1}
        for s, st, n in (("flagged", "a", 4), ("flagged", "b", 2), ("random", "a", 50))
    ]
    write(tmp_path / "sheet.csv", sheet)
    write(tmp_path / "key.csv", key)
    write(tmp_path / "pools.csv", pools)
    cells = cells_from_sheet(tmp_path / "sheet.csv", tmp_path / "key.csv", tmp_path / "pools.csv")
    got = {(c.stratum, c.condition[1]): (c.pool_size, c.labels) for c in cells}
    assert got == {
        ("flagged", "a"): (4, [True]),
        ("flagged", "b"): (2, []),  # `unclear` is not judged
        ("random", "a"): (50, [False]),
    }
    est = gate_estimates(cells, n_resamples=20)
    assert est.borrowed == [("flagged", ("m", "b", "0"))] and est.precision == 1.0
    assert est.recall == 1.0
