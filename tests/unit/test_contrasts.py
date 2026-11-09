"""Contrast statistics of the comparison experiment (`analysis/contrasts.py`), on synthetic rows.

Simulation tests use few resamples and few repetitions with fixed seeds, and tolerances of
several binomial standard errors, so they are fast and do not flake. Their rates are simulation
results, not experiment results."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from dllm_planners.analysis import contrasts as C


def _rows(cell, values, seed=None, prefix="i"):
    return [
        {"item": f"{prefix}{i:04d}", "cell": cell, "value": float(v), "seed": seed}
        for i, v in enumerate(values)
    ]


def _binary_pair(rng, n, p_a, p_b, rho_noise=0.0):
    """Correlated 0/1 scores of two arms on the same items (shared item difficulty)."""
    u = rng.random(n)
    a = (u < p_a).astype(float)
    b = (u < p_b).astype(float)
    if rho_noise:
        flip = rng.random(n) < rho_noise
        b[flip] = (rng.random(flip.sum()) < p_b).astype(float)
    return a, b


# --- basics ------------------------------------------------------------------------------------


def test_difference_estimate_and_reproducible():
    rng = np.random.default_rng(1)
    a, b = rng.normal(1.0, 1, 80), rng.normal(0.0, 1, 80)
    rows = _rows("A", a) + _rows("B", b)
    m = C.mean_metric()
    r1 = C.bootstrap_contrast(rows, C.difference("A", "B"), m, n_resamples=300, seed=7)
    r2 = C.bootstrap_contrast(rows, C.difference("A", "B"), m, n_resamples=300, seed=7)
    r3 = C.bootstrap_contrast(rows, C.difference("A", "B"), m, n_resamples=300, seed=8)
    assert r1.estimate == pytest.approx(a.mean() - b.mean())
    assert (r1.ci_low, r1.ci_high, r1.p_value) == (r2.ci_low, r2.ci_high, r2.p_value)
    assert r1.ci_low != r3.ci_low
    assert r1.eq_low > r1.ci_low and r1.eq_high < r1.ci_high  # 90% inside 95%
    assert r1.n_units == 80 and r1.unit_contrasts is not None
    assert r1.unit_contrasts == pytest.approx(tuple(a - b))


def test_chunked_draw_equals_single_draw(monkeypatch):
    rows = _rows("A", np.arange(30) % 3) + _rows("B", np.arange(30) % 5)
    m = C.mean_metric()
    full = C.bootstrap_contrast(
        rows, C.difference("A", "B"), m, n_resamples=200, keep_replicates=True
    )
    monkeypatch.setattr(C, "_CHUNK_VALUES", 7 * 30)  # chunks of 7 resamples
    chunked = C.bootstrap_contrast(
        rows, C.difference("A", "B"), m, n_resamples=200, keep_replicates=True
    )
    np.testing.assert_allclose(full.replicates, chunked.replicates)


def test_wrong_stats_length_and_duplicates_raise():
    with pytest.raises(ValueError, match="needs 2 stats"):
        C.bootstrap_contrast(_rows("A", [1, 2]), {"A": 1.0}, C.pooled_ratio("accuracy"))
    dup = _rows("A", [1, 2]) + _rows("A", [1])
    with pytest.raises(ValueError, match="duplicate"):
        C.bootstrap_contrast(dup, {"A": 1.0}, C.mean_metric())


# --- p-value -----------------------------------------------------------------------------------


def test_percentile_p_value_definition():
    assert C.percentile_p_value(np.ones(99)) == pytest.approx(2 / 100)
    assert C.percentile_p_value(-np.ones(99)) == pytest.approx(2 / 100)
    assert C.percentile_p_value(np.array([-1.0, 1.0] * 50)) == 1.0
    # 10 of 99 replicates <= 0: p = 2 * 11 / 100
    reps = np.array([-1.0] * 10 + [1.0] * 89)
    assert C.percentile_p_value(reps) == pytest.approx(0.22)
    assert C.percentile_p_value(np.array([np.nan, 1.0])) == pytest.approx(1.0)


def test_p_value_agrees_with_ci_excluding_zero():
    rng = np.random.default_rng(3)
    agree = 0
    total = 0
    for shift in np.linspace(0, 0.5, 25):
        a, b = rng.normal(shift, 1, 60), rng.normal(0, 1, 60)
        r = C.bootstrap_contrast(
            _rows("A", a) + _rows("B", b),
            C.difference("A", "B"),
            C.mean_metric(),
            n_resamples=2000,
            seed=int(shift * 1000),
        )
        excl = r.ci_low > 0 or r.ci_high < 0
        # far from the boundary they must agree; near it interpolation may differ
        if abs(r.p_value - 0.05) > 0.01:
            total += 1
            agree += excl == (r.p_value < 0.05)
    assert total > 10 and agree == total


# --- pairing -----------------------------------------------------------------------------------


def test_paired_ci_narrower_than_unpaired_with_correlated_arms():
    rng = np.random.default_rng(4)
    difficulty = rng.normal(0, 2, 200)
    a = difficulty + rng.normal(0.3, 0.3, 200)
    b = difficulty + rng.normal(0.0, 0.3, 200)
    rows = _rows("A", a) + _rows("B", b)
    w, m = C.difference("A", "B"), C.mean_metric(kind="chrf")
    p = C.bootstrap_contrast(rows, w, m, n_resamples=1000)
    u = C.bootstrap_contrast(rows, w, m, n_resamples=1000, paired=False)
    assert p.estimate == pytest.approx(u.estimate)
    assert (p.ci_high - p.ci_low) < 0.25 * (u.ci_high - u.ci_low)
    assert p.ci_low > 0  # paired detects the 0.3 shift
    assert u.ci_low < 0 < u.ci_high  # unpaired drowns it in item difficulty
    assert u.unit_contrasts is None


def test_interaction_resamples_pairs_jointly():
    """Each pair has the same dLLM - AR gap in es and en: the interaction is 0 in every
    replicate when es and en of a pair are drawn together, not when they are shuffled."""
    rng = np.random.default_rng(5)
    n = 150
    gap = rng.normal(-0.2, 1.0, n)
    ar_es, ar_en = rng.normal(0, 1, n), rng.normal(0, 1, n)
    rows = (
        _rows(("dllm", "es"), ar_es + gap)
        + _rows(("ar", "es"), ar_es)
        + _rows(("dllm", "en"), ar_en + gap)
        + _rows(("ar", "en"), ar_en)
    )
    w = C.interaction(("dllm", "es"), ("ar", "es"), ("dllm", "en"), ("ar", "en"))
    m = C.mean_metric(kind="chrf")
    r = C.bootstrap_contrast(rows, w, m, n_resamples=500, keep_replicates=True)
    assert r.estimate == pytest.approx(0, abs=1e-12)
    assert np.max(np.abs(r.replicates)) < 1e-9
    # Relabel the en pair ids (shuffle en relative to es): pairing breaks and the CI widens.
    perm = rng.permutation(n)
    shuffled = [
        dict(row, item=f"i{perm[int(row['item'][1:])]:04d}") if row["cell"][1] == "en" else row
        for row in rows
    ]
    s = C.bootstrap_contrast(shuffled, w, m, n_resamples=500)
    assert s.estimate == pytest.approx(0, abs=1e-12)
    assert s.ci_high - s.ci_low > 0.3


# --- missing items -----------------------------------------------------------------------------


def test_missing_items_dropped_with_ids_or_strict_raises():
    rows = _rows("A", [1, 0, 1, 1, 0]) + _rows("B", [0, 0, 1])  # B lacks i0003, i0004
    w, m = C.difference("A", "B"), C.mean_metric()
    r = C.bootstrap_contrast(rows, w, m, n_resamples=50)
    assert r.dropped == {"A": ("i0003", "i0004"), "B": ()}
    assert r.n_items == {"A": 3, "B": 3}
    assert r.estimate == pytest.approx((2 - 1) / 3)
    with pytest.raises(ValueError, match="missing"):
        C.bootstrap_contrast(rows, w, m, n_resamples=50, strict=True)
    with pytest.raises(ValueError, match="no rows"):
        C.bootstrap_contrast(rows, C.difference("A", "Z"), m)


def test_interaction_needs_item_in_all_four_cells():
    cells = [("d", "es"), ("a", "es"), ("d", "en"), ("a", "en")]
    rows = [r for c in cells for r in _rows(c, [1, 0, 1, 0])]
    rows = [r for r in rows if not (r["cell"] == ("a", "en") and r["item"] == "i0002")]
    r = C.bootstrap_contrast(rows, C.interaction(*cells), C.mean_metric(), n_resamples=20)
    assert r.n_units == 3
    assert r.dropped[("d", "es")] == ("i0002",)


# --- seeds -------------------------------------------------------------------------------------


def test_seeds_mean_averages_per_item_before_resampling():
    rows = (
        _rows("dream", [1, 0, 1, 0], seed=0)
        + _rows("dream", [1, 1, 0, 0], seed=1)
        + _rows("ar", [1, 1, 1, 0])
    )
    r = C.bootstrap_contrast(rows, C.difference("dream", "ar"), C.mean_metric(), n_resamples=50)
    # dream per item: 1, .5, .5, 0 -> mean .5 ; ar .75; units are items, not item x seed
    assert r.estimate == pytest.approx(-0.25)
    assert r.n_units == 4
    assert r.unit_contrasts == pytest.approx((0.0, -0.5, -0.5, 0.0))


def test_seeds_resample_is_wider_and_requires_equal_seed_counts():
    rng = np.random.default_rng(6)
    n = 200
    base = rng.normal(0, 1, n)
    rows = (
        _rows("dream", base + rng.normal(0, 1.5, n), seed=0)
        + _rows("dream", base + rng.normal(0, 1.5, n), seed=1)
        + _rows("ar", base)
    )
    w, m = C.difference("dream", "ar"), C.mean_metric(kind="chrf")
    mean = C.bootstrap_contrast(rows, w, m, n_resamples=2000, seed=1)
    two = C.bootstrap_contrast(rows, w, m, n_resamples=2000, seed=1, seeds="resample")
    assert two.estimate == pytest.approx(mean.estimate)
    assert two.se > 1.1 * mean.se  # within-item seed variance counted again
    uneven = rows + [{"item": "i9999", "cell": "dream", "value": 0.0, "seed": 0}]
    uneven += [{"item": "i9999", "cell": "ar", "value": 0.0}]
    with pytest.raises(ValueError, match="same number of seeds"):
        C.bootstrap_contrast(uneven, w, m, n_resamples=10, seeds="resample")


# --- corpus metrics ----------------------------------------------------------------------------

HYPS_A = [
    "El gato está sobre la alfombra.",
    "Hoy hace mucho calor en Buenos Aires.",
    "La reunión empieza a las tres.",
    "No sé dónde dejé las llaves del auto.",
    "Los chicos juegan al fútbol en el parque.",
    "Ella escribió una carta larga a su madre.",
    "El tren llegó tarde otra vez.",
    "Compramos pan, queso y vino.",
]
HYPS_B = [
    "El gato sobre alfombra.",
    "Hoy hace calor Buenos Aires.",
    "La reunión empieza tres.",
    "No sé donde las llaves.",
    "Los chicos juegan fútbol parque.",
    "Ella escribió carta a su madre.",
    "El tren llegó tarde.",
    "Compramos pan y vino.",
]
REFS = [
    "El gato está sobre la alfombra.",
    "Hoy hace mucho calor en Buenos Aires.",
    "La reunión comienza a las tres.",
    "No sé dónde dejé las llaves del coche.",
    "Los niños juegan al fútbol en el parque.",
    "Ella le escribió una carta larga a su madre.",
    "El tren volvió a llegar tarde.",
    "Compramos pan, queso y vino tinto.",
]


def _chrf_rows(cell, hyps):
    stats = C.chrf_sentence_stats(hyps, REFS)
    return [{"item": f"s{i:04d}", "cell": cell, "stats": s} for i, s in enumerate(stats)]


def test_chrf_f_score_matches_sacrebleu_on_random_stats():
    from sacrebleu.metrics.chrf import CHRF

    ref = CHRF(word_order=2)
    rng = np.random.default_rng(9)
    stats = rng.integers(0, 6, size=(300, 24)).astype(float)
    stats[:, 2::3] = np.minimum(stats[:, 2::3], np.minimum(stats[:, 0::3], stats[:, 1::3]))
    stats[:10] = 0  # all-zero rows
    stats[10:20, 0::3] = 0  # no hypothesis n-grams
    mine = C.chrf_f_score(stats)
    theirs = [ref._compute_f_score(list(s)) for s in stats]
    np.testing.assert_allclose(mine, theirs, rtol=1e-12, atol=1e-12)


def test_chrf_point_estimate_matches_corpus_score():
    from sacrebleu.metrics.chrf import CHRF

    rows = _chrf_rows("A", HYPS_A) + _chrf_rows("B", HYPS_B)
    r = C.bootstrap_contrast(rows, C.difference("A", "B"), C.chrf_metric(), n_resamples=50)
    a = CHRF(word_order=2).corpus_score(HYPS_A, [REFS]).score
    b = CHRF(word_order=2).corpus_score(HYPS_B, [REFS]).score
    assert r.cell_values["A"] == pytest.approx(a)
    assert r.cell_values["B"] == pytest.approx(b)
    assert r.estimate == pytest.approx(a - b)


def test_chrf_bootstrap_replicates_equal_sacrebleu_paired_bootstrap():
    """Same seed and draw as sacrebleu: the same per-resample system scores (up to sacrebleu's
    float32 arithmetic, ~1e-7 relative), so the same paired differences, and sacrebleu's own
    mean and CI half-width. A different draw would differ by whole chrF points."""
    from sacrebleu.metrics.chrf import CHRF
    from sacrebleu.significance import _bootstrap_resample, estimate_ci

    b = 400
    metric = CHRF(word_order=2)
    stats_a = metric._extract_corpus_statistics(HYPS_A, [REFS])
    stats_b = metric._extract_corpus_statistics(HYPS_B, [REFS])
    _, sa = _bootstrap_resample(stats_a, metric, b)  # seed 12345 (SACREBLEU_SEED default)
    _, sb = _bootstrap_resample(stats_b, metric, b)
    sa = np.array([s.score for s in sa])
    sb = np.array([s.score for s in sb])
    rows = _chrf_rows("A", HYPS_A) + _chrf_rows("B", HYPS_B)
    m = C.chrf_metric()
    one = C.bootstrap_contrast(rows, {"A": 1.0}, m, n_resamples=b, keep_replicates=True, seed=12345)
    np.testing.assert_allclose(one.replicates, sa, rtol=1e-6)
    assert estimate_ci(one.replicates) == pytest.approx(estimate_ci(sa), rel=1e-5)
    diff = C.bootstrap_contrast(
        rows, C.difference("A", "B"), m, n_resamples=b, keep_replicates=True, seed=12345
    )
    np.testing.assert_allclose(diff.replicates, sa - sb, rtol=1e-5, atol=1e-4)
    assert np.std(sa - sb) > 0.5  # the tolerance is far below the spread


def test_ifeval_instruction_level_is_pooled():
    follows = {"p0": [True, True, True, True], "p1": [False], "p2": [True, False]}
    rows = [
        {"item": k, "cell": "A", "stats": C.ifeval_instruction_stats(v)} for k, v in follows.items()
    ]
    r = C.bootstrap_contrast(rows, {"A": 1.0}, C.pooled_ratio("accuracy"), n_resamples=100)
    assert r.estimate == pytest.approx(5 / 7)  # pooled, not the macro (1 + 0 + .5) / 3
    assert C.ifeval_instruction_stats([True, False, True]) == (2, 3)


def test_broken_words_per_100_pooled_ratio():
    rows = [
        {"item": "a", "cell": "X", "stats": (1, 50)},
        {"item": "b", "cell": "X", "stats": (3, 150)},
    ]
    r = C.bootstrap_contrast(
        rows, {"X": 1.0}, C.pooled_ratio("broken_per_100", scale=100), n_resamples=20
    )
    assert r.estimate == pytest.approx(2.0)


# --- ratios ------------------------------------------------------------------------------------


def test_log_ratio_contrast_and_margin():
    rng = np.random.default_rng(10)
    ar = rng.lognormal(5, 0.5, 250)
    dllm = ar * 1.5 * rng.lognormal(0, 0.05, 250)  # 50% more forward passes per item
    rows = _rows("dllm", dllm) + _rows("ar", ar)
    r = C.bootstrap_contrast(rows, C.difference("dllm", "ar"), C.log_mean(), n_resamples=500)
    assert math.exp(r.estimate) == pytest.approx(1.5, rel=0.02)
    assert r.kind == "ratio"
    d = C.decide(r, C.Direction.POSITIVE)
    assert d.delta == pytest.approx(math.log(1.1)) and d.label is C.Label.YES
    with pytest.raises(ValueError, match="positive"):
        C.bootstrap_contrast(_rows("x", [0.0]), {"x": 1.0}, C.log_mean())


# --- decisions ---------------------------------------------------------------------------------


def _fake(estimate, lo, hi, eq_lo, eq_hi, kind="accuracy", p=0.5):
    return C.ContrastResult(
        metric="m",
        kind=kind,
        weights=(),
        estimate=estimate,
        cell_values={},
        ci_low=lo,
        ci_high=hi,
        eq_low=eq_lo,
        eq_high=eq_hi,
        se=0.01,
        p_value=p,
        n_items={"a": 100},
        dropped={},
        n_resamples=100,
        n_defined=100,
        seed=0,
        seeds="mean",
        paired=True,
        ci_level=0.95,
        equivalence_ci_level=0.9,
    )


@pytest.mark.parametrize(
    ("ci", "direction", "label", "sig", "eq"),
    [
        ((-0.2, -0.1, -0.19, -0.11), "negative", "yes", True, False),
        ((-0.2, -0.1, -0.19, -0.11), "positive", "reverse", True, False),
        ((0.1, 0.2, 0.11, 0.19), "positive", "yes", True, False),
        ((-0.03, 0.03, -0.02, 0.02), "negative", "no", False, True),
        ((-0.10, 0.03, -0.08, 0.02), "negative", "inconclusive", False, False),
        # "different and equivalent": No-first (prereg §2.2, prompt-final), flags show it
        ((-0.04, -0.01, -0.035, -0.015), "negative", "no", True, True),
    ],
)
def test_decide_labels(ci, direction, label, sig, eq):
    d = C.decide(_fake(0.0, *ci), direction)
    assert (d.label.value, d.significant, d.equivalent) == (label, sig, eq)


def test_decide_margin_per_kind_and_undefined():
    assert C.decide(_fake(0, -1.5, 1.5, -1.0, 1.0, kind="chrf"), "negative").label is C.Label.NO
    assert C.decide(_fake(0, -1.5, 1.5, -1.0, 1.0), "negative").label is C.Label.INCONCLUSIVE
    assert C.decide(_fake(0, None, None, None, None), "negative").label is C.Label.INCONCLUSIVE
    with pytest.raises(ValueError, match="margin"):
        C.decide(_fake(0, -1, 1, -1, 1, kind="other"), "negative")


def test_noninferior():
    guard = _fake(-0.01, -0.07, 0.05, -0.04, 0.03)
    assert C.noninferior(guard, "negative") is True  # 90% lower bound -0.04 > -0.05
    assert C.noninferior(_fake(-0.03, -0.09, 0.02, -0.06, 0.01), "negative") is False
    loss = _fake(0.01, -0.01, 0.06, 0.0, 0.045)
    assert C.noninferior(loss, "positive") is True  # 0.045 < 0.05
    assert C.QUESTIONS["Q3a.5"].rule == "noninferior"
    assert C.QUESTIONS["Q3b.1-guard"].yes_when is C.Direction.NEGATIVE


def test_question_directions_match_decisions_file():
    q = C.QUESTIONS
    neg = {"Q2.1", "Q2.8", "Q2.3-speed", "Q3a.1", "Q3b.1", "Q3b.2", "Q3b.3"}
    pos = {"Q2.2", "Q2.3-lang", "Q2.9", "Q3a.2", "Q3a.5"}
    assert {k for k, v in q.items() if v.yes_when is C.Direction.NEGATIVE} >= neg
    assert {k for k, v in q.items() if v.yes_when is C.Direction.POSITIVE} == pos


# --- Holm --------------------------------------------------------------------------------------


def test_holm_textbook_example():
    # Wikipedia, Holm-Bonferroni method, example with four hypotheses.
    p = {"H1": 0.01, "H2": 0.04, "H3": 0.03, "H4": 0.005}
    adj = C.holm(p)
    assert adj == pytest.approx({"H1": 0.03, "H2": 0.06, "H3": 0.06, "H4": 0.02})
    assert {k for k, v in adj.items() if v < 0.05} == {"H1", "H4"}
    assert C.holm({"a": 0.6, "b": 0.9}) == pytest.approx({"a": 1.0, "b": 1.0})


def test_decide_family_applies_holm():
    results = {
        ("m1", "mgsm"): _fake(-0.1, -0.2, -0.01, -0.18, -0.02, p=0.03),
        ("m2", "mgsm"): _fake(-0.1, -0.2, -0.01, -0.18, -0.02, p=0.02),
        ("m3", "mgsm"): _fake(0.0, -0.02, 0.02, -0.01, 0.01, p=0.9),
    }
    out = C.decide_family(results, "Q2.1")
    assert out[("m1", "mgsm")].label is C.Label.YES
    assert out[("m1", "mgsm")].p_holm == pytest.approx(0.06)
    assert out[("m1", "mgsm")].label_holm is C.Label.INCONCLUSIVE
    assert out[("m2", "mgsm")].label_holm is C.Label.INCONCLUSIVE  # 0.06 too
    assert out[("m3", "mgsm")].label_holm is C.Label.NO


# --- simulations (not experiment results) -------------------------------------------------------


def test_simulation_ci_coverage():
    """95% CI of a paired mean difference covers the true value at about 95% (normal data,
    n = 100, 200 repetitions, 500 resamples)."""
    rng = np.random.default_rng(11)
    true = 0.3
    hits = hits90 = 0
    reps = 200
    for k in range(reps):
        base = rng.normal(0, 1, 100)
        a = base + true + rng.normal(0, 1, 100)
        b = base + rng.normal(0, 1, 100)
        r = C.bootstrap_contrast(
            _rows("A", a) + _rows("B", b),
            C.difference("A", "B"),
            C.mean_metric(),
            n_resamples=500,
            seed=k,
        )
        hits += r.ci_low <= true <= r.ci_high
        hits90 += r.eq_low <= true <= r.eq_high
    # binomial SE at 0.95 with 200 reps ~ 0.015; percentile CIs undercover slightly at n = 100
    assert 0.89 <= hits / reps <= 0.99
    assert 0.83 <= hits90 / reps <= 0.96


def test_simulation_label_rates():
    """Binary scores, n = 250 items, delta = 5 pp: a true zero gives yes or reverse rarely
    (about 5% together) and "no" at the rate the normal approximation predicts from the SE
    (P(no) = 2 Phi((delta - z_.95 SE) / SE) - 1); a large effect gives yes; a reversed one gives
    reverse."""
    rng = np.random.default_rng(12)
    m = C.mean_metric()
    counts = {"zero": {}, "large": {}, "reversed": {}}
    reps = 150
    ses = []
    for k in range(reps):
        for name, p_b in (("zero", 0.6), ("large", 0.75), ("reversed", 0.45)):
            # A - B; Q predicts negative (A below B): large -> yes, reversed -> reverse
            a, b = _binary_pair(rng, 250, 0.6, p_b, rho_noise=0.3)
            r = C.bootstrap_contrast(
                _rows("A", a) + _rows("B", b),
                C.difference("A", "B"),
                m,
                n_resamples=400,
                seed=k,
            )
            lab = C.decide(r, "negative").label.value
            counts[name][lab] = counts[name].get(lab, 0) + 1
            if name == "zero":
                ses.append(r.se)
    z = counts["zero"]
    false_pos = (z.get("yes", 0) + z.get("reverse", 0)) / reps
    assert false_pos <= 0.12
    se = float(np.mean(ses))
    nd = C.NormalDist()
    expected_no = 2 * nd.cdf((0.05 - nd.inv_cdf(0.95) * se) / se) - 1
    assert abs(z.get("no", 0) / reps - expected_no) <= 0.15
    assert counts["large"].get("yes", 0) / reps >= 0.95
    assert counts["reversed"].get("reverse", 0) / reps >= 0.95


# --- smallest detectable effect ---------------------------------------------------------------


def test_sde_formula_per_unit():
    units = [1.0, -1.0] * 25  # SD = sqrt(50/49)
    sd = math.sqrt(50 / 49)
    e = C.smallest_detectable_effect(units, 250)
    z = 1.959963984540054 + 0.8416212335729143
    assert e.sde == pytest.approx(z * sd / math.sqrt(250))
    assert e.equivalence_margin == pytest.approx(
        (1.6448536269514722 + 1.2815515655446004) * sd / math.sqrt(250)
    )
    holm4 = C.smallest_detectable_effect(units, 250, n_tests=4)
    assert holm4.sde > e.sde
    assert e.method == "per-unit SD"


def test_sde_from_pilot_result_and_corpus_metric():
    rng = np.random.default_rng(13)
    a, b = _binary_pair(rng, 50, 0.6, 0.5, rho_noise=0.5)
    r = C.bootstrap_contrast(
        _rows("A", a) + _rows("B", b), C.difference("A", "B"), C.mean_metric(), n_resamples=500
    )
    e = C.smallest_detectable_effect(r, 250)
    assert e.n_pilot == 50 and e.method == "per-unit SD"
    rows = _chrf_rows("A", HYPS_A) + _chrf_rows("B", HYPS_B)
    c = C.bootstrap_contrast(rows, C.difference("A", "B"), C.chrf_metric(), n_resamples=300)
    ec = C.smallest_detectable_effect(c, 1012)
    assert ec.method == "bootstrap SE scaled"
    assert ec.se_full == pytest.approx(c.se * math.sqrt(8 / 1012))


def test_sde_simulated_power():
    """At the projected SDE, a true effect is detected (95% CI excludes 0) in about 80% of
    simulated full-size experiments (simulation, 120 repetitions)."""
    rng = np.random.default_rng(14)
    sd = 1.0
    pilot = rng.normal(0, sd, 50)
    n = 200
    sde = C.smallest_detectable_effect(pilot, n).sde
    hits = 0
    reps = 120
    for k in range(reps):
        d = rng.normal(sde, sd, n)
        r = C.bootstrap_contrast(
            _rows("A", d) + _rows("B", np.zeros(n)),
            C.difference("A", "B"),
            C.mean_metric(),
            n_resamples=400,
            seed=k,
        )
        hits += r.ci_low > 0
    # power depends on the pilot's SD estimate (noisy at n = 50): wide band
    assert 0.55 <= hits / reps <= 0.97


def test_decide_family_refuses_noninferior_rules():
    results = {"m": _fake(0.0, -0.02, 0.02, -0.01, 0.01)}
    for qid in ("Q3a.5", "Q3b.1-guard"):
        with pytest.raises(ValueError, match="noninferior"):
            C.decide_family(results, qid)


def test_incomplete_seed_sets_are_reported_or_raise():
    rows = (
        _rows("dream", [1, 0, 1, 0], seed=0)
        + _rows("dream", [1, 1, 0], seed=1)  # i0003 lacks seed 1
        + _rows("ar", [1, 1, 1, 0])
    )
    w, m = C.difference("dream", "ar"), C.mean_metric()
    r = C.bootstrap_contrast(rows, w, m, n_resamples=20)
    assert r.incomplete_seeds == {"dream": ("i0003",)}
    assert r.n_units == 4
    with pytest.raises(ValueError, match="incomplete seed"):
        C.bootstrap_contrast(rows, w, m, n_resamples=20, strict=True)


def test_seed_resample_stream_does_not_depend_on_chunking(monkeypatch):
    rows = _rows("A", np.arange(30) % 3, seed=0) + _rows("A", np.arange(30) % 4, seed=1)
    rows += _rows("B", np.arange(30) % 5)
    kw = {"n_resamples": 60, "seeds": "resample", "keep_replicates": True}
    full = C.bootstrap_contrast(rows, C.difference("A", "B"), C.mean_metric(), **kw)
    monkeypatch.setattr(C, "_CHUNK_VALUES", 7 * 60)
    chunked = C.bootstrap_contrast(rows, C.difference("A", "B"), C.mean_metric(), **kw)
    np.testing.assert_allclose(full.replicates, chunked.replicates)


# --- per-question signs, from NAMED cells in the order 01 words each question -------------------
#
# Each case: the builder's named cells, and per-cell offsets that make the question's answer
# "yes" as 01 phrases it (comments quote the prose). Values: shared item base + offset + noise,
# mean_metric(kind="chrf") (delta 2), offsets of several points. The mirrored data (offsets
# negated) must give "reverse"; for the non-inferiority rules (Q3a.5, Q3b.1-guard) "yes" means
# the harm happened, so `noninferior` is False, and True on the mirrored data.

QUESTION_CASES = {
    # "is the score difference dLLM - AR more negative in Spanish than in English"
    "Q2.1": (
        {
            "dllm_es": ("llada", "es"),
            "ar_es": ("llama", "es"),
            "dllm_en": ("llada", "en"),
            "ar_en": ("llama", "en"),
        },
        {("llada", "es"): -6.0},
    ),
    # "is the score difference diffusion mode - AR mode (same weights) more negative in es"
    "Q2.8": (
        {
            "dllm_es": ("nemotron-diffusion", "es"),
            "ar_es": ("nemotron-ar", "es"),
            "dllm_en": ("nemotron-diffusion", "en"),
            "ar_en": ("nemotron-ar", "en"),
        },
        {("nemotron-diffusion", "es"): -6.0},
    ),
    # "does a dLLM ... need more forward passes per problem in Spanish than in English"
    "Q2.2": (
        {"es": ("fast-dllm-v2", "es"), "en": ("fast-dllm-v2", "en")},
        {("fast-dllm-v2", "es"): 5.0},
    ),
    # "does the dLLM take less time per item than its AR"
    "Q2.3-speed": (
        {"dllm": ("llada", "es"), "ar": ("llama", "es")},
        {("llada", "es"): -5.0},
    ),
    # "and is that speedup smaller in Spanish than in English": both faster, less so in es
    "Q2.3-lang": (
        {
            "dllm_es": ("llada", "es"),
            "ar_es": ("llama", "es"),
            "dllm_en": ("llada", "en"),
            "ar_en": ("llama", "en"),
        },
        {("llada", "es"): -2.0, ("llada", "en"): -8.0},
    ),
    # "does the ratio LLaDA / Llama grow more from 0-shot to 8-shot in Spanish than in English"
    "Q2.9": (
        {
            "dllm_long_es": ("llada", "8shot", "es"),
            "ar_long_es": ("llama", "8shot", "es"),
            "dllm_short_es": ("llada", "0shot", "es"),
            "ar_short_es": ("llama", "0shot", "es"),
            "dllm_long_en": ("llada", "8shot", "en"),
            "ar_long_en": ("llama", "8shot", "en"),
            "dllm_short_en": ("llada", "0shot", "en"),
            "ar_short_en": ("llama", "0shot", "en"),
        },
        {("llada", "8shot", "es"): 6.0, ("llada", "8shot", "en"): 1.0},
    ),
    # "does its score drop more in Spanish than in English, each against its own k = 1"
    "Q3a.1": (
        {
            "k_es": ("llada", "k4", "es"),
            "k1_es": ("llada", "k1", "es"),
            "k_en": ("llada", "k4", "en"),
            "k1_en": ("llada", "k1", "en"),
        },
        {("llada", "k4", "es"): -10.0, ("llada", "k4", "en"): -3.0},
    ),
    # "does the broken-word rate per 100 words rise more with k in Spanish than in English"
    "Q3a.2": (
        {
            "k_es": ("llada", "k4", "es"),
            "k1_es": ("llada", "k1", "es"),
            "k_en": ("llada", "k4", "en"),
            "k1_en": ("llada", "k1", "en"),
        },
        {("llada", "k4", "es"): 7.0, ("llada", "k4", "en"): 1.0},
    ),
    # "how much Spanish score is lost" choosing by English: the es-chosen planner scores higher
    "Q3a.5": (
        {"chosen_by_es": ("eb-sampler", "es"), "chosen_by_en": ("dus", "es")},
        {("eb-sampler", "es"): 5.0},
    ),
    # "does one-per-word leave fewer broken words per 100 words than co-reveal"
    "Q3b.1": (
        {"arm": ("one-per-word", "es"), "reference": ("co-reveal", "es")},
        {("one-per-word", "es"): -5.0},
    ),
    # "without lowering the guard scores beyond the margin": harm = the guard score drops
    "Q3b.1-guard": (
        {"arm": ("one-per-word", "es"), "reference": ("co-reveal", "es")},
        {("one-per-word", "es"): -5.0},
    ),
    # "is that reduction larger than the reductions from two controls at the same k"
    "Q3b.2": (
        {"arm": ("one-per-word", "es"), "reference": ("no-adjacent-pair", "es")},
        {("one-per-word", "es"): -6.0, ("no-adjacent-pair", "es"): -1.0},
    ),
    # "is the one-per-word reduction larger in Spanish than in English"
    "Q3b.3": (
        {
            "arm_es": ("one-per-word", "es"),
            "coreveal_es": ("co-reveal", "es"),
            "arm_en": ("one-per-word", "en"),
            "coreveal_en": ("co-reveal", "en"),
        },
        {("one-per-word", "es"): -6.0, ("one-per-word", "en"): -1.0},
    ),
}


def _question_rows(cells, offsets, sign):
    rng = np.random.default_rng(21)
    n = 60
    base = rng.normal(50, 5, n)
    rows = []
    for cell in cells:
        vals = base + sign * offsets.get(cell, 0.0) + rng.normal(0, 0.3, n)
        rows += _rows(cell, vals)
    return rows


def test_every_question_has_a_sign_case():
    assert set(QUESTION_CASES) == set(C.QUESTIONS)


@pytest.mark.parametrize("qid", sorted(QUESTION_CASES))
def test_question_sign_from_named_cells(qid):
    rule = C.QUESTIONS[qid]
    named, offsets = QUESTION_CASES[qid]
    weights = rule.build(**named)
    assert set(weights) <= set(named.values())
    m = C.mean_metric(kind="chrf")
    for sign, expected in ((1.0, "yes"), (-1.0, "reverse")):
        rows = _question_rows(list(named.values()), offsets, sign)
        r = C.bootstrap_contrast(rows, weights, m, n_resamples=500)
        if rule.rule == "noninferior":
            assert C.noninferior(r, rule.yes_when) is (expected == "reverse"), (qid, sign)
        else:
            assert C.decide(r, rule.yes_when).label.value == expected, (qid, sign, r.estimate)


def test_builders_are_keyword_only():
    with pytest.raises(TypeError):
        C.q_language_gap(("a", "es"), ("b", "es"), ("a", "en"), ("b", "en"))


def test_decide_uses_95_ci_for_yes_not_90():
    """The 90% CI excludes 0 but the 95% does not: neither yes nor reverse."""
    r = _fake(-0.03, -0.07, 0.004, -0.06, -0.001)
    for direction in ("negative", "positive"):
        d = C.decide(r, direction)
        assert d.label is C.Label.INCONCLUSIVE and not d.significant


# --- review fixes -------------------------------------------------------------------------------


def test_broken_words_per_100_scale_is_fixed():
    with pytest.raises(ValueError, match="scale=100"):
        C.pooled_ratio("broken_per_100")
    rows = []
    for item, words in (("a", 50), ("b", 150), ("c", 100)):
        rows.append({"item": item, "cell": "co", "stats": (0.2 * words, words)})
        rows.append({"item": item, "cell": "opw", "stats": (0.02 * words, words)})
    r = C.bootstrap_contrast(
        rows, C.difference("opw", "co"), C.broken_words_per_100(), n_resamples=100
    )
    assert r.estimate == pytest.approx(-18.0)
    d = C.decide(r, "negative", min_items=1)
    assert d.delta == 1.0 and not d.equivalent and d.label is C.Label.YES


def test_seeds_resample_shares_seed_draws_across_cells():
    """Dream's design: the same seed per item in every cell. With a seed effect shared by both
    cells, the two-stage SE stays close to the seed-averaged one (independent seed draws per
    cell inflated it about 12x in the review's probe)."""
    rng = np.random.default_rng(0)
    n = 250
    base = rng.normal(0, 1, n)
    rows = []
    for s in (0, 1):
        seed_effect = rng.normal(0, 1.5, n)
        rows += _rows("k4", base + seed_effect + rng.normal(0, 0.1, n) - 0.1, seed=s)
        rows += _rows("k1", base + seed_effect + rng.normal(0, 0.1, n), seed=s)
    w, m = C.difference("k4", "k1"), C.mean_metric(kind="chrf")
    mean = C.bootstrap_contrast(rows, w, m, n_resamples=2000)
    two = C.bootstrap_contrast(rows, w, m, n_resamples=2000, seeds="resample")
    assert two.se < 1.5 * mean.se
    lab_mean = C.decide(mean, "negative", delta=0.05).label
    assert lab_mean is C.decide(two, "negative", delta=0.05).label
    other = [dict(r, seed=r["seed"] + 10) if r["cell"] == "k1" else r for r in rows]
    with pytest.raises(ValueError, match="same seed labels"):
        C.bootstrap_contrast(other, w, m, n_resamples=10, seeds="resample")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_stats_raise(bad):
    rows = _rows("A", [1.0, bad, 0.0]) + _rows("B", [1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-finite"):
        C.bootstrap_contrast(rows, C.difference("A", "B"), C.mean_metric(), n_resamples=10)


def test_q3a5_same_planner_is_a_zero_loss():
    rule = C.QUESTIONS["Q3a.5"]
    w = rule.build(chosen_by_es=("dus", "es"), chosen_by_en=("dus", "es"))
    assert w == {("dus", "es"): 0.0}
    rows = _rows(("dus", "es"), np.random.default_rng(1).random(50))
    r = C.bootstrap_contrast(rows, w, C.mean_metric(), n_resamples=200)
    assert r.estimate == 0.0 and r.ci_low == 0.0 and r.ci_high == 0.0
    assert r.p_value == 1.0
    assert C.noninferior(r, rule.yes_when) is True


def test_relative_change_option():
    rows = (
        _rows(("k4", "es"), [0.3] * 30)
        + _rows(("k1", "es"), [0.6] * 30)
        + _rows(("k4", "en"), [0.6] * 30)
        + _rows(("k1", "en"), [0.8] * 30)
    )
    w = C.q_parallelism_change(
        k_es=("k4", "es"), k1_es=("k1", "es"), k_en=("k4", "en"), k1_en=("k1", "en")
    )
    absolute = C.bootstrap_contrast(rows, w, C.mean_metric(), n_resamples=50)
    relative = C.bootstrap_contrast(rows, w, C.log_of_mean(), n_resamples=50)
    assert absolute.estimate == pytest.approx(-0.3 - (-0.2))
    assert relative.estimate == pytest.approx(math.log(0.5) - math.log(0.75))
    with pytest.raises(ValueError, match="margin"):
        C.decide(relative, "negative")
    assert C.decide(relative, "negative", delta=0.1).label is C.Label.YES


def test_holm_family_counts_undefined_p():
    defined = _fake(-0.1, -0.2, -0.05, -0.18, -0.06, p=0.02)
    undefined = dataclasses.replace(_fake(0, None, None, None, None), p_value=None)
    out = C.decide_family({"m1": defined, "m2": undefined}, "Q2.1")
    assert out["m1"].holm_m == 2 and out["m2"].holm_m == 2
    assert out["m1"].p_holm == pytest.approx(0.04)
    assert out["m2"].label is C.Label.INCONCLUSIVE and out["m2"].reason.startswith("undefined")


def test_min_items_guard():
    rows = _rows("A", [1.0] * 5) + _rows("B", [0.0] * 5)
    r = C.bootstrap_contrast(rows, C.difference("A", "B"), C.mean_metric(), n_resamples=200)
    d = C.decide(r, "positive")
    assert d.label is C.Label.INCONCLUSIVE and d.reason == "too few items (5 < 20)"
    assert C.decide(r, "positive", min_items=5).label is C.Label.YES
    assert C.noninferior(r, "negative") is None


# --- task 5: seed 0, strata, No-first labels, SDE from an SE ----------------------------------


def test_default_seed_is_zero_and_10000():
    assert C.BOOT_SEED == 0 and C.N_RESAMPLES == 10_000
    rows = _rows("A", np.arange(40) % 3) + _rows("B", np.arange(40) % 5)
    w, m = C.difference("A", "B"), C.mean_metric()
    kw = {"n_resamples": 200, "keep_replicates": True}
    one = C.bootstrap_contrast(rows, w, m, **kw)
    two = C.bootstrap_contrast(rows, w, m, **kw)
    other = C.bootstrap_contrast(rows, w, m, seed=1, **kw)
    assert one.seed == 0
    np.testing.assert_array_equal(one.replicates, two.replicates)
    assert not np.array_equal(one.replicates, other.replicates)


def _strata_data(sizes=(("mgsm", 30), ("flores", 50), ("ifeval", 20))):
    """Pooled-ratio rows (broken, words) for es and en cells over several benchmarks; the item
    id is the pair id, shared by es and en. Returns rows, strata, hand sums per (bench, lang)."""
    rng = np.random.default_rng(3)
    rate = {"mgsm": 0.02, "flores": 0.10, "ifeval": 0.05}
    rows, strata, sums = [], {}, {}
    for bench, n in sizes:
        for i in range(n):
            pair = f"{bench}-{i:04d}"
            strata[pair] = bench
            for lang, extra in (("es", 0.01), ("en", 0.0)):
                words = int(rng.integers(20, 60))
                broken = int(rng.binomial(words, rate[bench] + extra))
                rows.append({"item": pair, "cell": lang, "stats": (broken, words)})
                acc = sums.setdefault((bench, lang), [0, 0])
                acc[0] += broken
                acc[1] += words
    return rows, strata, sums


def test_strata_pooled_ratio_estimate():
    rows, strata, sums = _strata_data()
    r = C.bootstrap_contrast(
        rows, C.difference("es", "en"), C.broken_words_per_100(), n_resamples=50, strata=strata
    )
    for lang in ("es", "en"):
        broken = sum(v[0] for (_, lg), v in sums.items() if lg == lang)
        words = sum(v[1] for (_, lg), v in sums.items() if lg == lang)
        assert r.cell_values[lang] == pytest.approx(100 * broken / words)
    assert r.estimate == pytest.approx(r.cell_values["es"] - r.cell_values["en"])
    assert r.strata_sizes == {"flores": 50, "ifeval": 20, "mgsm": 30}
    assert r.n_items == {"es": 100, "en": 100}


def test_strata_did_equals_hand_value():
    rows, strata, _ = _strata_data()
    rows4 = []
    for r in rows:
        rows4.append({**r, "cell": ("k4", r["cell"])})
        rows4.append({**r, "cell": ("k1", r["cell"]), "stats": (r["stats"][0] // 2, r["stats"][1])})
    w = C.q_parallelism_change(
        k_es=("k4", "es"), k1_es=("k1", "es"), k_en=("k4", "en"), k1_en=("k1", "en")
    )
    r = C.bootstrap_contrast(rows4, w, C.broken_words_per_100(), n_resamples=20, strata=strata)

    def rate(k, lang):
        b = sum(x["stats"][0] for x in rows4 if x["cell"] == (k, lang))
        n = sum(x["stats"][1] for x in rows4 if x["cell"] == (k, lang))
        return 100 * b / n

    hand = (rate("k4", "es") - rate("k1", "es")) - (rate("k4", "en") - rate("k1", "en"))
    assert r.estimate == pytest.approx(hand)


def _capture_idx(monkeypatch):
    seen = []
    real = C._chunk_sums

    def spy(arr, idx, seed_idx=None):
        seen.append((arr.shape[0], idx.copy()))
        return real(arr, idx, seed_idx)

    monkeypatch.setattr(C, "_chunk_sums", spy)
    return seen


def test_strata_keep_sizes_per_resample_and_share_es_en_draws(monkeypatch):
    rows, strata, _ = _strata_data()
    seen = _capture_idx(monkeypatch)
    C.bootstrap_contrast(
        rows, C.difference("es", "en"), C.broken_words_per_100(), n_resamples=40, strata=strata
    )
    assert len(seen) == 2  # one call per cell, one chunk
    (_, idx_es), (_, idx_en) = seen
    np.testing.assert_array_equal(idx_es, idx_en)  # es and en drawn together
    # stratum-major layout: flores [0,50), ifeval [50,70), mgsm [70,100); a draw never leaves
    # its stratum, so each resample has exactly n_s draws from stratum s
    assert idx_es.shape == (40, 100)
    for lo, hi in ((0, 50), (50, 70), (70, 100)):
        block = idx_es[:, lo:hi]
        assert ((block >= lo) & (block < hi)).all()


def test_strata_draw_sizes_override(monkeypatch):
    rows, strata, _ = _strata_data()
    seen = _capture_idx(monkeypatch)
    r = C.bootstrap_contrast(
        rows,
        C.difference("es", "en"),
        C.broken_words_per_100(),
        n_resamples=10,
        strata=strata,
        draw_sizes={"mgsm": 200, "flores": 962, "ifeval": 491},
    )
    n_rows, idx = seen[0]
    assert n_rows == 100 and idx.shape == (10, 200 + 962 + 491)
    assert r.strata_sizes == {"flores": 962, "ifeval": 491, "mgsm": 200}
    assert r.n_items == {"es": 100, "en": 100}  # items per cell stay the data size
    assert (idx[:, :962] < 50).all() and (idx[:, 962 : 962 + 491] >= 50).all()
    assert (idx[:, 962 + 491 :] >= 70).all()


def test_strata_single_stratum_same_estimate_as_unstratified():
    rows, strata, _ = _strata_data(sizes=(("mgsm", 60),))
    w, m = C.difference("es", "en"), C.broken_words_per_100()
    plain = C.bootstrap_contrast(rows, w, m, n_resamples=500)
    strat = C.bootstrap_contrast(rows, w, m, n_resamples=500, strata=strata)
    assert strat.estimate == plain.estimate and strat.cell_values == plain.cell_values
    assert strat.n_items == plain.n_items and strat.strata_sizes == {"mgsm": 60}
    assert plain.strata_sizes == {}
    assert strat.se == pytest.approx(plain.se, rel=0.25)  # same law, a different stream


def test_strata_none_is_byte_identical_to_unstratified_default():
    rows, _, _ = _strata_data()
    w, m = C.difference("es", "en"), C.broken_words_per_100()
    a = C.bootstrap_contrast(rows, w, m, n_resamples=100, keep_replicates=True)
    b = C.bootstrap_contrast(rows, w, m, n_resamples=100, keep_replicates=True, strata=None)
    np.testing.assert_array_equal(a.replicates, b.replicates)


def test_strata_se_below_unstratified_with_different_strata_means():
    rng = np.random.default_rng(5)
    rows, strata = [], {}
    for bench, mu, n in (("flores", 0.0, 40), ("ifeval", 10.0, 40)):
        for i in range(n):
            pair = f"{bench}-{i:03d}"
            strata[pair] = bench
            rows.append({"item": pair, "cell": "A", "value": mu + rng.normal(0, 1)})
            rows.append({"item": pair, "cell": "B", "value": rng.normal(0, 1)})
    w, m = {"A": 1.0}, C.mean_metric()  # the pooled mean mixes the two strata
    plain = C.bootstrap_contrast(rows, w, m, n_resamples=2000)
    strat = C.bootstrap_contrast(rows, w, m, n_resamples=2000, strata=strata)
    assert strat.se < 0.5 * plain.se


def test_strata_chunk_invariance(monkeypatch):
    rows, strata, _ = _strata_data()
    w, m = C.difference("es", "en"), C.broken_words_per_100()
    kw = {"n_resamples": 120, "strata": strata, "keep_replicates": True}
    full = C.bootstrap_contrast(rows, w, m, **kw)
    monkeypatch.setattr(C, "_CHUNK_VALUES", 700)  # a few resamples per chunk
    small = C.bootstrap_contrast(rows, w, m, **kw)
    np.testing.assert_array_equal(full.replicates, small.replicates)


def test_strata_errors():
    rows, strata, _ = _strata_data()
    w, m = C.difference("es", "en"), C.broken_words_per_100()
    missing = dict(strata)
    del missing["mgsm-0000"]
    with pytest.raises(ValueError, match="no stratum"):
        C.bootstrap_contrast(rows, w, m, n_resamples=10, strata=missing)
    with pytest.raises(ValueError, match="paired"):
        C.bootstrap_contrast(rows, w, m, n_resamples=10, strata=strata, paired=False)
    with pytest.raises(ValueError, match="needs strata"):
        C.bootstrap_contrast(rows, w, m, n_resamples=10, draw_sizes={"mgsm": 5})
    with pytest.raises(ValueError, match="unknown stratum"):
        C.bootstrap_contrast(rows, w, m, n_resamples=10, strata=strata, draw_sizes={"x": 5})
    with pytest.raises(ValueError, match=">= 1"):
        C.bootstrap_contrast(rows, w, m, n_resamples=10, strata=strata, draw_sizes={"mgsm": 0})
    with pytest.raises(ValueError, match="empty stratum"):
        C.bootstrap_contrast(rows, w, m, n_resamples=10, strata={**strata, "mgsm-0001": ""})


@pytest.mark.parametrize(
    ("eq", "ci95", "label", "below"),
    [
        ((-0.9, 0.9), (-1.2, 1.2), "no", False),  # 90% inside (-1, 1): No
        ((-0.9, 0.9), (0.05, 0.8), "no", True),  # also significant: No, effect below delta
        ((-1.0, 0.5), (-1.2, 0.7), "inconclusive", False),  # exactly -1 is not strictly inside
        ((0.3, 1.4), (0.2, 1.5), "yes", False),
        ((-1.4, -0.3), (-1.5, -0.2), "reverse", False),
        ((-0.3, 1.2), (-0.5, 1.5), "inconclusive", False),
    ],
)
def test_decide_no_first_table37_labels(eq, ci95, label, below):
    r = _fake(0.0, *ci95, *eq, kind="broken_per_100")
    d = C.decide(r, "positive")
    assert (d.label.value, d.effect_below_delta) == (label, below)
    assert d.delta == 1.0


def test_decide_effect_first_keeps_old_order():
    r = _fake(0.0, 0.05, 0.8, -0.9, 0.9, kind="broken_per_100")
    assert C.decide(r, "positive", precedence="effect-first").label is C.Label.YES
    assert C.decide(r, "positive").label is C.Label.NO
    with pytest.raises(ValueError, match="precedence"):
        C.decide(r, "positive", precedence="other")
    # the Holm label follows the same order: equivalence is not adjusted by Holm
    assert C.decide(r, "positive", p_holm=0.01).label_holm is C.Label.NO
    first = C.decide(r, "positive", p_holm=0.01, precedence="effect-first")
    assert first.label_holm is C.Label.YES
    out = C.decide_family({"k": _fake(-0.1, -0.2, -0.01, -0.18, -0.02, p=0.001)}, "Q2.1")
    assert out["k"].effect_below_delta is False and out["k"].label is C.Label.YES


@pytest.mark.parametrize(("m", "sde"), [(1, 0.84048), (5, 1.02523)])
def test_sde_from_se_formula_values(m, sde):
    d = C.sde_from_se(0.30, n_tests=m)
    assert d.sde == pytest.approx(sde, abs=1e-4)
    assert d.se_full == 0.30 and d.n_tests == m and d.alpha == 0.05 and d.power == 0.80
    assert d.equivalence_margin == pytest.approx(0.87792, abs=1e-4)  # "No reach"
    assert d.no_reach == d.equivalence_margin


def test_sde_from_se_agrees_with_pilot_path_and_validates():
    rows, _, _ = _strata_data()
    pilot = C.bootstrap_contrast(
        rows, C.difference("es", "en"), C.broken_words_per_100(), n_resamples=300
    )
    old = C.smallest_detectable_effect(pilot, 240, n_tests=5)
    new = C.sde_from_se(old.se_full, n_tests=5)
    assert (new.sde, new.equivalence_margin) == pytest.approx((old.sde, old.equivalence_margin))
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="se_full"):
            C.sde_from_se(bad)
    with pytest.raises(ValueError, match="n_tests"):
        C.sde_from_se(0.3, n_tests=0)


# --- task 6 follow-ups: effect_below_delta, projected results, seeds='resample' with strata ----


def test_effect_below_delta_only_under_no_first():
    r = _fake(0.0, 0.05, 0.8, -0.9, 0.9, kind="broken_per_100")  # significant and equivalent
    no_first = C.decide(r, "positive")
    assert no_first.effect_below_delta is True and no_first.label is C.Label.NO
    first = C.decide(r, "positive", precedence="effect-first")
    assert first.label is C.Label.YES and first.effect_below_delta is False
    assert first.significant and first.equivalent  # the flags themselves are unchanged


def test_decide_refuses_a_draw_sizes_projected_result():
    rows, strata, _ = _strata_data()
    w, m = C.difference("es", "en"), C.broken_words_per_100()
    real = C.bootstrap_contrast(rows, w, m, n_resamples=50, strata=strata)
    assert real.strata_items == {"flores": 50, "ifeval": 20, "mgsm": 30}
    C.decide(real, "positive")  # draws = items: accepted
    projected = C.bootstrap_contrast(
        rows, w, m, n_resamples=50, strata=strata, draw_sizes={"mgsm": 200}
    )
    assert projected.strata_items == real.strata_items
    with pytest.raises(ValueError, match="sde_from_se"):
        C.decide(projected, "positive")
    with pytest.raises(ValueError, match="sde_from_se"):
        C.decide_family({"pooled": projected}, "Q3a.2")
    # an explicit draw size equal to the stratum size is not a projection
    same = C.bootstrap_contrast(rows, w, m, n_resamples=50, strata=strata, draw_sizes={"mgsm": 30})
    C.decide(same, "positive")


def _two_seed_strata_rows():
    rows, strata, _ = _strata_data()
    out = []
    for r in rows:
        b, n = r["stats"]
        out.append({**r, "seed": 0})
        out.append({**r, "seed": 1, "stats": (b + 1, n)})
    return out, strata


def test_seeds_resample_with_strata_and_draw_sizes_shape_and_chunk_invariance(monkeypatch):
    rows, strata = _two_seed_strata_rows()
    w, m = C.difference("es", "en"), C.broken_words_per_100()
    sizes = {"mgsm": 200, "flores": 962, "ifeval": 491}
    kw = {
        "n_resamples": 30,
        "seeds": "resample",
        "strata": strata,
        "draw_sizes": sizes,
        "keep_replicates": True,
    }
    seen = []
    real = C._chunk_sums

    def spy(arr, idx, seed_idx=None):
        seen.append((arr.shape, idx.shape, None if seed_idx is None else seed_idx.shape))
        return real(arr, idx, seed_idx)

    monkeypatch.setattr(C, "_chunk_sums", spy)
    full = C.bootstrap_contrast(rows, w, m, **kw)
    total = sum(sizes.values())
    assert seen == [((100, 2, 2), (30, total), (30, total, 2))] * 2  # es, en; one chunk
    assert full.strata_sizes == {"flores": 962, "ifeval": 491, "mgsm": 200}
    assert full.replicates.shape == (30,) and np.isfinite(full.replicates).all()
    seen.clear()
    monkeypatch.setattr(C, "_CHUNK_VALUES", 1000)  # 1000 // 400 values = 2 resamples per chunk
    small = C.bootstrap_contrast(rows, w, m, **kw)
    assert len(seen) == 2 * 15
    np.testing.assert_array_equal(full.replicates, small.replicates)
