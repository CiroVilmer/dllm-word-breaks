"""Contrast statistics of the comparison experiment (`analysis/contrasts.py`), on synthetic rows.

Simulation tests use few resamples and few repetitions with fixed seeds, and tolerances of
several binomial standard errors, so they are fast and do not flake. Their rates are simulation
results, not experiment results."""

from __future__ import annotations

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
    one = C.bootstrap_contrast(rows, {"A": 1.0}, m, n_resamples=b, keep_replicates=True)
    np.testing.assert_allclose(one.replicates, sa, rtol=1e-6)
    assert estimate_ci(one.replicates) == pytest.approx(estimate_ci(sa), rel=1e-5)
    diff = C.bootstrap_contrast(
        rows, C.difference("A", "B"), m, n_resamples=b, keep_replicates=True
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
        n_items={"a": 10},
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
        # Lakens's "different and equivalent": yes wins, flags show it
        ((-0.04, -0.01, -0.035, -0.015), "negative", "yes", True, True),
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
