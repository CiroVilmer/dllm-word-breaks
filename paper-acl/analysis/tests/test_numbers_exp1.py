"""Tests of numbers_exp1: unit tests on synthetic item rows (hand-computed values) and one
integration test against the paper outline's targets (skipped without the per-item files)."""

import numbers_exp1 as N
import numpy as np
import paperlib as P
import pytest

M = N.FDV2


def row(
    pair,
    bench,
    setting,
    lang,
    *,
    model=M,
    nw=0,
    sp=0,
    words=10,
    multi=2,
    q=None,
    nc=10,
    ncf=10,
    gen=10,
    ow=10,
    lang_instr="",
    dup=0,
    trunc="false",
    chrf="",
):
    return {
        "experiment": "synthetic",
        "model": model,
        "benchmark": bench,
        "setting": setting,
        "lang": lang,
        "pair": pair,
        "bw_non_word": str(nw),
        "bw_splice": str(sp),
        "bw_words": str(words),
        "bw_multi": str(multi),
        "quality_primary": "" if q is None else str(q),
        "n_content": str(nc),
        "n_content_fwds": str(ncf),
        "nfe_gen": str(gen),
        "out_words": str(ow),
        "ifeval_has_language_instr": lang_instr,
        "bw_duplicate": str(dup),
        "truncated": trunc,
        "chrf_stats": chrf,
    }


def all_idx(p):
    return np.arange(p.n)


# --------------------------------------------------------------------------- bootstrap


@pytest.mark.parametrize("strata", [None, np.array(["a"] * 7 + ["b"] * 5)])
def test_bootstrap_matches_paperlib_draws(strata):
    rng = np.random.default_rng(5)
    num, den = rng.integers(0, 5, 12).astype(float), rng.integers(5, 20, 12).astype(float)
    stat = N.ratio_stat(num, den)
    mine = N.bootstrap({"r": stat}, 12, strata=strata, n_resamples=300, seed=0, chunk=70)["r"]
    ref = P.paired_bootstrap(lambda ix: float(stat(ix)), 12, strata=strata, n_resamples=300, seed=0)
    assert mine == pytest.approx(ref, abs=1e-12)


def test_ratio_stat_handles_rows_and_zero_denominator():
    stat = N.ratio_stat(np.array([1.0, 3.0]), np.array([10.0, 0.0]))
    assert float(stat(np.array([0, 1]))) == pytest.approx(100 * 4 / 10)
    out = stat(np.array([[1, 1], [0, 0]]))
    assert np.isnan(out[0]) and out[1] == pytest.approx(100 * 2 / 20)


# --------------------------------------------------------------------------- rates with the exclusion


def synthetic_rates():
    rows = [
        # MGSM: two pairs
        row("m1", "mgsm", "s", "es", nw=1, sp=1, words=50, multi=10),
        row("m1", "mgsm", "s", "en", nw=0, sp=0, words=40, multi=2),
        row("m2", "mgsm", "s", "es", nw=2, sp=0, words=50, multi=10),
        row("m2", "mgsm", "s", "en", nw=1, sp=0, words=60, multi=3),
        # IFEval: i1 kept, i2 asks for another language (in the en item only) -> excluded
        row("i1", "ifeval", "s", "es", nw=4, sp=2, words=100, multi=30),
        row("i1", "ifeval", "s", "en", nw=1, sp=0, words=100, multi=5),
        row("i2", "ifeval", "s", "es", nw=50, sp=50, words=10, multi=5),
        row("i2", "ifeval", "s", "en", nw=9, sp=9, words=10, multi=1, lang_instr="True"),
        # IFEval i3 exists only in es: not a pair
        row("i3", "ifeval", "s", "es", nw=7, words=10, multi=1),
    ]
    idx = P.index_cells(rows)
    return idx, P.ifeval_language_exclusion(idx)


def test_collect_pairs_exclusion_and_strata():
    idx, excl = synthetic_rates()
    assert excl == {"i2"}
    p = N.collect(idx, {"x": (M, "s")}, ("mgsm", "ifeval"), N.WB_FIELDS, excl)
    assert p.pairs == ["m1", "m2", "i1"]
    assert p.strata.tolist() == ["mgsm", "mgsm", "ifeval"]
    assert p.v["x.es.num"].tolist() == [2.0, 2.0, 6.0]


def test_wb_stats_per_word_per_multi_and_ratios():
    idx, excl = synthetic_rates()
    p = N.collect(idx, {"x": (M, "s")}, ("mgsm", "ifeval"), N.WB_FIELDS, excl)
    st = {k: float(f(all_idx(p))) for k, f in N.wb_stats(p, "x").items()}
    # es: breaks 2 + 2 + 6 = 10, words 200, multi 50; en: breaks 0 + 1 + 1 = 2, words 200, multi 10
    assert st["es.perword"] == pytest.approx(5.0)
    assert st["en.perword"] == pytest.approx(1.0)
    assert st["es.permulti"] == pytest.approx(20.0)
    assert st["en.permulti"] == pytest.approx(20.0)
    assert st["ratio.perword"] == pytest.approx(5.0)
    assert st["ratio.permulti"] == pytest.approx(1.0)
    assert N.multi_share(p, "x", "es") == pytest.approx(25.0)
    assert N.multi_share(p, "x", "en") == pytest.approx(5.0)


def test_collect_raises_on_missing_cell_and_empty_field():
    idx, excl = synthetic_rates()
    with pytest.raises(P.RegistryError):
        N.collect(idx, {"x": (M, "other")}, ("mgsm",), N.WB_FIELDS)
    with pytest.raises(P.RegistryError):
        N.collect(idx, {"x": (M, "s")}, ("mgsm",), {"q": N.f_score})


def test_cell_ratio_uses_all_items():
    rows = [
        row("a", "mgsm", "s", "es", nc=30, ncf=10, gen=12, ow=6),
        row("b", "mgsm", "s", "es", nc=10, ncf=10, gen=8, ow=4),
        row("c", "ifeval", "s", "es", nc=20, ncf=5, gen=5, ow=10, lang_instr="True"),
    ]
    idx = P.index_cells(rows)
    assert N.cell_ratio(
        idx, M, "s", ("mgsm",), "es", "n_content", "n_content_fwds"
    ) == pytest.approx(2.0)
    # the IFEval language exclusion does not apply to forwards: 60 / 25 and 25 / 20
    assert N.cell_ratio(
        idx, M, "s", ("mgsm", "ifeval"), "es", "n_content", "n_content_fwds"
    ) == pytest.approx(60 / 25)
    assert N.cell_ratio(
        idx, M, "s", ("mgsm", "ifeval"), "es", "nfe_gen", "out_words"
    ) == pytest.approx(25 / 20)


# --------------------------------------------------------------------------- C1, C3, LLaDA


def scored(cells_scores):
    """cells_scores: {setting: {lang: [scores per pair]}} -> index."""
    rows = []
    for setting, by_lang in cells_scores.items():
        for lang, qs in by_lang.items():
            rows += [row(f"p{i}", "mgsm", setting, lang, q=q) for i, q in enumerate(qs)]
    return P.index_cells(rows)


def test_c1_drop_difference():
    idx = scored(
        {
            "k1-b16": {"es": [1, 1, 1, 0], "en": [1, 1, 1, 1]},
            "k4-b16": {"es": [0, 0, 1, 0], "en": [1, 0, 1, 1]},
        }
    )
    p = N.collect(
        idx, {"k1": N.DECODERS["k1"], "k4": N.DECODERS["k4"]}, ("mgsm",), {"q": N.f_score}
    )
    st = {k: float(f(all_idx(p))) for k, f in N.c1_stats(p).items()}
    # es: 25 - 75 = -50 pp; en: 75 - 100 = -25 pp; es minus en = -25 pp
    assert st == pytest.approx({"es": -50.0, "en": -25.0, "diff": -25.0})


def test_square_steps_and_averaged_effects():
    # MGSM accuracy per cell, 4 pairs: es k1 50, thr 25, l2r 75, pard 75; en k1 75, thr 75, l2r 100, pard 100
    idx = scored(
        {
            "k1-b16": {"es": [1, 1, 0, 0], "en": [1, 1, 1, 0]},
            "tau0.9-b16": {"es": [1, 0, 0, 0], "en": [1, 1, 1, 0]},
            "ptau1.0-b16": {"es": [1, 1, 1, 0], "en": [1, 1, 1, 1]},
            "ptau0.9-b16": {"es": [1, 1, 1, 0], "en": [1, 1, 1, 1]},
        }
    )
    p = N.collect(
        idx, {d: N.DECODERS[d] for d in ("k1", "thr", "l2r", "pard")}, ("mgsm",), {"q": N.f_score}
    )
    st = {k: float(f(all_idx(p))) for k, f in N.square_stats(p).items()}
    assert st["parconf.es"] == pytest.approx(-25.0) and st["parconf.en"] == pytest.approx(0.0)
    assert st["parfront.es"] == pytest.approx(0.0) and st["parfront.en"] == pytest.approx(0.0)
    assert st["orderone.es"] == pytest.approx(25.0) and st["orderone.en"] == pytest.approx(25.0)
    assert st["ordermany.es"] == pytest.approx(50.0) and st["ordermany.en"] == pytest.approx(25.0)
    assert st["order.es"] == pytest.approx(37.5) and st["order.en"] == pytest.approx(25.0)
    assert st["par.es"] == pytest.approx(-12.5) and st["par.en"] == pytest.approx(0.0)
    assert st["order.diff"] == pytest.approx(12.5) and st["par.diff"] == pytest.approx(-12.5)
    assert st["parconf.diff"] == pytest.approx(-25.0)


def test_llada_levels_and_rises():
    rows = []
    # low cell: es 1 break / 100 words, en 0; high cell: es 6 / 100, en 1 / 100 (two pairs)
    for pair, (lo_es, hi_es, hi_en) in {"a": (1, 4, 1), "b": (0, 2, 0)}.items():
        rows += [
            row(pair, "mgsm", "low", "es", model=N.LLADA, nw=lo_es, words=50),
            row(pair, "mgsm", "low", "en", model=N.LLADA, nw=0, words=50),
            row(pair, "mgsm", "high", "es", model=N.LLADA, sp=hi_es, words=50),
            row(pair, "mgsm", "high", "en", model=N.LLADA, nw=hi_en, words=50),
        ]
    idx = P.index_cells(rows)
    p = N.collect(idx, {"low": (N.LLADA, "low"), "high": (N.LLADA, "high")}, ("mgsm",), N.WB_FIELDS)
    st = {k: float(f(all_idx(p))) for k, f in N.llada_stats(p).items()}
    assert st["low.es"] == pytest.approx(1.0) and st["high.es"] == pytest.approx(6.0)
    assert st["low.en"] == pytest.approx(0.0) and st["high.en"] == pytest.approx(1.0)
    assert st["rise.es"] == pytest.approx(5.0) and st["rise.en"] == pytest.approx(1.0)
    assert st["rise.diff"] == pytest.approx(4.0)


# --------------------------------------------------------------------------- table-37 family


def k1k4_idx():
    """Two MGSM pairs, k1 and k4 cells, hand-computed rates (breaks per 100 words):
    es k1 2.0, en k1 1.0, es k4 10.0, en k4 4.0; per 100 multi-token words 10 / 10 / 50 / 40."""
    rows = []
    for pair, (a, b, c, d) in {
        "p1": ((1, 0), (0, 1), (4, 2), (2, 0)),
        "p2": ((0, 1), (0, 0), (3, 1), (2, 0)),
    }.items():
        # (nw, sp) of es k1, en k1, es k4, en k4
        for setting, lang, (nw, sp), multi in (
            ("k1-b16", "es", a, 10),
            ("k1-b16", "en", b, 5),
            ("k4-b16", "es", c, 10),
            ("k4-b16", "en", d, 5),
        ):
            rows.append(row(pair, "mgsm", setting, lang, nw=nw, sp=sp, words=50, multi=multi))
    return P.index_cells(rows)


def test_t37_stats_contrast_relative_rises_and_growth():
    p = N.collect(
        k1k4_idx(),
        {"k1": N.DECODERS["k1"], "k4": N.DECODERS["k4"]},
        ("mgsm",),
        N.SENS_FIELDS,
    )
    st = {k: float(f(all_idx(p))) for k, f in N.t37_stats(p, "k4", growth=True).items()}
    assert st["rate.k1.es"] == pytest.approx(2.0) and st["rate.k4.es"] == pytest.approx(10.0)
    assert st["rate.k1.en"] == pytest.approx(1.0) and st["rate.k4.en"] == pytest.approx(4.0)
    assert st["rise.es"] == pytest.approx(8.0) and st["rise.en"] == pytest.approx(3.0)
    assert st["contrast"] == pytest.approx(5.0)
    assert st["rel.es"] == pytest.approx(5.0) and st["rel.en"] == pytest.approx(4.0)
    assert st["rel.ratio"] == pytest.approx(1.25)
    # per 100 multi-token words: es 2/20 -> 10/20 (x5), en 1/10 -> 4/10 (x4)
    assert st["growth.es"] == pytest.approx(5.0) and st["growth.en"] == pytest.approx(4.0)
    assert st["growth.ratio"] == pytest.approx(1.25)
    assert "growth.es" not in N.t37_stats(p, "k4")


def test_t37_stats_threshold_uses_its_own_cell():
    rows = []
    for setting, nw in (("k1-b16", 1), ("tau0.9-b16", 3)):
        rows += [row("p1", "mgsm", setting, "es", nw=nw, words=100)]
        rows += [row("p1", "mgsm", setting, "en", nw=1, words=100)]
    p = N.collect(
        P.index_cells(rows),
        {"k1": N.DECODERS["k1"], "thr": N.DECODERS["thr"]},
        ("mgsm",),
        N.SENS_FIELDS,
    )
    assert float(N.t37_stats(p, "thr")["contrast"](all_idx(p))) == pytest.approx(2.0)


def test_masks_untruncated_and_loop_free_and_subset():
    rows = []
    # p1 clean; p2 truncated in the es k4 cell; p3 loops (3 duplicates in 20 words = 15%) in en k1;
    # p4 has 2 duplicates in 20 words (10%): not a loop; p5 has no words: not a loop
    spec = {
        "p1": {},
        "p2": {("k4-b16", "es"): {"trunc": "true"}},
        "p3": {("k1-b16", "en"): {"dup": 3, "words": 20}},
        "p4": {("k1-b16", "es"): {"dup": 2, "words": 20}},
        "p5": {("k1-b16", "es"): {"dup": 0, "words": 0}},
    }
    for pair, over in spec.items():
        for setting in ("k1-b16", "k4-b16"):
            for lang in ("es", "en"):
                rows.append(row(pair, "mgsm", setting, lang, **over.get((setting, lang), {})))
    p = N.collect(
        P.index_cells(rows),
        {"k1": N.DECODERS["k1"], "k4": N.DECODERS["k4"]},
        ("mgsm",),
        N.SENS_FIELDS,
    )
    assert p.pairs == ["p1", "p2", "p3", "p4", "p5"]
    assert N.untruncated_mask(p, ("k1", "k4")).tolist() == [True, False, True, True, True]
    assert N.loop_free_mask(p, ("k1", "k4")).tolist() == [True, True, False, True, True]
    sub = p.subset(N.untruncated_mask(p, ("k1", "k4")) & N.loop_free_mask(p, ("k1", "k4")))
    assert sub.pairs == ["p1", "p4", "p5"] and sub.n == 3
    assert sub.strata.tolist() == ["mgsm"] * 3 and len(sub.v["k1.es.num"]) == 3
    with pytest.raises(P.RegistryError):
        p.subset(np.array([True, False]))


def test_trunc_flag_and_counts_with_exclusion():
    assert N.f_trunc({"truncated": "true"}) == 1.0 and N.f_trunc({"truncated": "false"}) == 0.0
    assert np.isnan(N.f_trunc({"truncated": ""}))
    rows = [
        row("m1", "mgsm", "s", "es", trunc="true"),
        row("m2", "mgsm", "s", "es"),
        row("i1", "ifeval", "s", "es", trunc="true"),
        row("i2", "ifeval", "s", "es", trunc="true", lang_instr="True"),
        row("i3", "ifeval", "s", "es"),
    ]
    idx = P.index_cells(rows)
    assert N.trunc_counts(idx, M, "s", ("mgsm",), "es") == (1, 2)
    assert N.trunc_counts(idx, M, "s", ("mgsm", "ifeval"), "es") == (3, 5)
    # excluding the IFEval pair i2 leaves 4 items, 2 truncated
    assert N.trunc_counts(idx, M, "s", ("mgsm", "ifeval"), "es", {"i2"}) == (2, 4)
    with pytest.raises(P.RegistryError):
        N.trunc_counts(idx, M, "s", ("flores",), "es")


# --------------------------------------------------------------------------- bootstrap, t37 draws


def test_bootstrap_ext_t37_draws_ci90_and_se():
    # strata b (items 0-2) and a (items 3-4): sorted label order, one generator per stratum
    strata = np.array(["b", "b", "b", "a", "a"])
    num = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    den = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
    stat = N.ratio_stat(num, den)
    n_res = 60
    ga, gb = np.random.default_rng([0, 2, 0]), np.random.default_rng([0, 2, 1])
    idx = np.concatenate(
        [
            np.array([3, 4])[ga.choice(2, size=(n_res, 2))],
            np.array([0, 1, 2])[gb.choice(3, size=(n_res, 3))],
        ],
        axis=1,
    )
    reps = stat(idx)
    for chunk in (n_res, 7):  # the stream does not depend on the chunking
        got = N.bootstrap_ext(
            {"r": stat}, 5, strata=strata, n_resamples=n_res, chunk=chunk, scheme="t37"
        )["r"]
        assert got.est == pytest.approx(float(stat(np.arange(5))))
        assert (got.lo, got.hi) == pytest.approx(tuple(np.percentile(reps, [2.5, 97.5])))
        assert (got.lo90, got.hi90) == pytest.approx(tuple(np.percentile(reps, [5.0, 95.0])))
        assert got.se == pytest.approx(float(np.std(reps, ddof=1)))
        assert got.ci95 == (got.est, got.lo, got.hi) and got.ci90 == (got.est, got.lo90, got.hi90)


def test_bootstrap_ext_paperlib_scheme_equals_bootstrap_and_rejects_unknown():
    num, den = np.array([1.0, 3.0, 2.0, 0.0]), np.array([5.0, 9.0, 4.0, 6.0])
    stat = N.ratio_stat(num, den)
    a = N.bootstrap_ext({"r": stat}, 4, n_resamples=80, scheme="paperlib")["r"]
    assert a.ci95 == pytest.approx(N.bootstrap({"r": stat}, 4, n_resamples=80)["r"], abs=1e-12)
    with pytest.raises(P.RegistryError):
        N.bootstrap_ext({"r": stat}, 4, n_resamples=5, scheme="nope")


def test_bootstrap_ext_nan_replicates_are_left_out():
    # item 1 has a zero denominator: resamples drawing only it give NaN and are dropped
    stat = N.ratio_stat(np.array([1.0, 0.0]), np.array([2.0, 0.0]))
    b = N.bootstrap_ext({"r": stat}, 2, n_resamples=200, scheme="t37")["r"]
    assert np.isfinite([b.lo, b.hi, b.se]).all() and b.est == pytest.approx(50.0)


# --------------------------------------------------------------------------- chrF++


def test_chrf_f_score_known_values():
    full = np.tile([10.0, 10.0, 10.0], 8)[None, :]  # hyp = ref = match for all 8 orders
    half = np.tile([10.0, 10.0, 5.0], 8)[None, :]  # precision = recall = 0.5
    one_order = np.zeros((1, 24))
    one_order[0, :3] = [10.0, 10.0, 5.0]  # the other orders are not effective: left out
    assert N.chrf_f_score(full)[0] == pytest.approx(100.0)
    assert N.chrf_f_score(half)[0] == pytest.approx(50.0)
    assert N.chrf_f_score(one_order)[0] == pytest.approx(50.0)
    assert N.chrf_f_score(np.zeros((1, 24)))[0] == 0.0
    # beta = 2 weighs recall: precision 1, recall 0.5 -> 100 * 5 * 0.5 / (4 * 1 + 0.5)
    pr = np.zeros((1, 24))
    pr[0, :3] = [5.0, 10.0, 5.0]
    assert N.chrf_f_score(pr)[0] == pytest.approx(100 * 5 * 0.5 / 4.5)


def test_chrf_stat_sums_statistics_and_matches_between_idx_shapes():
    rng = np.random.default_rng(3)
    arr = rng.integers(1, 20, size=(6, 24)).astype(float)
    arr[:, 2::3] = np.minimum(arr[:, 2::3], np.minimum(arr[:, 0::3], arr[:, 1::3]))
    stat = N.chrf_stat(arr)
    assert float(stat(np.array([0, 2, 2]))) == pytest.approx(
        N.chrf_f_score(arr[[0, 2, 2]].sum(axis=0)[None, :])[0]
    )
    idx = rng.integers(0, 6, size=(5, 6))
    many = stat(idx)
    assert many.shape == (5,)
    for i in range(5):
        assert many[i] == pytest.approx(float(stat(idx[i])))


def test_chrf_field_parses_the_row_statistics():
    text = "[" + ",".join(str(i) for i in range(24)) + "]"
    assert N.f_chrf(5)({"chrf_stats": text}) == 5.0
    assert np.isnan(N.f_chrf(0)({"chrf_stats": ""}))
    with pytest.raises(P.RegistryError):
        N.f_chrf(0)({"chrf_stats": "[1, 2, 3]"})


def test_c1_chrf_stats_change_per_language():
    def stats(hyp, match):  # all eight orders alike
        return "[" + ",".join(str(v) for _ in range(8) for v in (10, 10, match)) + "]"

    rows = []
    for pair in ("a", "b"):
        rows += [
            row(pair, "flores", "k1-b16", "es", chrf=stats(10, 10)),  # chrF 100
            row(pair, "flores", "k4-b16", "es", chrf=stats(10, 5)),  # chrF 50
            row(pair, "flores", "k1-b16", "en", chrf=stats(10, 10)),  # chrF 100
            row(pair, "flores", "k4-b16", "en", chrf=stats(10, 8)),  # chrF 80 (p = r = 0.8)
        ]
    p = N.collect(
        P.index_cells(rows),
        {"k1": N.DECODERS["k1"], "k4": N.DECODERS["k4"]},
        ("flores",),
        N.CHRF_FIELDS,
    )
    st = {k: float(f(all_idx(p))) for k, f in N.c1_chrf_stats(p).items()}
    assert st["k1.es"] == pytest.approx(100.0) and st["k4.es"] == pytest.approx(50.0)
    assert st["es"] == pytest.approx(-50.0) and st["en"] == pytest.approx(-20.0)
    assert st["diff"] == pytest.approx(-30.0)


# --------------------------------------------------------------------------- checked words


def word(sample, skip=None, multi=True, fwds=(3, 4), subtype=None):
    return {
        "sample_id": sample,
        "skip": skip,
        "multi_token": multi,
        "reveal_fwds": list(fwds),
        "subtype": subtype,
    }


def test_checked_by_sample_counts_only_checked_multi_token_words():
    rows = [
        word("s1", subtype="non_word"),  # checked, break
        word("s1", subtype="splice"),  # checked, break
        word("s1"),  # checked, fine
        word("s1", skip="proper_noun", subtype=None),  # skipped: in no count
        word(
            "s1", multi=False, fwds=(2,), subtype="duplicate"
        ),  # single token: not checked, no break
        word("s1", fwds=(), subtype=None),  # multi-token but no revealed piece: left out
        word("s2", multi=False, fwds=(1,)),
    ]
    out = N.checked_by_sample(rows)
    # [word breaks of all scored words, breaks among checked, checked]
    assert out["s1"] == [2, 2, 3]
    assert out["s2"] == [0, 0, 0]


def test_iter_word_rows_skips_sample_rows(tmp_path):
    f = tmp_path / "w.jsonl"
    lines = [
        {"kind": "sample", "sample_id": "s1", "kept_text": 'a "kind": "word" b'},
        {"kind": "word", "sample_id": "s1", "skip": None},
        {"kind": "word", "sample_id": "s2", "skip": "digits"},
    ]
    f.write_text("\n".join(__import__("json").dumps(d) for d in lines) + "\n", encoding="utf-8")
    assert [d["sample_id"] for d in N.iter_word_rows(f)] == ["s1", "s2"]


def test_attach_checked_requires_word_breaks_to_equal_items(tmp_path):
    import json

    rows = [
        row("p1", "mgsm", "ptau1.0-b16", "es", nw=1, sp=1),
        row("p1", "mgsm", "ptau1.0-b16", "en", nw=0),
    ]
    for r in rows:
        r["item_id"] = f"mgsm-{r['lang']}-1"
        r["experiment"] = "e"
    # attach_checked loops over the three benchmarks: give the other two an (empty) cell each
    for b in ("flores", "ifeval"):
        for lang in ("es", "en"):
            rows.append(row("q", b, "ptau1.0-b16", lang))
            rows[-1]["item_id"] = f"{b}-{lang}-1"
            rows[-1]["experiment"] = f"e{b}"
    idx = P.index_cells(rows)
    p = N.collect(idx, {"x": N.DECODERS["l2r"]}, N.BENCHES, N.WB_FIELDS)

    class FakeReg:
        def path(self, rel):
            return tmp_path / rel.replace("/", "_")

    def write(exp, words):
        rel = f"results/{exp}/metrics/broken_words@2/{exp}-{M}-ptau1.0-b16-s0.jsonl"
        (tmp_path / rel.replace("/", "_")).write_text(
            "\n".join(json.dumps({"kind": "word", **w}) for w in words) + "\n", encoding="utf-8"
        )

    write(
        "e",
        [
            word("mgsm-es-1", subtype="non_word"),
            word("mgsm-es-1", subtype="splice"),
            word("mgsm-es-1"),
            word("mgsm-en-1"),
        ],
    )
    write("eflores", [])
    write("eifeval", [])
    files, exps = N.attach_checked(FakeReg(), idx, p, "l2r")
    assert exps == ["e", "eflores", "eifeval"] and len(files) == 3
    k = p.pairs.index("p1")
    assert p.v["x.es.cwb"][k] == 2 and p.v["x.es.cn"][k] == 3 and p.v["x.en.cn"][k] == 1
    # a word-row count that disagrees with items.csv is an error
    write("e", [word("mgsm-es-1", subtype="non_word"), word("mgsm-en-1")])
    with pytest.raises(P.RegistryError):
        N.attach_checked(FakeReg(), idx, p, "l2r")


# --------------------------------------------------------------------------- integration


def _data_root():
    try:
        return P.default_data_root()
    except Exception:  # noqa: BLE001
        return None


ROOT = _data_root()
HAS_DATA = ROOT is not None and (ROOT / "results" / "cp1-main-mgsm" / "items.csv").exists()

# Outline targets (vault/10-research/investigations/2026-12-09-paper-outline.md), as displays.
EXACT = {
    "fert.qwen.es.multi": "33.4",
    "fert.qwen.en.multi": "5.9",
    "t37.pooled.est": "+7.75",
    "t37.pooled.ci": "[+6.50, +9.04]",
    "t37.pooled.pairs": "1,625",
    "t37.mgsm.est": "+6.26",
    "t37.flores.est": "+7.61",
    "t37.ifeval.est": "+7.82",
    "t37.excluded": "28",
    "wb.pooled.k1.es": "2.36",
    "wb.pooled.k4.es": "10.57",
    "wb.pooled.k1.en": "0.14",
    "wb.pooled.k4.en": "0.61",
    "score.mgsm.k1.es": "61.5",
    "score.mgsm.k4.es": "12.0",
    "score.mgsm.k1.en": "76.5",
    "score.mgsm.k4.en": "41.5",
    "c1.mgsm.diff": "-14.5",
    "c1.ifeval.diff": "+2.4",
    "llada.mgsm.rise.diff": "+2.02",
    "llada.flores.rise.diff": "+4.30",
    "wb.pooled.thr.es": "2.53",
    "wb.pooled.thr.es.ci": "[2.27, 2.82]",
    "wb.pooled.thr.en": "0.15",
    "wb.pooled.thr.en.ci": "[0.10, 0.21]",
    "fpw.mgsm.thr.es": "1.27",
    "fpw.mgsm.thr.en": "0.81",
    "fpw.flores.thr.es": "1.69",
    "fpw.flores.thr.en": "1.07",
    "fpw.ifeval.thr.es": "1.07",
    "fpw.ifeval.thr.en": "0.91",
    "tpf.mgsm.thr.es": "1.71",
    "tpf.mgsm.thr.en": "2.44",
    "tpf.flores.thr.es": "1.18",
    "tpf.flores.thr.en": "1.32",
    "tpf.ifeval.thr.es": "1.67",
    "tpf.ifeval.thr.en": "1.57",
    "c2.pooled.k4.es.permulti": "45.79",
    "c2.pooled.k4.en.permulti": "20.42",
    "c2.pooled.thr.ratio.permulti": "2.4",
    "c2.pooled.thr.ratio.permulti.ci": "[1.6, 3.5]",
    "c2.pooled.l2r.es.permulti": "0.71",
    "c2.pooled.l2r.en.permulti": "1.27",
    "c2.pooled.l2r.ratio.permulti": "0.6",
    "c2.pooled.l2r.ratio.permulti.ci": "[0.3, 1.1]",
    "c2.pooled.pard.es.permulti": "1.40",
    "c2.pooled.pard.en.permulti": "1.80",
    "c2.pooled.pard.ratio.permulti": "0.8",
    "c2.pooled.pard.ratio.permulti.ci": "[0.5, 1.3]",
    "c2.mi.k1.es.perword": "2.41",
    "c2.share.k1.es": "29.0",
    "c2.share.k1.en": "4.0",
    "c2.share.k4.es": "23.1",
    "c2.share.k4.en": "3.0",
    "arm.opw.wb.pooled.es.est": "-4.92",
    "arm.opw.wb.pooled.es.ci": "[-5.97, -3.92]",
    "arm.opw.wb.pooled.es.a": "3.91",
    "arm.opw.wb.pooled.es.b": "8.83",
    "arm.nap.wb.pooled.es.est": "-3.50",
    "arm.nap.wb.pooled.es.ci": "[-4.59, -2.44]",
    "arm.rp.wb.pooled.es.est": "-1.34",
    "arm.rp.wb.pooled.es.ci": "[-2.41, -0.24]",
    "arm.sb.wb.pooled.es.est": "-0.18",
    "arm.sb.wb.pooled.es.ci": "[-1.53, +1.18]",
    "arm.opw.score.mgsm.es.est": "+4.5",
    "arm.opw.score.mgsm.es.ci": "[-2.5, +11.5]",
    "arm.opw.score.ifeval.es.est": "-0.4",
    "arm.opw.score.ifeval.es.ci": "[-4.5, +3.5]",
    "arm.pairs.pooled": "663",
    "wb.mgsm.l2r.es": "0.06",
    "wb.flores.l2r.es": "0.34",
    "wb.ifeval.l2r.es": "0.22",
    "pvt.score.mgsm.es.est": "+11.5",
    "pvt.score.mgsm.es.ci": "[+3.5, +19.5]",
    "pvt.score.mgsm.en.est": "+10.5",
    "pvt.score.mgsm.en.ci": "[+5.0, +16.0]",
    "pvt.wb.mi.es.est": "-2.19",
    "pvt.wb.mi.es.ci": "[-2.52, -1.89]",
    "pvt.wb.mi.en.est": "-0.06",
    "score.mgsm.thr.es": "52.0",
    "score.mgsm.thr.en": "73.0",
    "score.mgsm.l2r.es": "64.5",
    "score.mgsm.pard.es": "63.5",
    "score.mgsm.l2r.en": "83.0",
    "score.mgsm.pard.en": "83.5",
    "sq.parconf.es": "-9.5",
    "sq.parconf.en": "-3.5",
    "sq.parconf.en.ci": "[-7.5, +0.0]",
    "sq.parfront.es": "-1.0",
    "sq.parfront.en": "+0.5",
    "sq.parfront.en.ci": "[+0.0, +1.5]",
    "sq.order.es": "+7.25",
    "sq.order.en": "+8.50",
    "sq.order.en.ci": "[+3.50, +13.50]",
    "sq.par.es": "-5.25",
    "sq.par.en": "-1.50",
    "sq.par.diff": "-3.75",
    "tpf.mgsm.pard.es": "1.76",
    "tpf.mgsm.pard.en": "2.25",
    "q1.mi.est": "+0.72",
    "q1.mi.ci": "[-0.87, +2.32]",
    "q1.flores.est": "+0.40",
    "q1.flores.ci": "[+0.29, +0.50]",
    "decomp.mgsm.gpard": "+16.5",
    "decomp.mgsm.gpard.ci": "[+8.0, +24.5]",
    "decomp.mgsm.i": "+1.5",
    "decomp.mgsm.i.ci": "[-2.0, +5.5]",
    "flores.pre.share.l2r.es": "15.9",
    "flores.gap.l2r.all.est": "+4.05",
    "flores.gap.l2r.nopre.est": "-0.32",
    "convdata.es": "0",
    "convdata.n": "1,600",
    "clock.en.b1": "2.23",
    "clock.en.b8": "1.22",
    "clock.en.b16": "1.00",
    "clock.es.b1": "1.51",
    "clock.es.b8": "1.01",
    "clock.es.b16": "0.69",
    "n.mgsm": "200",
    "n.flores": "962",
    "n.ifeval": "491",
    "n.ifeval.wb": "463",
    # B1: FLORES+ chrF++ change (points equal score.flores.k4 - score.flores.k1)
    "c1.flores.es": "-14.80",
    "c1.flores.en": "-8.31",
    "c1.flores.diff": "-6.49",
    "c1.flores.pairs": "962",
    # B2: published relative scores
    "rel.flores.k4.es": "0.675",
    "rel.flores.k4.es.ci": "[0.660, 0.691]",
    "rel.flores.k4.en": "0.843",
    "rel.mgsm.k4.es": "0.195",
    # B3: k = 8 and k = 2 descriptives
    "t37k8.pooled.est": "-0.53",
    "t37k8.pooled.ci": "[-1.00, -0.03]",
    "t37k8.pooled.pairs": "1,625",
    "wb.pooled.k8.es": "1.91",
    "wb.pooled.k8.en": "0.22",
    "rep.pooled.k2.es": "6.02",
    "loop.pooled.k2.es": "1.7",
    "loop.pooled.k8.es": "80.3",
    "loop.pooled.k8.en": "77.5",
    # B4: relative rises k4 / k1 and growth of the per-multi-token rate
    "rel.pooled.k4k1.es": "4.48",
    "rel.pooled.k4k1.en": "4.28",
    "rel.pooled.k4k1.ratio": "1.05",
    "rel.mgsm.k4k1.es": "10.82",
    "rel.flores.k4k1.es": "5.11",
    "rel.ifeval.k4k1.es": "4.02",
    "c2.pooled.growth.permulti.es": "5.63",
    "c2.pooled.growth.permulti.en": "5.70",
    # B5: Threshold in place of k = 4 in the table-37 contrast
    "t37thr.pooled.est": "+0.16",
    "t37thr.pooled.pairs": "1,625",
    "t37thr.mgsm.pairs": "200",
    # B6: breaks per 100 checked multi-token words
    "c2.pooled.k4.es.perchecked": "52.05",
    "c2.pooled.k4.en.perchecked": "36.76",
    "c2.pooled.k4.ratio.perchecked": "1.42",
    "c2.pooled.k4.es.nchecked": "46,026",
    "c2.pooled.k4.en.nchecked": "4,480",
    "c2.pooled.k2.ratio.perchecked": "1.72",
    "c2.pooled.k1.es.perchecked": "9.34",
    "c2.pooled.thr.ratio.perchecked": "1.32",
    "c2.checked.share.k4.es": "88.0",
    "c2.checked.share.k4.en": "55.5",
    # B8: truncation at the token cap
    "trunc.mgsm.k4.es.n": "93",
    "trunc.mgsm.k4.en.n": "26",
    "trunc.mgsm.k1.es.n": "14",
    "trunc.flores.k4.es.n": "287",
    "trunc.ifeval.k4.es.n": "390",
    "trunc.pooled.k4.es": "45.8",
    "trunc.pooled.k4.en": "30.0",
    "t37notrunc.pooled.est": "+7.47",
    "t37notrunc.pooled.pairs": "670",
    "c1.mgsm.diff.notrunc.pairs": "87",
    # B9: loop-free pairs
    "t37noloop.pooled.est": "+10.43",
    "t37noloop.pooled.pairs": "998",
    # B38: inputs of the registered decision rule
    "t37.pooled.se": "0.653",
    "t37.pooled.ci90.ci": "[+6.69, +8.84]",
    "c1.mgsm.diff.ci90.ci": "[-23.5, -5.5]",
    "c1.ifeval.diff.ci90.ci": "[-2.9, +7.7]",
}

# Bootstrap interval ends of the exploratory analyses: the outline's draft scripts drew every
# bootstrap from one shared rng stream, this module seeds each analysis afresh (seed 0), so the
# ends differ by Monte Carlo noise. Checked against the outline within a tolerance.
APPROX = {
    "c1.mgsm.diff": (-25.5, -4.0, 0.5),
    "c1.ifeval.diff": (-3.9, 8.6, 0.5),
    "c2.pooled.k4.es.permulti": (42.0, 49.7, 0.5),
    "c2.pooled.k4.en.permulti": (14.5, 27.2, 0.5),
    "c2.mi.k1.es.perword": (2.03, 2.81, 0.05),
    "sq.parconf.es": (-16.0, -3.5, 0.5),
    "sq.parfront.es": (-4.5, 2.5, 0.5),
    "sq.order.es": (1.0, 13.5, 0.5),
    "sq.par.es": (-9.0, -1.5, 0.5),
    "sq.par.en": (-3.5, 0.5, 0.5),
    "sq.par.diff": (-7.75, 0.5, 0.5),
}


@pytest.fixture(scope="module")
def reg():
    r = P.Registry(ROOT)
    N.register(r)
    return r


@pytest.mark.skipif(not HAS_DATA, reason="no results/cp1-main-mgsm/items.csv under the data root")
def test_register_hits_outline_targets(reg):
    wrong = {k: (reg.display(k), v) for k, v in EXACT.items() if reg.display(k) != v}
    assert not wrong, wrong
    for key, (lo, hi, tol) in APPROX.items():
        assert reg.value(f"{key}.lo") == pytest.approx(lo, abs=tol + 1e-9), key
        assert reg.value(f"{key}.hi") == pytest.approx(hi, abs=tol + 1e-9), key


@pytest.mark.skipif(not HAS_DATA, reason="no results/cp1-main-mgsm/items.csv under the data root")
def test_register_tags_and_kinds(reg):
    for key, e in reg.entries.items():
        if key.startswith(("sq.", "pvt.")):
            assert e.pending == "H2", key
        else:
            assert e.pending == "", key
        if e.kind == "computed" and key.startswith(("c1.", "c2.", "sq.", "llada.")):
            assert e.status == "exploratory", key
    # C2 per-word rates of the confidence decoders are checked against table 42
    assert reg.entries["c2.pooled.k4.es.perword"].published is not None


@pytest.mark.skipif(not HAS_DATA, reason="no results/cp1-main-mgsm/items.csv under the data root")
def test_new_keys_agree_with_published_cells_and_state_their_definitions(reg):
    # FLORES+ points are the published scores, recomputed from chrf_stats
    for lang in ("es", "en"):
        pub = reg.value(f"score.flores.k4.{lang}") - reg.value(f"score.flores.k1.{lang}")
        assert reg.value(f"c1.flores.{lang}") == pytest.approx(pub, abs=2e-4)
    assert reg.value("c1.flores.diff") == pytest.approx(
        reg.value("c1.flores.es") - reg.value("c1.flores.en"), abs=1e-9
    )
    # the k = 4 relative rise is the published rate over the published rate
    for lang in ("es", "en"):
        assert reg.value(f"rel.pooled.k4k1.{lang}") == pytest.approx(
            reg.value(f"wb.pooled.k4.{lang}") / reg.value(f"wb.pooled.k1.{lang}"), abs=1e-4
        )
    # Threshold's contrast is the rise of the published Threshold rates minus the rise of k = 1
    thr = (reg.value("wb.pooled.thr.es") - reg.value("wb.pooled.k1.es")) - (
        reg.value("wb.pooled.thr.en") - reg.value("wb.pooled.k1.en")
    )
    assert reg.value("t37thr.pooled.est") == pytest.approx(thr, abs=1e-4)
    # per checked word >= per multi-token word (the denominator only shrinks)
    for dec in ("k1", "k4", "thr", "l2r", "pard"):  # decoders that have a permulti rate
        for lang in ("es", "en"):
            assert (
                reg.value(f"c2.pooled.{dec}.{lang}.perchecked")
                >= reg.value(f"c2.pooled.{dec}.{lang}.permulti") - 1e-9
            ), (dec, lang)
    # subsets are subsets
    assert reg.value("t37notrunc.pooled.pairs") < reg.value("t37.pooled.pairs")
    assert reg.value("t37noloop.pooled.pairs") < reg.value("t37.pooled.pairs")
    # the old k = 1 share key is gone; the denominator note no longer calls the rate an upper bound
    assert "c2.share.es" not in reg.entries
    note = reg.entries["c2.pooled.k4.es.permulti"].note
    assert "not an upper bound" in note and "understates" in note
    # the c2 intervals use the 10,000 resamples Section 3 states
    src = reg.entries["c2.pooled.k4.ratio.perword.lo"].source
    assert "10,000 resamples" in src and "4,000" not in src
    # the label of the k = 8 row is text: it sits in the note
    assert "'no'" in reg.entries["t37k8.pooled.est"].note
    # sensitivities and the Threshold contrast are exploratory computed entries
    for key in ("t37thr.pooled.est", "t37notrunc.pooled.est", "t37noloop.pooled.est"):
        assert reg.entries[key].kind == "computed" and reg.entries[key].status == "exploratory"
