"""H4 analysis (`analysis/gap_h4.py`): table 37's contrast generalized to a language pair (L, en)
and a family of four languages with Holm, plus the word-mix decomposition. Synthetic rows only,
except the reproduction of table 37's MGSM row on checkpoint 1's items.csv (gitignored: skipped
when absent). The synthetic numbers are simulation results, not experiment results."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dllm_planners.analysis import gap_h4 as H
from dllm_planners.analysis import items as I
from dllm_planners.analysis import table37 as T

ROOT = Path(__file__).resolve().parents[2]
CP1_ITEMS = ROOT / "results" / "cp1-main-mgsm" / "items.csv"
MODEL = "nemotron-labs-diffusion-3b"
SETTING = {1: "k1-b32", 2: "k2-b32", 4: "k4-b32"}


def item_row(i, lang, k, wb, words, *, multi=0, dup=0, model=MODEL):
    row = dict.fromkeys(I.RESULTS_COLUMNS_V0)
    row.update(
        schema_version=I.RESULTS_SCHEMA_VERSION,
        experiment="gap-h4-test",
        run_id=f"gap-h4-test-{model}-{SETTING[k]}-s0",
        model=model,
        setting=SETTING[k],
        rate_kind="topk",
        count_rule="top-k",
        grouping_rule="co-reveal",
        k=k,
        seed=0,
        benchmark="mgsm",
        prompt_condition="mgsm11-cot-0shot",
        split="main",
        item_id=f"mgsm-{lang}-{i:04d}",
        pair=f"mgsm-{i:04d}",
        lang=lang,
        bw_tau=1.5,
        bw_scorer=T.ACCEPTED_BW_SCORER,
        bw_words=words,
        bw_multi=multi,
        bw_broken=wb + dup,
        bw_broken_multi=wb,
        bw_non_word=wb,
        bw_splice=0,
        bw_duplicate=dup,
        quality_primary=1.0,
        mgsm_final_correct=1.0,
    )
    return row


# extra rise at k = 4 over English's, in word breaks per 100 words
EXCESS = {"en": 0.0, "es": 6.0, "de": 0.0, "fr": 0.5, "ru": 3.0}


def synthetic(n=120, seed=3, langs=H.LANGS, ks=(1, 4)):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        for lang in langs:
            for k in ks:
                words = 100
                p = 0.01 + (0.01 + EXCESS[lang] / 100 if k == 4 else 0.0)
                wb = int(rng.binomial(words, p))
                rows.append(item_row(i, lang, k, wb, words, multi=20))
    return rows


# --- reproduction of table 37's MGSM row ------------------------------------------------------


@pytest.mark.skipif(not CP1_ITEMS.exists(), reason="results/cp1-main-mgsm/items.csv absent")
def test_es_reproduces_table37_mgsm_row():
    """Table 37 MGSM row (results/comparison-final/checkpoint-1/tables/table37.md): +6.26
    [+4.95, +7.73]. Tolerance: estimate within 0.005 (2 decimals), CI ends within 0.1 (the
    preregistration allows the draw to differ); and the generalized path must equal
    `table37.table37`'s MGSM row exactly (same draws, single MGSM stratum)."""
    rows = I.read_items_csv(CP1_ITEMS)
    model = "fast-dllm-v2-7b"
    prep = H.prepare(rows, model=model, k_low=1, k_high=4, tau=1.5, langs=("es", "en"))
    assert len(prep.pairs) == 200
    res = H.excess_rise(prep, "es")
    assert res.estimate == pytest.approx(6.26, abs=0.005)
    assert res.ci_low == pytest.approx(4.95, abs=0.1)
    assert res.ci_high == pytest.approx(7.73, abs=0.1)
    plain = [r for r in rows if T.is_plain_topk(r, model, (1, 4))]
    mgsm = next(
        r for r in T.table37(plain, model=model, k_low=1, k_high=4, tau=1.5) if r["scope"] == "mgsm"
    )
    assert (res.estimate, res.ci_low, res.ci_high) == (
        mgsm["estimate"],
        mgsm["ci95_low"],
        mgsm["ci95_high"],
    )


# --- selection --------------------------------------------------------------------------------


def test_prepare_selects_languages_settings_and_complete_problems():
    rows = synthetic(n=30, ks=(1, 2, 4))
    rows += [item_row(i, "sw", 4, 1, 100) for i in range(30)]  # language outside the five
    rows += [item_row(i, "sw", 1, 1, 100) for i in range(30)]
    rows = [r for r in rows if not (r["pair"] == "mgsm-0007" and r["lang"] == "ru" and r["k"] == 4)]
    prep = H.prepare(rows, model=MODEL)
    assert (prep.low, prep.high) == ("k1-b32", "k4-b32")
    assert {r["lang"] for r in prep.rows} == set(H.LANGS)
    assert {r["setting"] for r in prep.rows} == {"k1-b32", "k4-b32"}
    assert prep.dropped_pairs == ("mgsm-0007",) and len(prep.pairs) == 29
    assert all(r["pair"] != "mgsm-0007" for r in prep.rows)  # dropped in every language
    assert all(r["bw_word_break"] == r["bw_non_word"] for r in prep.rows)


def test_prepare_refuses_a_missing_cell():
    rows = [r for r in synthetic(n=25) if not (r["lang"] == "fr" and r["k"] == 1)]
    with pytest.raises(ValueError, match="no scored rows"):
        H.prepare(rows, model=MODEL)


def test_excess_rise_is_the_difference_of_rises_by_hand():
    rows = synthetic(n=40)
    prep = H.prepare(rows, model=MODEL)

    def rate(lang, k):
        sel = [r for r in rows if r["lang"] == lang and r["k"] == k]
        return 100 * sum(r["bw_non_word"] for r in sel) / sum(r["bw_words"] for r in sel)

    for lang in H.FAMILY:
        hand = (rate(lang, 4) - rate(lang, 1)) - (rate("en", 4) - rate("en", 1))
        res = H.excess_rise(prep, lang, n_resamples=300)
        assert res.estimate == pytest.approx(hand)
        assert H.rise(prep, lang, n_resamples=300).estimate == pytest.approx(
            rate(lang, 4) - rate(lang, 1)
        )


def test_contrasts_share_the_draws_across_languages():
    prep = H.prepare(synthetic(n=40), model=MODEL)
    a = H.excess_rise(prep, "es", keep_replicates=True, n_resamples=200)
    b = H.rise(prep, "es", keep_replicates=True, n_resamples=200)
    c = H.rise(prep, "en", keep_replicates=True, n_resamples=200)
    assert np.allclose(a.replicates, b.replicates - c.replicates)


# --- family and Holm --------------------------------------------------------------------------


def test_family_labels_with_holm_over_four_languages():
    prep = H.prepare(synthetic(n=150), model=MODEL)
    out = H.analyze(prep, n_resamples=2000)
    by = {c["lang"]: c for c in out["contrasts"]}
    assert set(by) == set(H.FAMILY)
    assert all(c["holm_m"] == 4 for c in by.values())
    assert all(c["p_holm"] >= c["p_value"] for c in by.values())
    assert by["es"]["label"] == "yes" and by["ru"]["label"] == "yes"
    assert by["de"]["label"] == "no"  # zero excess, tight CI inside +-1
    # Holm-adjusted p equals the step-down by hand
    ps = {k: c["p_value"] for k, c in by.items()}
    from dllm_planners.analysis.contrasts import holm

    assert {k: by[k]["p_holm"] for k in ps} == pytest.approx(holm(ps))
    assert out["spearman"]["delta_vs_multi_token_share"] is None  # m equal in every language


def test_holm_turns_a_marginal_yes_into_inconclusive():
    """Labels come from the Holm p (label_holm), not the raw CI: in a family of four the
    p-values are adjusted (here all four equal, so p_holm = 4p, capped at 1)."""
    from dllm_planners.analysis import contrasts as C

    res = C.bootstrap_contrast(
        [{"item": str(i), "cell": "a", "value": v} for i, v in enumerate([0.0] * 80 + [30.0] * 20)]
        + [{"item": str(i), "cell": "b", "value": 3.3} for i in range(100)],
        {"a": 1.0, "b": -1.0},
        C.mean_metric(),
        n_resamples=2000,
    )
    assert 0.0125 < res.p_value < 0.05  # yes alone, not after Holm over 4
    dec = H.label_family({x: res for x in H.FAMILY})
    assert dec["es"].holm_m == 4
    assert dec["es"].p_holm == pytest.approx(min(1.0, 4 * res.p_value))
    assert dec["es"].label.value == "yes"
    assert dec["es"].label_holm.value == "inconclusive"


def test_spearman_ranks():
    assert H.spearman([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) == pytest.approx(1.0)
    assert H.spearman([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == pytest.approx(-1.0)
    assert H.spearman([1, 2, 3], [1, 1, 2]) == pytest.approx(0.8660254, abs=1e-6)


# --- word mix ---------------------------------------------------------------------------------


def _counts(prep, spec):
    """spec[(setting, lang)] = [(words, breaks) per group], spread evenly over the problems."""
    n = len(prep.pairs)
    out = {}
    for key, groups in spec.items():
        arr = np.zeros((n, 3, 2))
        for g, (w, b) in enumerate(groups):
            arr[:, g, 0] = w
            arr[:, g, 1] = b
        out[key] = arr
    return out


def test_word_mix_parts_sum_to_c_and_composition_is_zero_with_equal_mix():
    prep = H.prepare(synthetic(n=30), model=MODEL)
    lo, hi = prep.low, prep.high
    same_mix = [(50, 0), (30, 1), (20, 2)]
    spec = {(s, x): same_mix for s in (lo, hi) for x in H.LANGS}
    spec[(hi, "es")] = [(50, 0), (30, 3), (20, 5)]  # same mix, higher group rates
    spec[(hi, "ru")] = [(20, 0), (30, 1), (50, 5)]  # more multi-token words, same rates
    groups, parts, _ = H.word_mix(_counts(prep, spec), prep, n_resamples=200)
    get = {(p["lang"], p["reference"], p["part"]): p["estimate"] for p in parts}
    for x in H.FAMILY:
        for ref in ("ref rates (en)", "lang rates"):
            c = get[(x, ref, "composition")] + get[(x, ref, "within")]
            assert c == pytest.approx(
                get[(x, "ref rates (en)", "composition")] + get[(x, "ref rates (en)", "within")]
            )
    assert get[("es", "ref rates (en)", "composition")] == pytest.approx(0.0)
    assert get[("es", "ref rates (en)", "within")] > 0
    assert get[("ru", "lang rates", "within")] == pytest.approx(0.0)
    assert get[("ru", "lang rates", "composition")] > 0
    # no share without a "yes" label
    assert not any(p["part"].startswith("share") for p in parts)
    g = next(r for r in groups if (r["setting"], r["lang"], r["group"]) == (hi, "es", "3+"))
    assert g["word_break_per_100"] == pytest.approx(25.0) and g["word_share"] == pytest.approx(0.2)


def test_word_mix_share_only_for_yes_and_counts_c_le_0_draws():
    prep = H.prepare(synthetic(n=30), model=MODEL)
    lo, hi = prep.low, prep.high
    mix = [(50, 0), (30, 1), (20, 2)]
    spec = {(s, x): mix for s in (lo, hi) for x in H.LANGS}
    spec[(hi, "es")] = [(20, 0), (30, 3), (50, 5)]
    labels = {"es": "yes", "de": "no", "fr": "inconclusive", "ru": "no"}
    _, parts, _ = H.word_mix(_counts(prep, spec), prep, labels=labels, n_resamples=200)
    shares = [p for p in parts if p["part"].startswith("share")]
    assert {p["lang"] for p in shares} == {"es"} and len(shares) == 2
    assert all(p["n_draws_c_le_0"] == 0 and p["n_draws_used"] == 200 for p in shares)
    de = [p for p in parts if p["lang"] == "de"]
    assert all(p["n_draws_c_le_0"] == 200 for p in de)  # C_de = 0 in every draw


def _word(sample_id, setting, lang, n_tokens, subtype=None, skip=None):
    broken = subtype is not None
    return {
        "kind": "word",
        "model": MODEL,
        "sample_id": sample_id,
        "setting": setting,
        "lang": lang,
        "skip": skip,
        "n_tokens": n_tokens,
        "multi_token": n_tokens > 1,
        "tau": 1.5,
        "by_tau": {
            "1.5": {"broken": broken, "subtype": subtype, "truncation": False, "foreign": False}
        },
    }


def test_group_counts_match_items_and_refuse_a_mismatch():
    rows = []
    for k in (1, 4):
        for lang in H.LANGS:
            rows.append(item_row(0, lang, k, 1 if k == 4 else 0, 3, multi=2))
    prep = H.prepare(rows, model=MODEL)
    words = []
    for k in (1, 4):
        s = SETTING[k]
        for lang in H.LANGS:
            sid = f"mgsm-{lang}-0000"
            words += [
                _word(sid, s, lang, 1),
                _word(sid, s, lang, 2),
                _word(sid, s, lang, 4, "splice" if k == 4 else None),
                _word(sid, s, lang, 1, skip="other_script"),  # excluded, never counted
            ]
    counts = H.group_counts(words, prep)
    assert counts[("k4-b32", "es")][0].tolist() == [[1, 0], [1, 0], [1, 1]]
    words.append(_word("mgsm-es-0000", "k1-b32", "es", 1))
    with pytest.raises(ValueError, match="word rows give"):
        H.group_counts(words, prep)
