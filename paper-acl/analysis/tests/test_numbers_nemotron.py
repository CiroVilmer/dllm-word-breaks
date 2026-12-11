"""Tests of numbers_nemotron: unit tests on synthetic rows, integration tests on the real data."""

import json

import numbers_nemotron as N
import numpy as np
import paperlib as P
import pytest

# --------------------------------------------------------------------------- unit tests


def test_table_dir_routes_es_en_to_checkpoint_1():
    assert N.table_dir("es") == N.CK1 and N.table_dir("en") == N.CK1
    assert all(N.table_dir(lang) == N.CK2 for lang in N.NEW_LANGS)
    assert len(N.LANGS) == 11 and len(N.NEW_LANGS) == 9


def test_dacc_summary_min_max_and_exclusion():
    est = {"a": -3.0, "b": 6.0, "c": 0.5, "d": -2.0}
    lo = {"a": -10.0, "b": 1.0, "c": -2.0, "d": -4.0}
    hi = {"a": 4.0, "b": 11.0, "c": 3.0, "d": -0.5}
    s = N.dacc_summary(est, lo, hi)
    assert (s["min"], s["min_lang"], s["max"], s["max_lang"]) == (-3.0, "a", 6.0, "b")
    assert s["excl"] == ["b", "d"]  # lo > 0 and hi < 0
    # an interval that touches zero does not exclude it
    assert N.dacc_summary({"x": 1.0}, {"x": 0.0}, {"x": 2.0})["excl"] == []
    with pytest.raises(P.RegistryError):
        N.dacc_summary({}, {}, {})


def test_nfe_ratio():
    assert N.nfe_ratio(108.0, 240.0) == pytest.approx(0.45)
    with pytest.raises(P.RegistryError):
        N.nfe_ratio(1.0, 0.0)


def test_subset_correlations_by_hand():
    # x = 1..4, y = 1,3,2,4: deviations (-1.5,-.5,.5,1.5) and (-1.5,.5,-.5,1.5),
    # cross sum 4, squares 5 and 5 -> r = 0.8; on the first three points y = 1,3,2 -> r = 0.5
    x = {"a": 1, "b": 2, "c": 3, "d": 4}
    y = {"a": 1, "b": 3, "c": 2, "d": 4}
    out = N.subset_correlations(x, y, {"all": "abcd", "three": "abc"})
    assert out["all"] == (pytest.approx(0.8), 4)
    assert out["three"] == (pytest.approx(0.5), 3)


def test_correlation_subsets_are_the_documented_ones():
    assert N.CORR_SUBSETS["all"] == N.LANGS
    assert set(N.LANGS) - set(N.CORR_SUBSETS["ten"]) == {"te"}
    assert set(N.CORR_SUBSETS) == {"all", "ten"}  # the data-picked 8-language subset is gone


def test_aligned_and_column():
    cells = {
        "x": {"p1": {"v": "1"}, "p2": {"v": "0"}, "p3": {"v": "1"}},
        "y": {"p2": {"v": "1"}, "p3": {"v": ""}},
    }
    pairs = N.aligned(cells)
    assert pairs == ["p2", "p3"]
    assert N.column(cells["x"], pairs, "v").tolist() == [0.0, 1.0]
    with pytest.raises(P.RegistryError):
        N.column(cells["y"], pairs, "v")
    with pytest.raises(P.RegistryError):
        N.aligned({"x": {"p1": {}}, "y": {"p2": {}}})


def test_gap_and_difference_of_gaps():
    es = np.array([1, 0, 1, 1])
    en = np.array([1, 1, 1, 1])
    all_ = np.arange(4)
    assert N.gap_stat(es, en)(all_) == pytest.approx(25.0)  # 100 * (1 - 0.75)
    ref_es = np.array([1, 0, 1, 0])
    ref_en = np.array([1, 1, 1, 1])
    # reference gap: 100 * (1 - 0.5) = 50 -> extra = 25 - 50 = -25
    assert N.extra_gap_stat(es, en, ref_es, ref_en)(all_) == pytest.approx(-25.0)
    # resample [0, 0, 1, 1]: model es .5, en 1 -> 50; reference es .5, en 1 -> 50; extra 0
    idx = np.array([0, 0, 1, 1])
    assert N.gap_stat(es, en)(idx) == pytest.approx(50.0)
    assert N.extra_gap_stat(es, en, ref_es, ref_en)(idx) == pytest.approx(0.0)
    # resample [2, 3]: model es 1, en 1 -> 0; reference es .5, en 1 -> 50; extra -50
    assert N.extra_gap_stat(es, en, ref_es, ref_en)(np.array([2, 3])) == pytest.approx(-50.0)


def test_pooled_rate_and_rise_difference():
    num = {
        ("k2", "es"): np.array([1, 0]),
        ("k4", "es"): np.array([3, 1]),
        ("k2", "en"): np.array([0, 0]),
        ("k4", "en"): np.array([1, 0]),
    }
    den = {k: np.array([10, 10]) for k in num}
    stats = N.rise_stats(num, den)
    all_ = np.arange(2)
    # es: 100*4/20 - 100*1/20 = 15; en: 100*1/20 - 0 = 5; difference 10
    assert stats["es"](all_) == pytest.approx(15.0)
    assert stats["en"](all_) == pytest.approx(5.0)
    assert stats["diff"](all_) == pytest.approx(10.0)
    # resample [0, 0]: es 30 - 10 = 20; en 10 - 0 = 10; difference 10
    idx = np.array([0, 0])
    assert (stats["es"](idx), stats["en"](idx), stats["diff"](idx)) == pytest.approx(
        (20.0, 10.0, 10.0)
    )
    # pooled, not a mean of per-item rates: words 10 and 30, breaks 1 and 0 -> 100 * 1 / 40
    assert N.pooled_rate(np.array([1, 0]), np.array([10, 30]))(all_) == pytest.approx(2.5)
    assert np.isnan(N.pooled_rate(np.array([1]), np.array([0]))(np.array([0])))


def test_final_correct_from_runs_uses_the_bench_scorer(tmp_path):
    rows = []
    for item, text, gold in (
        ("mgsm-es-0000", "Entonces la respuesta es 42.", "42"),
        ("mgsm-es-0001", "Son 7 manzanas.", "8"),
    ):
        d = tmp_path / "runs" / "r1" / "samples" / item
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps({"output_text": text}), encoding="utf-8")
        rows.append({"run_id": "r1", "item_id": item, "benchmark": "mgsm", "gold_answer": gold})
    out = N.final_correct_from_runs(tmp_path, rows)
    assert out == {("r1", "mgsm-es-0000"): 1.0, ("r1", "mgsm-es-0001"): 0.0}
    with pytest.raises(P.RegistryError):
        N.final_correct_from_runs(
            tmp_path, [{"run_id": "r1", "item_id": "nope", "benchmark": "mgsm", "gold_answer": "1"}]
        )


def test_mean_diff_and_signed_gap_stats():
    a, b = np.array([1, 1, 0, 0]), np.array([1, 0, 0, 0])
    all_, idx = np.arange(4), np.array([0, 1, 1, 1])
    assert N.mean_stat(a)(all_) == pytest.approx(50.0)
    assert N.diff_stat(a, b)(all_) == pytest.approx(25.0)
    assert N.diff_stat(a, b)(idx) == pytest.approx(75.0)  # 100 * (1 - 0.25)
    # signed gaps: (+1) PARD gap, (-1) L2R gap; english minus spanish
    es1, en1, es2, en2 = np.array([0, 0]), np.array([1, 1]), np.array([1, 0]), np.array([1, 1])
    stat = N.signed_gap_stat([(1, es1, en1), (-1, es2, en2)])
    assert stat(np.arange(2)) == pytest.approx(100.0 - 50.0 * 1)  # gaps 100 and 50
    # resample [0, 0]: first model es 0, en 1 -> 100; second es 1, en 1 -> 0; contrast +100
    assert stat(np.array([0, 0])) == pytest.approx(100.0)
    # an extra gap is the same contrast with a shared reference that cancels
    ref_es, ref_en = np.array([1, 1]), np.array([1, 0])
    two = N.signed_gap_stat([(1, es1, en1), (-1, ref_es, ref_en)])
    assert two(np.arange(2)) == pytest.approx(
        N.extra_gap_stat(es1, en1, ref_es, ref_en)(np.arange(2))
    )


def test_pooled_diff_stat_resamples_problem_ids_jointly():
    pard = np.array([[1, 1], [0, 0]])  # two languages, two problems
    ar = np.array([[0, 1], [0, 0]])
    stat = N.pooled_diff_stat(pard, ar)
    assert stat(np.arange(2)) == pytest.approx(25.0)  # 100 * (0.5 - 0.25)
    assert stat(np.array([0, 0])) == pytest.approx(50.0)  # pard [1, 0] mean .5, ar 0
    assert stat(np.array([1, 1])) == pytest.approx(0.0)  # both [1, 0]: .5 and .5


def test_widest_lower_bound_and_exclusion():
    lo = {"a": -3.0, "bn": -10.0, "c": -6.0}
    assert N.widest_lower_bound(lo) == ("bn", -10.0)
    assert N.widest_lower_bound(lo, exclude=["bn"]) == ("c", -6.0)
    with pytest.raises(P.RegistryError):
        N.widest_lower_bound(lo, exclude=list(lo))


def test_fisher_ci_by_hand():
    lo, hi = N.fisher_ci(0.5, 13)  # z = 0.5493, se = 1 / sqrt(10)
    assert (lo, hi) == pytest.approx((-0.07037, 0.82398), abs=1e-4)
    lo0, hi0 = N.fisher_ci(0.0, 11)
    assert lo0 == pytest.approx(-hi0)  # symmetric around zero
    with pytest.raises(P.RegistryError):
        N.fisher_ci(0.5, 3)


def test_average_ranks_and_spearman():
    assert N.average_ranks([10, 20, 20, 5]).tolist() == [2.0, 3.5, 3.5, 1.0]
    assert N.spearman([1, 2, 3, 4], [1, 4, 9, 16]) == pytest.approx(1.0)  # monotone, not linear
    assert N.spearman([1, 2, 3, 4], [9, 7, 5, 1]) == pytest.approx(-1.0)
    # y = ranks 1, 3, 2, 4 against x ranks 1..4: r of the ranks = 0.8 (see the Pearson test)
    assert N.spearman([5, 6, 7, 8], [0.1, 0.9, 0.5, 2.0]) == pytest.approx(0.8)


def test_disagreement_counts_both_directions():
    std = np.array([1, 1, 0, 0, 1])
    final = np.array([1, 0, 1, 0, 0])
    assert N.disagreement(std, final) == {"disagree": 3, "stdonly": 2, "finalonly": 1}
    assert N.disagreement(std, std)["disagree"] == 0


def test_split_mean_and_is_true():
    out = N.split_mean(np.array([1.0, 3.0, 5.0, 7.0]), np.array([True, True, False, False]))
    assert out == {"cut": (2.0, 2), "nocut": (6.0, 2)}
    empty = N.split_mean(np.array([1.0]), np.array([False]))
    assert np.isnan(empty["cut"][0]) and empty["cut"][1] == 0 and empty["nocut"] == (1.0, 1)
    assert N.is_true("true") and N.is_true("True") and not N.is_true("false") and not N.is_true("")


def test_same_problems_and_joint_arrays():
    def row(gold, v):
        return {"gold_answer": gold, "v": v}

    a = {"p1": row("18", "1"), "p2": row("7.0", "0")}
    b = {"p1": row("18.0", "1"), "p2": row("7", "1")}  # "18" and "18.0" are the same gold
    pairs, arr = N.joint_arrays({"a": a, "b": b}, "v")
    assert pairs == ["p1", "p2"] and arr["b"].tolist() == [1.0, 1.0]
    with pytest.raises(P.RegistryError):  # a different gold answer for the same pair id
        N.same_problems({"a": a, "c": {"p1": row("19", "1"), "p2": row("7", "1")}}, pairs)
    with pytest.raises(P.RegistryError):  # a cell with an extra problem
        N.same_problems({"a": a, "d": {**b, "p3": row("1", "1")}}, pairs)


def test_tpf_arrays_leave_out_items_without_content():
    cell = {
        "p1": {"n_content": "10", "nfe_to_last_content": "5"},
        "p2": {"n_content": "0", "nfe_to_last_content": ""},
        "p3": {"n_content": "6", "nfe_to_last_content": "6"},
    }
    num, den, skipped = N.tpf_arrays(cell)
    assert (num.tolist(), den.tolist(), skipped) == ([10.0, 6.0], [5.0, 6.0], 1)
    # pooled = 16 / 11, not the mean of 2.0 and 1.0
    stat = P.ratio_of_sums(num, den, scale=1.0)
    assert stat(np.arange(2)) == pytest.approx(16 / 11)


def _fertility_counts(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = N.FLORES_SENTENCES
    out = {}
    for tok in ("nemotron", "qwen2.5"):
        out[tok] = {}
        for lang in N.ES_EN:
            words = rng.integers(8, 40, n)
            out[tok][lang] = {
                "revision": "0123456789abcdef",
                "words": words.tolist(),
                "multi": (words // (3 if lang == "es" else 8)).tolist(),
            }
    return out


def _fertility_root(tmp_path, counts, tamper=0):
    (tmp_path / "datasets" / "gated").mkdir(parents=True)
    (tmp_path / N.FLORES_REFS).write_text("{}\n", encoding="utf-8")
    t35 = tmp_path / N.T35
    t35.parent.mkdir(parents=True)
    lines = ["tokenizer_id,lang,words,multi_token_words"]
    for lang in N.ES_EN:
        q = counts["qwen2.5"][lang]
        lines.append(f"qwen2.5,{lang},{sum(q['words'])},{sum(q['multi']) + tamper}")
    t35.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return P.Registry(tmp_path)


def test_register_fertility_counts_checks_the_method_and_registers(tmp_path):
    counts = _fertility_counts()
    reg = _fertility_root(tmp_path, counts)
    N.register_fertility_counts(reg, counts)
    nld = counts["nemotron"]
    for lang in N.ES_EN:
        expect = 100.0 * sum(nld[lang]["multi"]) / sum(nld[lang]["words"])
        assert reg.value(f"fert.nld.{lang}.multi") == pytest.approx(expect)
        lo, hi = reg.value(f"fert.nld.{lang}.multi.lo"), reg.value(f"fert.nld.{lang}.multi.hi")
        assert lo <= expect <= hi
    ratio = reg.value("fert.nld.es.multi") / reg.value("fert.nld.en.multi")
    assert reg.value("fert.nld.ratio.multi") == pytest.approx(ratio)
    # a Qwen count that differs from the published table 35 is a method error
    bad = _fertility_root(tmp_path / "bad", counts, tamper=1)
    with pytest.raises(P.RegistryError):
        N.register_fertility_counts(bad, counts)


def test_fertility_counts_skips_without_the_references(tmp_path):
    assert N.fertility_counts(P.Registry(tmp_path)) is None


def test_keys_markdown_lists_prefixed_keys(tmp_path):
    reg = P.Registry(tmp_path)
    reg.computed("nld.x", 1.234, ".2f", source="a|b", files=[], status="exploratory", pending="H4")
    reg.computed("other.y", 2.0, ".1f", source="s", files=[])
    md = N.keys_markdown(reg, ("nld.",))
    assert "| `nld.x` | 1.23 | computed, exploratory, pending H4 | a/b |" in md
    assert "other.y" not in md


# --------------------------------------------------------------------------- integration


def _data_root():
    try:
        return P.default_data_root()
    except Exception:  # noqa: BLE001
        return None


ROOT = _data_root()
HAS_DATA = ROOT is not None and (ROOT / "results" / "nemo-a-mgsm" / "items.csv").exists()


@pytest.fixture(scope="module")
def reg():
    r = P.Registry(ROOT)
    N.register(r)
    return r


@pytest.mark.skipif(not HAS_DATA, reason="no results/nemo-a-mgsm/items.csv under the data root")
def test_register_hits_the_outline_targets(reg):
    d = reg.display
    # 1. accuracy (checkpoint 1 RESULT.md, T1)
    assert (d("nld.acc.ar.es"), d("nld.acc.ar.es.ci"), d("nld.acc.k4.en")) == (
        "86.0",
        "[81.0, 90.5]",
        "80.0",
    )
    # 2. PARD - AR, 11 languages
    assert (d("nld.dacc.min"), d("nld.dacc.max"), d("nld.dacc.nexcl")) == ("-3.0", "+6.0", "1")
    assert (d("nld.dacc.ja.est"), d("nld.dacc.ja.ci")) == ("+6.0", "[+1.0, +11.0]")
    # 3. speed. ru is 2.0647 in T2 -> "2.06"; the outline's 2.07 double-rounds the RESULT.md 2.065
    tpf = {
        "en": "2.43",
        "es": "2.29",
        "de": "2.13",
        "fr": "2.14",
        "ru": "2.06",
        "zh": "2.06",
        "ja": "1.93",
        "bn": "1.51",
    }
    assert {k: d(f"nld.tpf.pard.{k}") for k in tpf} == tpf
    nfe = {("en", "ar"): "298", ("en", "pard"): "125", ("es", "ar"): "241", ("es", "pard"): "108"}
    nfe |= {("bn", "ar"): "304", ("bn", "pard"): "214"}
    assert {k: d(f"nld.nfe.{k[1]}.{k[0]}") for k in nfe} == nfe
    assert d("nld.nfe.ratio.en") == f"{124.885 / 298.35:.2f}"
    assert "nld.fpw.pard.ja" not in reg.entries and d("nld.fpw.pard.es") == "1.32"
    # 4. token cost
    assert (d("nld.cost.es"), d("qwen.cost.es"), d("nld.cost.en")) == ("1.16", "1.27", "1.00")
    # 5. correlations
    assert (d("nld.corr.all"), d("nld.corr.all.n")) == ("-0.66", "11")
    assert not [k for k in reg.entries if k.startswith("nld.corr.eight")]
    assert d("nld.corr.ten.n") == "10"
    # 6. truncation and Telugu
    assert (d("nld.cut.pard.sw"), d("nld.cut.ar.sw")) == ("55.0", "61.5")
    assert (d("nld.nfe.pard.te"), d("nld.acc.pard.te")) == ("38", "3.0")
    assert (d("nld.te.nowords.ar"), d("nld.te.nowords.pard")) == ("6", "3")
    # 7. word breaks and the rise
    assert (d("nld.wb.mgsm.k4.es"), d("nld.wb.mgsm.k4.es.ci")) == ("2.78", "[2.40, 3.19]")
    assert (d("nld.wb.mgsm.k4.en"), d("nld.wb.mgsm.k4.en.ci")) == ("0.49", "[0.37, 0.61]")
    for bench in ("mgsm", "flores"):
        rise_es = reg.value(f"nld.wb.{bench}.k4.es") - reg.value(f"nld.wb.{bench}.k2.es")
        assert reg.value(f"nld.rise.{bench}.es") == pytest.approx(rise_es)
        assert reg.entries[f"nld.rise.{bench}.diff"].pending == "H4"
        lo, hi = reg.value(f"nld.rise.{bench}.diff.lo"), reg.value(f"nld.rise.{bench}.diff.hi")
        assert lo <= reg.value(f"nld.rise.{bench}.diff") <= hi
    assert (d("nld.rise.mgsm.pairs"), d("nld.rise.flores.pairs")) == ("200", "962")
    # 8. single-extractor gap (plan section 5.1)
    acc = {
        "qwen": ("81.0", "89.5", "+8.5"),
        "fdl2r": ("67.0", "85.5", "+18.5"),
        "fdpard": ("65.0", "86.5", "+21.5"),
        "nldar": ("86.0", "90.5", "+4.5"),
        "nldpard": ("85.5", "89.5", "+4.0"),
    }
    assert {m: (d(f"gap.{m}.es"), d(f"gap.{m}.en"), d(f"gap.{m}.gap")) for m in acc} == acc
    assert (d("gap.fdl2r.extra"), d("gap.fdpard.extra"), d("gap.nldpard.extra")) == (
        "+10.0",
        "+13.0",
        "-0.5",
    )
    # every final-answer gap entry is pending H5; the standard-extractor ones are not
    for k, e in reg.entries.items():
        if k.startswith("gap."):
            assert e.pending == ("" if (".std" in k or k.endswith(".std")) else "H5"), k
    # 9. design constants
    assert [d(f"nld.design.{k}") for k in ("batch", "block", "tau", "maxnew", "items")] == [
        "32",
        "32",
        "0.9",
        "512",
        "200",
    ]


@pytest.mark.skipif(not HAS_DATA, reason="no results/nemo-a-mgsm/items.csv under the data root")
def test_cells_survive_the_independent_reader(reg):
    """The checker re-reads each cell with csv.reader; every Nemotron cell must pass it."""
    import check  # noqa: PLC0415

    for key, e in reg.entries.items():
        if e.kind == "cell":
            again = check.independent_cell(reg.root, e.files[0], e.where, e.column) * e.scale
            assert P.fmt_value(again, e.fmt) == e.display, key


@pytest.mark.skipif(not HAS_DATA, reason="no results/nemo-a-mgsm/items.csv under the data root")
def test_review_round_numbers(reg):
    d = reg.display
    # B18: standard-extractor gaps; the extra gaps equal the published decomposition (+15.0, +16.5)
    assert (d("gap.qwen.std.gap"), d("gap.qwen.std.gap.ci")) == ("3.5", "[-2.0, 9.5]")
    assert (d("gap.fdl2r.std.gap"), d("gap.fdpard.std.gap")) == ("18.5", "20.0")
    assert (d("gap.fdl2r.std.extra"), d("gap.fdl2r.std.extra.ci")) == ("+15.0", "[+6.5, +23.5]")
    assert (d("gap.fdpard.std.extra"), d("gap.fdpard.std.extra.ci")) == ("+16.5", "[+8.0, +24.5]")
    assert reg.entries["gap.fdpard.std.extra"].published["column"] == "g_pard"
    assert (d("gap.fdl2r.des.std"), d("gap.fdl2r.den.std")) == ("-11.0", "+4.0")
    assert (d("gap.fdl2r.des.final"), d("gap.fdl2r.den.final")) == ("-14.0", "-4.0")
    assert (d("gap.fdpard.des.std"), d("gap.fdpard.den.std")) == ("-12.0", "+4.5")
    assert (d("gap.fdpard.des.final"), d("gap.fdpard.den.final")) == ("-16.0", "-3.0")
    assert (d("gap.fdpard.i.final"), d("gap.fdpard.i.final.ci")) == ("+3.0", "[-1.0, +7.0]")
    assert d("gap.fdpard.i.std") == "+1.5"  # the published decomposition's interaction
    assert (d("gap.fdvsnld.l2r"), d("gap.fdvsnld.pard")) == ("+11.5", "+13.5")
    assert reg.value("gap.fdvsnld.pard") == pytest.approx(
        reg.value("gap.fdpard.extra") - reg.value("gap.nldpard.extra")
    )
    # B23: pooled PARD - AR over ten languages and the widest lower bound
    assert (d("nld.dacc.pooled10.est"), d("nld.dacc.pooled10.ci")) == ("+0.5", "[-1.2, +2.2]")
    assert reg.entries["nld.dacc.pooled10.est"].pending == "H5"
    assert (d("nld.dacc.lo.min"), d("nld.dacc.lo.min.nobn")) == ("-10.0", "-6.0")
    assert (
        "bn" in reg.entries["nld.dacc.lo.min"].note
        and "ru" in reg.entries["nld.dacc.lo.min.nobn"].note
    )
    # B24: correlation intervals (Fisher) and Spearman
    assert (d("nld.corr.all.ci"), d("nld.corr.ten.ci")) == ("[-0.90, -0.09]", "[-0.84, +0.26]")
    assert (d("nld.corr.all.spearman"), d("nld.corr.ten.spearman")) == ("-0.51", "-0.35")
    # B28: pooled tokens per pass
    pooled = {"es": "2.25", "en": "2.33", "sw": "2.35", "te": "1.33"}
    assert {k: d(f"nld.tpf.pooled.pard.{k}") for k in pooled} == pooled
    # B34: Swahili and Bengali by the length cap, Telugu and Bengali without an answer
    assert (d("nld.tpf.pard.sw.cut"), d("nld.tpf.pard.sw.cut.n")) == ("3.04", "110")
    assert (d("nld.tpf.pard.sw.nocut"), d("nld.tpf.pard.sw.nocut.n")) == ("1.88", "90")
    assert (d("nld.tpf.pard.bn.cut.n"), d("nld.tpf.pard.bn.nocut.n")) == ("46", "154")
    assert (d("nld.dup.pard.sw.cut"), d("nld.dup.pard.sw.nocut")) == ("13.0", "0.3")
    assert (d("nld.noans.ar.te"), d("nld.noans.pard.te"), d("nld.noans.pard.bn")) == (
        "109",
        "120",
        "12",
    )
    assert all(f"nld.cut.{dec}.{lang}" in reg.entries for dec in ("ar", "pard") for lang in N.LANGS)
    assert (d("nld.cut.ar.ja"), d("nld.cut.pard.ja")) == ("9.0", "6.0")
    # B35: extractor disagreement and Nemotron's standard-extractor accuracy
    assert (d("extr.disagree.mgsm.qwen.en"), d("extr.disagree.mgsm.qwen.es")) == ("27", "23")
    assert d("extr.disagree.mgsm.qwen.en.n") == "200"
    assert (d("nld.accstd.ar.es"), d("nld.accstd.ar.en")) == ("34.5", "9.0")
    assert (d("nld.accstd.pard.es"), d("nld.accstd.pard.en")) == ("29.5", "5.0")


@pytest.mark.skipif(not HAS_DATA, reason="no results/nemo-a-mgsm/items.csv under the data root")
def test_fertility_entries_when_the_tokenizer_is_cached(reg):
    if "fert.nld.es.multi" not in reg.entries:
        pytest.skip("no interpreter with transformers and the Nemotron tokenizer in the HF cache")
    assert (reg.display("fert.nld.es.multi"), reg.display("fert.nld.en.multi")) == ("20.0", "6.7")
    assert reg.display("fert.nld.ratio.multi") == "3.0"


def test_training_data_census_of_spanish():
    if ROOT is None or not (ROOT / N.CENSUS).exists():
        pytest.skip("no Nemotron-CC-v2 census under the data root")
    r = P.Registry(ROOT)
    N.register_training_data(r)
    d = r.display
    assert (d("nld.train.es.tokens"), d("nld.train.es.tokens.ci")) == ("43.3", "[42.1, 45.0]")
    assert (d("nld.train.es.share"), d("nld.train.es.docs"), d("nld.train.langs")) == (
        "7.7",
        "47.9",
        "15",
    )
