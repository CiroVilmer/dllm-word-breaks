"""Tests of numbers_exp1b: unit tests on synthetic rows and files (hand-computed values) and an
integration test on the real data (skipped without the per-item files)."""

import csv
import json
import sys
from pathlib import Path

import numbers_exp1 as E
import numbers_exp1b as B
import numpy as np
import paperlib as P
import pytest

M = E.FDV2


def row(pair, bench, setting, lang, *, nw=0, sp=0, words=100, multi=10, q=None, **extra):
    r = {
        "experiment": "synthetic",
        "model": M,
        "benchmark": bench,
        "setting": setting,
        "lang": lang,
        "pair": pair,
        "bw_non_word": str(nw),
        "bw_splice": str(sp),
        "bw_words": str(words),
        "bw_multi": str(multi),
        "quality_primary": "" if q is None else str(q),
        "n_content": "10",
        "n_content_fwds": "5",
        "nfe_to_last_content": "4",
        "ifeval_has_language_instr": "",
    }
    r.update(extra)
    return r


def paired(cells, benches=("mgsm",), fields=None, rows=None):
    """Paired arrays of synthetic cells: tag -> (setting, es breaks, en breaks) on pairs p0..p1."""
    out = []
    for _tag, (setting, es, en) in cells.items():
        for lang, vals in (("es", es), ("en", en)):
            for i, v in enumerate(vals):
                out.append(row(f"p{i}", benches[0], setting, lang, nw=v, q=v % 2))
    idx = P.index_cells(out)
    return E.collect(
        idx,
        {t: (M, s[0]) for t, s in cells.items()},
        benches,
        fields or {**E.WB_FIELDS, "q": E.f_score},
    )


def point(stat, p):
    return float(stat(np.arange(p.n)))


# --------------------------------------------------------------------------- statistics


def test_contrast_stats_rates_and_differences():
    p = paired({"a": ("sa", [4, 0], [1, 1]), "b": ("sb", [2, 2], [0, 0])})
    st = B.contrast_stats(p, {"d": ("a", "b")})
    assert point(st["rate.a.es"], p) == pytest.approx(100 * 4 / 200)  # 4 breaks per 200 words
    assert point(st["rate.b.es"], p) == pytest.approx(100 * 4 / 200)
    assert point(st["d.es"], p) == pytest.approx(0.0)
    assert point(st["d.en"], p) == pytest.approx(100 * 2 / 200 - 0.0)
    res = E.bootstrap(st, p.n, n_resamples=200)
    assert res["d.en"][0] == pytest.approx(1.0)
    assert res["d.en"][1] <= 1.0 <= res["d.en"][2]


def test_score_contrast_stats_are_mean_differences_in_pp():
    p = paired({"a": ("sa", [1, 2, 3, 4], [1, 1, 1, 1]), "b": ("sb", [0, 0, 0, 0], [1, 1, 1, 1])})
    # q = breaks % 2: a es = [1, 0, 1, 0] -> 50 pp; b es = [0,0,0,0] -> 0; en both 1 -> 100
    st = B.score_contrast_stats(p, {"d": ("a", "b")})
    assert point(st["score.a.es"], p) == pytest.approx(50.0)
    assert point(st["d.es"], p) == pytest.approx(50.0)
    assert point(st["d.en"], p) == pytest.approx(0.0)


def synthetic_square_rows():
    """One benchmark, 2 pairs; per cell (es breaks, en breaks) and score q so every step is hand-checkable."""
    spec = {  # setting: (es nw per pair, en nw per pair, es q, en q)
        "k1-b16": ([1, 1], [0, 0], [1, 1], [1, 1]),
        "tau0.9-b16": ([2, 2], [0, 0], [0, 1], [1, 1]),
        "ptau1.0-b16": ([1, 1], [0, 0], [1, 1], [1, 1]),
        "ptau0.9-b16": ([4, 2], [1, 1], [1, 1], [0, 1]),
    }
    rows = []
    for setting, (es, en, qes, qen) in spec.items():
        for i in range(2):
            rows.append(row(f"p{i}", "mgsm", setting, "es", nw=es[i], q=qes[i]))
            rows.append(row(f"p{i}", "mgsm", setting, "en", nw=en[i], q=qen[i]))
    return rows


def test_square_wb_stats_steps_and_effects():
    idx = P.index_cells(synthetic_square_rows())
    cells = {d: E.DECODERS[d] for d in ("k1", "thr", "l2r", "pard")}
    p = E.collect(idx, cells, ("mgsm",), E.WB_FIELDS)
    st = B.square_wb_stats(p)
    # rates per 100 words (200 words per language and cell): es k1 1, thr 2, l2r 1, pard 3
    assert point(st["parconf.es"], p) == pytest.approx(2.0 - 1.0)  # thr - k1
    assert point(st["parfront.es"], p) == pytest.approx(3.0 - 1.0)  # pard - l2r
    assert point(st["par.es"], p) == pytest.approx(1.5)
    assert point(st["orderone.es"], p) == pytest.approx(0.0)  # l2r - k1
    assert point(st["ordermany.es"], p) == pytest.approx(1.0)  # pard - thr
    assert point(st["order.es"], p) == pytest.approx(0.5)
    # English: k1 0, thr 0, l2r 0, pard 1
    assert point(st["parfront.en"], p) == pytest.approx(1.0)
    assert point(st["par.diff"], p) == pytest.approx(1.5 - 0.5)
    assert point(st["order.diff"], p) == pytest.approx(0.5 - 0.5)


def test_interaction_is_parconf_minus_parfront_and_orderone_minus_ordermany():
    idx = P.index_cells(synthetic_square_rows())
    cells = {d: E.DECODERS[d] for d in ("k1", "thr", "l2r", "pard")}
    p = E.collect(idx, cells, ("mgsm",), {"q": E.f_score})
    inter = B.interaction_stats(p)
    sq = E.square_stats(p)
    # es scores in pp: k1 100, thr 50, l2r 100, pard 100 -> (50 - 100) - (100 - 100) = -50
    assert point(inter["es"], p) == pytest.approx(-50.0)
    for k in ("es", "en", "diff"):
        by_order = point(sq[f"orderone.{k}"], p) - point(sq[f"ordermany.{k}"], p)
        assert point(inter[k], p) == pytest.approx(by_order)
    # en: k1 100, thr 100, l2r 100, pard 50 -> (0) - (-50) = +50
    assert point(inter["en"], p) == pytest.approx(50.0)
    assert point(inter["diff"], p) == pytest.approx(-100.0)


# --------------------------------------------------------------------------- mechanism


def test_mechanism_groups_with_and_without_cocommit_bins():
    g = B.mechanism_groups({"1": (80.0, 8.0), "2": (15.0, 6.0), "3+": (5.0, 4.0)})
    assert g["total"] == 100 and g["breaks.all"] == 18
    assert g["cocommit.n"] == 20 and g["cocommit.share"] == pytest.approx(20.0)
    assert g["breaks.notco"] == 8 and g["breaks.notco.share"] == pytest.approx(100 * 8 / 18)
    assert g["breaks.co"] == 10
    assert g["rate.notco"] == pytest.approx(10.0)
    assert g["rate.co"] == pytest.approx(50.0)
    assert g["rate.all"] == pytest.approx(18.0)
    only1 = B.mechanism_groups({"1": (50.0, 5.0)})
    assert "cocommit.n" not in only1 and only1["breaks.notco.share"] == pytest.approx(100.0)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_register_b12_on_synthetic_mechanism_files(tmp_path):
    rows1, rows2 = [], []
    for cell, rel, setting, _ in B.MECH_CELLS:
        bins = {"k1": ["1"], "k4": ["1", "2", "3+"]}.get(cell, ["1", "2"])
        for lang in ("es", "en"):
            for k, b in enumerate(bins):
                r = {
                    "setting": setting,
                    "lang": lang,
                    "bin": b,
                    "n_multi_words": 100 * (k + 1),
                    "word_breaks": 10 * (k + 1),
                }
                (rows1 if rel == B.MECH1 else rows2).append(r)
    write_csv(tmp_path / B.MECH1, rows1)
    write_csv(tmp_path / B.MECH2, rows2)
    reg = P.Registry(tmp_path)
    B.register_b12(reg)
    # k2 es: bins 1 (100, 10) and 2 (200, 20)
    assert reg.value("mech.k2.es.total") == 300
    assert reg.value("mech.k2.es.cocommit.n") == 200
    assert reg.display("mech.k2.es.cocommit.share") == "66.7"
    assert reg.value("mech.k2.es.breaks.co") == 20
    assert reg.value("mech.k2.es.breaks.notco") == 10
    assert reg.display("mech.k2.es.breaks.notco.share") == "33.3"
    assert reg.display("mech.k2.es.rate.notco") == "10.0"
    # k4 has a 3+ bin; k1 has no co-committed keys
    assert reg.value("mech.k4.en.cocommit.n") == 500
    assert "mech.k1.es.cocommit.n" not in reg.entries
    assert reg.value("mech.k1.es.total") == 100
    # bin cells are published-cell entries
    assert reg.entries["mech.opw.es.b2.n"].kind == "cell"
    assert reg.entries["mech.k4.es.breaks.co"].kind == "derived"


# --------------------------------------------------------------------------- within-word order


def wrow(sample, fwds, *, subtype=None, skip=None, lang="es", multi=True, kind="word"):
    return json.dumps(
        {
            "kind": kind,
            "sample_id": sample,
            "lang": lang,
            "multi_token": multi,
            "skip": skip,
            "reveal_fwds": fwds,
            "subtype": subtype,
        }
    )


def test_word_order_counts_in_out_ties_breaks_skips_and_keep():
    lines = [
        wrow("s1", [3, 4]),  # in order
        wrow("s1", [5, 4], subtype="non_word"),  # out of order, break
        wrow("s1", [7, 7]),  # tie only: in order
        wrow("s1", [9, 10, 9], subtype="splice"),  # co-committed 1st and 3rd: 2nd later -> out
        wrow("s1", [4, 2], subtype="duplicate"),  # out, not a word break
        wrow("s1", [1, 2], skip="cut_by_length"),  # excluded skip
        wrow("s1", [1, 2], skip="proper_noun"),  # kept: proper nouns count as multi-token words
        wrow("s1", [1], multi=False),  # single piece
        wrow("s1", [2, 1], kind="sample"),  # not a word row
        wrow("s2", [2, 1], subtype="splice"),  # sample outside `keep`
        wrow("s3", [2, 1], lang="en", subtype="non_word"),
    ]
    c = B.word_order_counts(lines, keep={"s1", "s3"})
    assert (c[("es", "in", "n")], c[("es", "in", "breaks")]) == (3, 0)
    assert (c[("es", "out", "n")], c[("es", "out", "breaks")]) == (3, 2)
    assert (c[("en", "out", "n")], c[("en", "out", "breaks")]) == (1, 1)
    s = B.order_summary(c, "es")
    assert s["n"] == 6 and s["out"] == 3 and s["out.share"] == pytest.approx(50.0)
    assert (
        s["breaks"] == 2 and s["breaks.out"] == 2 and s["breaks.out.share"] == pytest.approx(100.0)
    )
    assert s["rate.in"] == pytest.approx(0.0)
    assert s["rate.out"] == pytest.approx(100 * 2 / 3)
    # no keep filter: s2 counts too; a path works as well as lines
    c2 = B.word_order_counts(lines)
    assert c2[("es", "out", "n")] == 4


def test_word_order_counts_reads_a_file(tmp_path):
    f = tmp_path / "w.jsonl"
    f.write_text(
        "\n".join([wrow("a", [1, 2]), wrow("a", [2, 1], subtype="splice")]), encoding="utf-8"
    )
    c = B.word_order_counts(f, {"a"})
    assert c[("es", "in", "n")] == 1 and c[("es", "out", "breaks")] == 1


# --------------------------------------------------------------------------- small computations


def test_flores_cut_counts_reads_the_flag_not_the_dropped_characters():
    cell = {
        "p1": {"flores_newline_cut": "true", "flores_newline_chars_dropped": "30"},
        "p2": {"flores_newline_cut": "false", "flores_newline_chars_dropped": "2"},
        "p3": {"flores_newline_cut": "False", "flores_newline_chars_dropped": "0"},
        "p4": {"flores_newline_cut": "True", "flores_newline_chars_dropped": "5"},
    }
    assert B.flores_cut_counts(cell) == (2, 4)


def test_cell_ratio_to_last_skips_items_without_a_last_content_forward():
    rows = [
        row("a", "mgsm", "s", "es", nfe_to_last_content="4", n_content="8"),
        row("b", "mgsm", "s", "es", nfe_to_last_content="", n_content="100"),
        row("c", "mgsm", "s", "es", nfe_to_last_content="0", n_content="100"),
        row("d", "mgsm", "s", "es", nfe_to_last_content="6", n_content="10"),
    ]
    idx = P.index_cells(rows)
    assert B.cell_ratio_to_last(idx, M, "s", ("mgsm",), "es") == pytest.approx(18 / 10)
    with pytest.raises(P.RegistryError):
        B.cell_ratio_to_last(
            P.index_cells([row("a", "mgsm", "s", "es", nfe_to_last_content="")]),
            M,
            "s",
            ("mgsm",),
            "es",
        )


def write_json(root: Path, rel: str, n_identical: int, n: int, nulls: int | None = None) -> None:
    nulls = n_identical if nulls is None else nulls
    d = {
        "n_items": n,
        "n_identical": n_identical,
        "share_identical": n_identical / n,
        "first_diff_token": {f"i{k}": (None if k < nulls else 5) for k in range(n)},
    }
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d), encoding="utf-8")


def test_register_b48_batch_identity(tmp_path):
    t = E.CP0T
    for rel, k, n in [
        (f"{t}/batch-effect-k1.json", 16, 100),
        (f"{t}/batch-effect-k4.json", 8, 100),
        (f"{t}/extra-ar-b1-vs-b16-es.json", 24, 48),
        (f"{t}/extra-ar-b1-vs-b16-en.json", 19, 48),
        (f"{t}/check-d-nocache-es.json", 8, 48),
        (f"{t}/check-d-nocache-en.json", 16, 48),
    ]:
        write_json(tmp_path, rel, k, n)
    reg = P.Registry(tmp_path)
    B.register_b48(reg)
    assert reg.display("batchid.k1.identical") == "16" and reg.display("batchid.k1.n") == "100"
    assert reg.display("batchid.k4.share") == "8.0"
    assert reg.display("batchid.qwen.es.identical") == "24"
    assert reg.display("batchid.qwen.en.share") == "39.6"
    assert reg.display("batchid.nocache.en.identical") == "16"
    # a file whose null count disagrees with n_identical is refused
    write_json(tmp_path, f"{t}/batch-effect-k1.json", 16, 100, nulls=15)
    with pytest.raises(P.RegistryError):
        B.register_b48(P.Registry(tmp_path))


def test_register_b47_is_spanish_over_english(tmp_path):
    reg = P.Registry(tmp_path)
    for scope in ("mgsm", "flores", "ifeval", "pooled"):
        for dec in ("k1", "k4", "thr"):
            reg.computed(f"fpw.{scope}.{dec}.es", 3.0, ".2f", source="t", files=[])
            reg.computed(f"fpw.{scope}.{dec}.en", 2.0, ".2f", source="t", files=[])
    B.register_b47(reg)
    assert reg.display("fpw.ratio.pooled.k4") == "1.50"
    assert reg.entries["fpw.ratio.mgsm.thr"].kind == "derived"


def test_register_b22_scales_and_picks_the_primary_reading(tmp_path):
    rows = []
    for setting in ("ptau1.0-b16", "ptau0.9-b16"):
        for lang in ("es", "en"):
            for reading, subset, lpr in (
                ("strip_math", "all", 0.97),
                ("strip_math", "same_lang", 0.5),
                ("lcb", "all", 0.7),
            ):
                rows.append(
                    {
                        "setting": setting,
                        "lang": lang,
                        "reading": reading,
                        "subset": subset,
                        "lpr": lpr,
                        "lpr_lo": lpr - 0.025,
                        "lpr_hi": lpr + 0.02,
                    }
                )
    write_csv(tmp_path / B.FID, rows)
    reg = P.Registry(tmp_path)
    B.register_b22(reg)
    assert reg.display("fid.mgsm.l2r.es") == "97.0"
    assert reg.display("fid.mgsm.pard.en.ci") == "[94.5, 99.0]"
    assert "fid.mgsm.qwen.es" not in reg.entries


# --------------------------------------------------------------------------- integration


def _data_root():
    try:
        return P.default_data_root()
    except Exception:  # noqa: BLE001
        return None


ROOT = _data_root()
HAS_DATA = ROOT is not None and (ROOT / "results" / "cp2-arms-mgsm" / "items.csv").exists()


@pytest.fixture(scope="module")
def regs():
    r = P.Registry(ROOT)
    E.register(r)
    before = set(r.entries)
    B.register(r)
    return r, before


# Displays that follow from the published files (and, for computed entries, from the points the
# reviewers also reached). Written before looking at the intervals.
EXACT = {
    "armsb.opw.wb.pooled.es.est": "-4.73",
    "armsb.opw.wb.pooled.es.ci": "[-5.98, -3.55]",
    "armsb.opw.score.mgsm.es.est": "+7.0",
    "armnap.opw.wb.pooled.es.est": "-1.42",
    "arm4.opw.wb.mi.es.est": "-7.17",
    "arm4.rp.wb.mi.es.est": "-2.75",
    "arm4rp.opw.wb.mi.es.est": "-4.42",
    "arm4.opw.score.mgsm.es.est": "+4.5",
    "arm4.opw.score.mgsm.es.ci": "[-1.5, +10.5]",
    "mech.opw.es.breaks.notco": "6,985",
    "mech.opw.es.breaks.all": "7,072",
    "mech.k2.es.cocommit.share": "42.6",
    "mech.k4.es.breaks.notco.share": "17.8",
    "wb.pooled.l2r.gapci": "[+0.09, +0.23]",
    "wb.pooled.pard.gapci": "[+0.27, +0.40]",
    "sq.wb.par.diff": "+0.17",
    "pvt.wb.pooled3.es.est": "-2.11",
    "sq.inter.es": "-8.5",
    "sq.inter.es.ci": "[-16.0, -1.0]",
    "q1wb.flores.est": "+0.47",
    "decomp.mgsm.share": "0.09",
    "flores.gap.l2r.tline.est": "-0.65",
    "q2.flores.tline.ci": "[+0.07, +0.41]",
    "fid.mgsm.l2r.es": "97.0",
    "flores.cut.l2r.es.n": "176",
    "flores.cut.l2r.en.n": "58",
    "tpfl.mgsm.arm.plain.es": "1.859",
    "tpfl.ifeval.arm.opw.es": "1.800",
    "dose.same.mgsm.es": "30.0",
    "batchid.k1.identical": "16",
    "batchid.nocache.en.identical": "16",
}


@pytest.mark.skipif(not HAS_DATA, reason="no results/cp2-arms-mgsm/items.csv under the data root")
def test_register_hits_known_displays(regs):
    reg, _ = regs
    wrong = {k: (reg.display(k), v) for k, v in EXACT.items() if reg.display(k) != v}
    assert not wrong, wrong


@pytest.mark.skipif(not HAS_DATA, reason="no results/cp2-arms-mgsm/items.csv under the data root")
def test_cell_entries_print_as_the_files_do(regs):
    """Every new cell entry equals an independent positional re-read of its CSV cell."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import check  # noqa: PLC0415

    reg, before = regs
    n = 0
    for key, e in reg.entries.items():
        if key in before or e.kind != "cell":
            continue
        raw = check.independent_cell(reg.root, e.files[0], e.where, e.column) * e.scale
        assert P.fmt_value(raw, e.fmt) == e.display, key
        n += 1
    assert n > 100


@pytest.mark.skipif(not HAS_DATA, reason="no results/cp2-arms-mgsm/items.csv under the data root")
def test_new_entries_are_tagged_and_consistent(regs):
    reg, before = regs
    new = [k for k in reg.entries if k not in before]
    assert len(new) > 700
    for key in new:
        e = reg.entries[key]
        if key.startswith(("sq.wb.", "sq.inter.", "pvt.wb.pooled3.")):
            assert "H2" in e.pending, key
        if e.kind == "computed" and not key.startswith("batchid."):
            assert e.status == "exploratory", key
    # interval ends bracket the point estimate
    for base in (
        "armnap.opw.wb.pooled.es",
        "arm4.opw.wb.mi.es",
        "wb.pooled.pard.vsqwen.es",
        "sq.wb.par.diff",
    ):
        est = reg.value(base + ".est") if base + ".est" in reg.entries else reg.value(base)
        assert reg.value(base + ".lo") <= est <= reg.value(base + ".hi"), base
    # the frontier gap interval brackets the difference of the registered Spanish and English rates
    for dec in ("l2r", "pard"):
        gap = reg.value(f"wb.pooled.{dec}.es") - reg.value(f"wb.pooled.{dec}.en")
        assert reg.value(f"wb.pooled.{dec}.gapci.lo") < gap < reg.value(f"wb.pooled.{dec}.gapci.hi")
    # the interaction is the difference of the registered square steps
    assert reg.value("sq.inter.es") == pytest.approx(
        reg.value("sq.parconf.es") - reg.value("sq.parfront.es"), abs=1e-9
    )
    # tokens per pass of the plain k = 2 arm equals the existing k = 2 entry (same definition)
    for lang in ("es", "en"):
        assert reg.value(f"tpf.mgsm.arm.plain.{lang}") == pytest.approx(
            reg.value(f"tpf.mgsm.k2.{lang}"), abs=1e-9
        )
    # the one-per-word breaks of the mechanism file are the arm's breaks (6,985 + 87 = 7,072)
    assert reg.value("mech.opw.es.breaks.all") == 7072
    assert (
        reg.value("order.opw.es.breaks") == 7072 if "order.opw.es.breaks" in reg.entries else True
    )
