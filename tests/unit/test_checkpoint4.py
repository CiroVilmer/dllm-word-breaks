"""Checkpoint 4 analysis (`analysis/checkpoint4.py`, `scripts/checkpoint4.py`) on synthetic typed
items rows built here (no files from `results/`)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from dllm_planners.analysis import checkpoint4 as K
from dllm_planners.analysis import contrasts as C
from dllm_planners.analysis import items as I

N_PAIRS = 40
B = 300  # resamples in tests (the CLI default is 10,000)


def _chrf_stats(frac: float) -> list[int]:
    """24 chrF++ stats (hyp, ref, match per order) with `frac` of n-grams matched."""
    out = []
    for _ in range(8):
        out += [20, 20, int(round(20 * frac))]
    return out


def _row(exp, bench, setting, lang, i, *, score, breaks=0, words=50, lang_instr=False):
    row = dict.fromkeys(I.RESULTS_COLUMNS_V0)
    pair = f"{bench}-{i:04d}"
    row.update(
        schema_version=I.RESULTS_SCHEMA_VERSION,
        experiment=exp,
        model="qwen2.5-7b-instruct-ar" if setting == "ar-gen-b16" else "fast-dllm-v2-7b",
        setting=setting,
        benchmark=bench,
        prompt_condition=f"{bench}-main",
        item_id=f"{bench}-{lang}-{i:04d}",
        pair=pair,
        lang=lang,
        seed=0,
        truncated=False,
        n_generated=100,
        n_content=99,
        out_words=words,
        bw_scorer="broken_words@2",
        bw_tau=1.5,
        bw_words=words,
        bw_non_word=breaks,
        bw_splice=0,
    )
    if bench == "flores":
        row["chrf_stats"] = _chrf_stats(score)
    else:
        row["quality_primary"] = float(score)
    if bench == "ifeval":
        row["ifeval_has_language_instr"] = lang_instr
    return row


# Per role: (es score, en score, es breaks, en breaks) as functions of the pair index.
def _profile(role, bench):
    acc = bench != "flores"
    if role == K.L2R:
        return (lambda i: 1 if acc else 0.9), (lambda i: 1 if acc else 0.9), 0, 0
    if role in (K.PARD, K.PARD_REP):
        return (lambda i: i % 2 if acc else 0.6), (lambda i: 1 if acc else 0.85), 3, 1
    if role == K.QWEN:
        return (lambda i: 1 if acc else 0.9), (lambda i: 1 if acc else 0.9), 0, 0
    return (lambda i: i % 3 != 0 if acc else 0.8), (lambda i: 1 if acc else 0.85), 1, 1


def make_cells(sources, flagged=frozenset()):
    rows_by_exp: dict[str, list] = {}
    for (bench, role), (exp, setting) in sources.items():
        es, en, bes, ben = _profile(role, bench)
        for i in range(N_PAIRS):
            lang_instr = bench == "ifeval" and i in flagged
            for lang, f, br in (("es", es, bes), ("en", en, ben)):
                rows_by_exp.setdefault(exp, []).append(
                    _row(exp, bench, setting, lang, i, score=f(i), breaks=br, lang_instr=lang_instr)
                )
    return rows_by_exp


@pytest.fixture
def sources():
    return K.cell_sources("cp3")


@pytest.fixture
def cells(sources):
    cells, absent = K.select_cells(make_cells(sources), sources)
    assert absent == []
    return cells


CFG = K.Config(n_resamples=B, seed=0)


def _result(est, lo95, hi95, lo90, hi90, n=100, kind="accuracy"):
    return C.ContrastResult(
        metric="m",
        kind=kind,
        weights=(),
        estimate=est,
        cell_values={},
        ci_low=lo95,
        ci_high=hi95,
        eq_low=lo90,
        eq_high=hi90,
        se=1.0,
        p_value=0.01,
        n_items={"a": n},
        dropped={"a": ()},
        n_resamples=B,
        n_defined=B,
        seed=0,
        seeds="mean",
        paired=True,
        ci_level=0.95,
        equivalence_ci_level=0.90,
    )


# --- signs and weights -------------------------------------------------------------------------


def test_sign_conventions():
    assert K.q1_weights("score") == {(K.L2R, "es"): 1.0, (K.PARD, "es"): -1.0}
    assert K.q1_weights("wb") == {(K.PARD, "es"): 1.0, (K.L2R, "es"): -1.0}


def test_interaction_weights_and_decomposition_identity_on_weights():
    q2 = K.q2_weights("score")
    assert q2 == {
        (K.L2R, "es"): 1.0,
        (K.PARD, "es"): -1.0,
        (K.L2R, "en"): -1.0,
        (K.PARD, "en"): 1.0,
    }
    assert K.q2_weights("wb") == {k: -v for k, v in q2.items()}
    g = K.g_weights(K.PARD)
    assert g == {
        (K.PARD, "en"): 1.0,
        (K.PARD, "es"): -1.0,
        (K.QWEN, "en"): -1.0,
        (K.QWEN, "es"): 1.0,
    }
    assert C.subtract(K.g_weights(K.PARD), K.g_weights(K.L2R)) == q2


def test_known_effect_signs_end_to_end(cells):
    rows = K.q_contrasts(cells, CFG, kind="score")
    mgsm = {r["question"]: r for r in rows if r["scope"] == "mgsm"}
    # L2R es 100%, PARD es 50%; en both 100%: Q1 = +50 pp, Q2 = +50 pp
    assert mgsm["Q1"]["estimate"] == pytest.approx(50.0)
    assert mgsm["Q2"]["estimate"] == pytest.approx(50.0)
    assert mgsm["Q1"]["relevant"] is True and mgsm["Q1"]["category"] == K.RELEVANT
    flores = {r["question"]: r for r in rows if r["scope"] == "flores"}
    assert flores["Q1"]["estimate"] > 0 and flores["Q1"]["unit"] == "chrF++"
    wb = {(r["scope"], r["question"]): r for r in K.q_contrasts(cells, CFG, kind="wb")}
    # PARD 3 breaks / 50 words in es, L2R 0: +6 per 100 words; en +2, interaction +4
    assert wb[("mgsm", "Q1")]["estimate"] == pytest.approx(6.0)
    assert wb[("mgsm", "Q2")]["estimate"] == pytest.approx(4.0)
    assert wb[("mgsm", "Q1")]["relevant"] is None
    assert wb[("mgsm", "Q1")]["category"] == K.PRESENT
    pooled = [r for r in rows if r["scope"] == "mgsm+ifeval"]
    assert len(pooled) == 2 and pooled[0]["n_items"] == 2 * N_PAIRS


# --- labels ------------------------------------------------------------------------------------


def test_relevant_flag_at_the_edge_and_accuracy_scale():
    at = K.summarize(_result(3.0, 2.0, 4.0, 2.2, 3.8), K.ACCURACY)
    assert at["relevant"] is False and at["category"] == K.PRESENT
    above = K.summarize(_result(3.0, 2.0001, 4.0, 2.2, 3.8), K.ACCURACY)
    assert above["relevant"] is True and above["category"] == K.RELEVANT
    # delta is in pp (5), not the contrasts default 0.05 on the [0, 1] scale
    below = K.summarize(_result(0.0, -3.5, 3.5, -2.9, 2.9), K.ACCURACY)
    assert below["delta"] == 5.0 and below["category"] == K.BELOW
    assert below["label_effect_first"] == "no"
    chrf = K.summarize(_result(0.0, -1.2, 1.2, -1.0, 0.9, kind="chrf"), K.CHRF)
    assert chrf["category"] == K.INCONCLUSIVE  # open interval: -1.0 is not inside (-1, 1)
    rev = K.summarize(_result(-3.0, -5.0, -0.1, -4.5, -0.5), K.ACCURACY)
    assert rev["category"] == K.REVERSE and rev["relevant"] is False


def test_effect_first_and_no_first_both_printed():
    r = K.summarize(_result(1.0, 0.5, 1.5, 0.6, 1.4), K.ACCURACY)
    assert r["label_effect_first"] == "yes" and r["category"] == K.PRESENT
    assert r["label_no_first"] == "no (effect below δ)"


def test_word_breaks_have_no_relevance_and_small_delta():
    r = K.summarize(_result(0.1, -0.1, 0.2, -0.05, 0.2, kind="broken_per_100"), K.WORD_BREAKS)
    assert r["relevant"] is None and r["delta"] == 0.25 and r["category"] == K.BELOW


def test_too_few_items_is_inconclusive():
    r = K.summarize(_result(9.0, 5.0, 12.0, 6.0, 11.0, n=10), K.ACCURACY)
    assert r["category"] == K.INCONCLUSIVE and r["relevant"] is False
    assert "too few items" in r["label_reason"]


def test_p_relevant():
    assert K.p_above(np.array([3.0, 4.0, 1.0, np.nan]), 2.0) == pytest.approx(2 / 4)


def test_control_has_no_predicted_side():
    assert K.category(C.Label.REVERSE, None, predicted=False) == K.DIFFERS
    assert K.category(C.Label.NO, None, predicted=False) == K.BELOW


# --- IFEval exclusion --------------------------------------------------------------------------


def test_ifeval_exclusion_word_breaks_only(sources):
    cells, _ = K.select_cells(make_cells(sources, flagged={0, 1, 2}), sources)
    score = K.stat_rows(cells, ("ifeval",), (K.L2R, K.PARD), "score")
    wb = K.stat_rows(cells, ("ifeval",), (K.L2R, K.PARD), "wb")
    sens = K.stat_rows(cells, ("ifeval",), (K.L2R, K.PARD), "score", drop_language_instr=True)
    assert len({r["item"] for r in score.rows}) == N_PAIRS and score.excluded_pairs == ()
    assert len({r["item"] for r in wb.rows}) == N_PAIRS - 3
    assert wb.excluded_pairs == ("ifeval-0000", "ifeval-0001", "ifeval-0002")
    assert len({r["item"] for r in sens.rows}) == N_PAIRS - 3
    mgsm_wb = K.stat_rows(cells, ("mgsm",), (K.L2R, K.PARD), "wb")
    assert mgsm_wb.excluded_pairs == ()
    sens_rows = K.q_contrasts(cells, CFG, kind="score", sensitivity=True)
    assert {r["scope"] for r in sens_rows} == {"ifeval", "mgsm+ifeval"}
    assert all(r["n_excluded_pairs"] == 3 for r in sens_rows)


# --- decomposition -----------------------------------------------------------------------------


def test_decomposition_identity(cells):
    rows = {r["scope"]: r for r in K.decomposition(cells, CFG)}
    assert set(rows) == {"mgsm", "flores", "ifeval", "mgsm+ifeval"}
    for r in rows.values():
        assert r["identity_ok"]
        assert r["g_pard"] == pytest.approx(r["interaction"] + r["g_l2r"])
    m = rows["mgsm"]
    # PARD en - es = 50 pp, L2R and Qwen 0: G(PARD) = I = 50, G(L2R) = 0, share 1
    assert m["g_pard"] == pytest.approx(50.0) and m["g_l2r"] == pytest.approx(0.0)
    assert m["share"] == pytest.approx(1.0)


def test_share_interval_nan_safe():
    share, lo, hi, n = K.share_interval(1.0, 0.0, [1.0, 2.0], [0.0, 0.0])
    assert math.isnan(share) and lo is None and hi is None and n == 0
    share, lo, hi, n = K.share_interval(1.0, 2.0, [1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 0.0, 4.0])
    assert share == 0.5 and n == 3 and 0.25 <= lo <= hi <= 0.5


# --- readings (§6) ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("q1", "q2", "row"),
    [
        (K.RELEVANT, K.PRESENT, 1),
        (K.RELEVANT, K.RELEVANT, 1),
        (K.RELEVANT, K.BELOW, 2),
        (K.PRESENT, K.RELEVANT, 3),
        (K.PRESENT, K.PRESENT, 3),
        (K.PRESENT, K.BELOW, 3),
        (K.BELOW, K.BELOW, 4),
        (K.BELOW, K.PRESENT, 5),
        (K.PRESENT, K.INCONCLUSIVE, 5),
        (K.RELEVANT, K.REVERSE, 5),
        (K.REVERSE, K.BELOW, 5),
        (None, None, 5),
    ],
)
def test_flores_reading_rows(q1, q2, row):
    d = K.flores_reading(q1, q2)
    assert d["row"] == row and (d["says"], d["does_not_say"]) == K.FLORES_ROWS[row]
    assert d["word_break_row"] is False
    # no row assigns a direction (§6): the team decides
    assert d["direction"] == K.TEAM_DECISION


def test_present_without_relevant_is_not_the_relevant_row():
    assert (
        K.flores_reading(K.PRESENT, K.PRESENT)["row"]
        != K.flores_reading(K.RELEVANT, K.PRESENT)["row"]
    )
    assert "2 to 3 accuracy points" in K.FLORES_ROWS[3][1]
    assert "model" in K.FLORES_ROWS[4][1]


def test_flores_reading_word_break_row():
    assert K.flores_reading(K.BELOW, K.BELOW, K.PRESENT)["word_break_row"] is True
    assert K.flores_reading(K.BELOW, K.BELOW, K.BELOW)["word_break_row"] is False


@pytest.mark.parametrize(
    ("lo", "hi", "expected"),
    [
        (2.5, 6.0, K.AT_LEAST),
        (0.5, 4.0, K.ABOVE_ZERO_OPEN),
        (0.2, 1.5, K.ABOVE_ZERO_BELOW),
        (-1.0, 1.5, K.BELOW_THRESHOLD),
        (-1.0, 4.0, K.CANNOT_TELL),
        (-4.0, -0.5, K.BELOW_ZERO),
    ],
)
def test_threshold_reading(lo, hi, expected):
    assert K.threshold_reading(lo, hi, 2.0, "pp") == expected.format(t="2 pp")


def test_threshold_reading_absent_without_threshold_or_ci():
    assert K.threshold_reading(0.1, 0.2, None, "pp") is None
    assert K.threshold_reading(None, None, 2.0, "pp") is None
    # an accuracy contrast inside ±5 pp is "below δ" and still cannot rule out 2 pp
    s = K.summarize(_result(2.5, -0.5, 4.9, 0.0, 4.5), K.ACCURACY)
    assert s["category"] == K.BELOW
    assert s["threshold_reading"] == K.CANNOT_TELL.format(t="2 pp")
    # word breaks have no threshold
    assert (
        K.summarize(_result(0.1, 0.05, 0.2, 0.06, 0.19), K.WORD_BREAKS)["threshold_reading"] is None
    )


def test_dose(cells):
    for (_, role), rows in cells.items():
        for r in rows:
            r["n_content_fwds"] = 99 if role == K.L2R else 33
    by = {(r["benchmark"], r["lang"]): r for r in K.dose(cells)}
    assert set(by) == {(b, lang) for b in K.BENCHMARKS for lang in K.LANGS}
    d = by[("flores", "es")]
    assert d["n_pairs"] == N_PAIRS
    assert d["tokens_per_forward_l2r"] == pytest.approx(1.0)
    assert d["tokens_per_forward_pard"] == pytest.approx(3.0)
    assert d["share_same_output_proxy"] == 0.0  # 0.9 vs 0.6 of n-grams matched
    # MGSM es: PARD is right on the odd pairs, L2R on all of them
    assert by[("mgsm", "es")]["share_same_output_proxy"] == pytest.approx(0.5)
    assert by[("mgsm", "en")]["share_same_output_proxy"] == 1.0


def test_dose_without_forward_counts(cells):
    assert all(r["tokens_per_forward_pard"] is None for r in K.dose(cells))


def test_logodds_sensitivity(cells):
    # degenerate cells (accuracy 1) have no log-odds
    by = {r["scope"]: r for r in K.logodds_sensitivity(cells, CFG)}
    assert set(by) == set(K.ACCURACY_BENCHMARKS)
    assert math.isnan(by["mgsm"]["log_odds"]) and by["mgsm"]["same_sign"] is None
    acc = {
        (K.L2R, "es"): lambda i: i % 4 != 0,  # 0.75
        (K.PARD, "es"): lambda i: i % 2,  # 0.50
        (K.L2R, "en"): lambda i: i % 5 != 0,  # 0.80
        (K.PARD, "en"): lambda i: i % 4 != 0,  # 0.75
    }
    for role in (K.L2R, K.PARD):
        for r in cells[("mgsm", role)]:
            i = int(r["pair"].rsplit("-", 1)[1])
            r["quality_primary"] = float(acc[(role, r["lang"])](i))
    row = {r["scope"]: r for r in K.logodds_sensitivity(cells, CFG)}["mgsm"]
    expected = (math.log(3) - 0.0) - (math.log(4) - math.log(3))
    assert row["log_odds"] == pytest.approx(expected)
    assert row["additive_pp"] == pytest.approx(20.0)
    assert row["same_sign"] is True
    assert row["ci95_low"] < row["log_odds"] < row["ci95_high"]


def test_truncation_sensitivity(cells):
    for r in cells[("flores", K.PARD)]:
        if r["lang"] == "es" and int(r["pair"].rsplit("-", 1)[1]) < 10:
            r["truncated"] = True
    rows = K.truncation_sensitivity(cells, CFG)
    flores = [r for r in rows if r["scope"] == "flores"]
    assert [r["question"] for r in flores] == ["Q1", "Q2"]
    assert all(r["n_items"] == N_PAIRS - 10 and r["n_excluded_pairs"] == 10 for r in flores)
    assert all(r["table"] == "truncation_sensitivity" for r in rows)
    mgsm = [r for r in rows if r["scope"] == "mgsm"]
    assert all(r["n_items"] == N_PAIRS and r["n_excluded_pairs"] == 0 for r in mgsm)


# --- cells -------------------------------------------------------------------------------------


def test_pard_ifeval_switch():
    assert K.cell_sources("cp3")[("ifeval", K.PARD)] == ("cp3-dllm-ifeval", "ptau0.9-b16")
    assert K.cell_sources("cp4")[("ifeval", K.PARD)] == ("cp4-dllm-ifeval", "ptau0.9-b16")
    for p in ("cp3", "cp4"):
        s = K.cell_sources(p)
        assert s[("mgsm", K.PARD)] == ("cp3-dllm-mgsm", "ptau0.9-b16")
        assert s[("mgsm", K.PARD_REP)] == ("cp4-dllm-mgsm", "ptau0.9-b16")
        assert s[("flores", K.PARD)] == ("cp4-dllm-flores", "ptau0.9-b16")
        assert s[("flores", K.L2R)] == ("cp4-dllm-flores", "ptau1.0-b16")
    with pytest.raises(ValueError):
        K.cell_sources("cp2")


def test_missing_cells(sources):
    rows = make_cells(sources)
    rows["cp3-ar-flores"] = None
    with pytest.raises(K.MissingCellError, match="cp3-ar-flores"):
        K.select_cells(rows, sources)
    rows = make_cells(sources)
    rows["cp4-dllm-mgsm"] = [r for r in rows["cp4-dllm-mgsm"] if r["setting"] != "ptau1.0-b16"]
    with pytest.raises(K.MissingCellError, match="cp4-dllm-mgsm.*ptau1.0-b16"):
        K.select_cells(rows, sources)
    rows = make_cells(sources)
    rows["cp1-main-ifeval"] = [r for r in rows["cp1-main-ifeval"] if r["lang"] == "es"]
    with pytest.raises(K.MissingCellError, match="lacks lang"):
        K.select_cells(rows, sources)
    cells, absent = K.select_cells(rows, sources, allow_missing=True)
    assert {(a["benchmark"], a["role"]) for a in absent} == {("ifeval", K.K1), ("ifeval", K.TAU)}
    assert ("ifeval", K.K1) not in cells


def test_wrong_tau_raises(sources):
    rows = make_cells(sources)
    rows["cp3-dllm-mgsm"][0]["bw_tau"] = 2.0
    with pytest.raises(ValueError, match="Zipf tau"):
        K.select_cells(rows, sources)


# --- CLI ---------------------------------------------------------------------------------------


def _cli():
    path = Path(__file__).resolve().parents[2] / "scripts" / "checkpoint4.py"
    spec = importlib.util.spec_from_file_location("checkpoint4_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(results, rows_by_exp):
    for exp, rows in rows_by_exp.items():
        I.write_items_csv(results / exp / I.ITEMS_NAME, rows)


def test_cli_end_to_end(tmp_path, capsys):
    results, out = tmp_path / "results", tmp_path / "out"
    # both PARD IFEval cells exist; cp4's differs, so the switch changes the IFEval Q1
    rows = make_cells(K.cell_sources("cp3"))
    rows4 = make_cells(K.cell_sources("cp4"))
    for r in rows4["cp4-dllm-ifeval"]:
        if r["setting"] == "ptau0.9-b16" and r["lang"] == "es":
            r["quality_primary"] = 1.0
    rows["cp4-dllm-ifeval"] = rows4["cp4-dllm-ifeval"]
    _write(results, rows)
    cli = _cli()
    args = ["--results-dir", str(results), "--n-resamples", str(B)]
    assert cli.main([*args, "--out-dir", str(out / "a"), "--pard-ifeval", "cp3"]) == 0
    assert cli.main([*args, "--out-dir", str(out / "b"), "--pard-ifeval", "cp4"]) == 0
    names = {p.name for p in (out / "a").iterdir()}
    for t in (
        "scores",
        "word_breaks",
        "ifeval_sensitivity",
        "negative_control",
        "decomposition",
        "flores_reading",
        "dose",
        "logodds_sensitivity",
        "truncation_sensitivity",
        "square",
        "lengths",
    ):
        assert f"{t}.csv" in names and f"{t}.md" in names
        md = (out / "a" / f"{t}.md").read_text(encoding="utf-8")
        assert "Not reviewed by a human." in md and "Sources:" in md and "Rule:" in md
    for t in ("word_breaks", "square", "negative_control", "flores_reading"):
        assert "metric unvalidated" in (out / "a" / f"{t}.md").read_text(encoding="utf-8")
    assert "batch_agreement.py" in (out / "a" / "lengths.md").read_text(encoding="utf-8")
    a = (out / "a" / "scores.md").read_text(encoding="utf-8")
    b = (out / "b" / "scores.md").read_text(encoding="utf-8")
    assert "cp3-dllm-ifeval" in a and "cp4-dllm-ifeval/items.csv" in b
    a_if = [ln for ln in a.splitlines() if ln.startswith("| ifeval | Q1")][0]
    b_if = [ln for ln in b.splitlines() if ln.startswith("| ifeval | Q1")][0]
    assert "+50.00" in a_if and "+0.00" in b_if
    assert "Against threshold" in a
    reading = (out / "a" / "flores_reading.md").read_text(encoding="utf-8")
    assert "It does not say" in reading and K.TEAM_DECISION in reading
    printed = capsys.readouterr().out
    assert "FLORES+ reading, row" in printed and K.TEAM_DECISION in printed


def test_cli_missing_file(tmp_path, capsys):
    results = tmp_path / "results"
    rows = make_cells(K.cell_sources("cp3"))
    del rows["cp4-dllm-flores"]
    _write(results, rows)
    cli = _cli()
    args = ["--results-dir", str(results), "--n-resamples", str(B), "--pard-ifeval", "cp3"]
    assert cli.main([*args, "--out-dir", str(tmp_path / "o1")]) == 2
    assert "cp4-dllm-flores" in capsys.readouterr().err
    assert cli.main([*args, "--out-dir", str(tmp_path / "o2"), "--allow-missing"]) == 0
    md = (tmp_path / "o2" / "flores_reading.md").read_text(encoding="utf-8")
    assert "Absent cells" in md and "flores/l2r" in md and "Row 5" in md
    with pytest.raises(SystemExit):
        cli.main(["--results-dir", str(results)])  # --pard-ifeval is required
