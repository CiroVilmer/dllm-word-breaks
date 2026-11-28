"""Nemotron report tables and figures on a small synthetic items.csv (no GPU, no real runs)."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import pytest

from dllm_planners.analysis import nemotron as N
from dllm_planners.analysis.items import _COLUMNS  # noqa: PLC2701 (column list of the contract)

PAIRS = [f"mgsm-{i:04d}" for i in range(12)]
# (model key, rate_kind, k, tau, paradigm)
DECODERS = [
    ("nemotron-labs-diffusion-3b", "autoregressive", None, None, "autoregressive"),
    ("nemotron-labs-diffusion-3b", "threshold-prefix", None, 0.9, "diffusion"),
    ("fast-dllm-v2-7b", "threshold-prefix", None, 0.9, "diffusion"),
    ("qwen2.5-7b-instruct-ar", "autoregressive", None, None, "autoregressive"),
]
LANGS = ("es", "en")


def _row(model, kind, k, tau, paradigm, lang, bench, pair, rng):
    base = {name: None for name, _ in _COLUMNS}
    quality = 1.0 if rng.random() < (0.8 if lang == "en" else 0.6) else 0.0
    chrf = []
    for _ in range(8):
        hyp = rng.randint(50, 100)
        chrf += [hyp, 100, rng.randint(20, hyp)]
    base.update(
        schema_version="items/0",
        experiment="synthetic",
        spec_sha="x",
        cell_id=f"{model}-{kind}-{tau}",
        run_id=f"{model}-{kind}-{tau}-{lang}",
        model=model,
        paradigm=paradigm,
        rate_kind=kind,
        k=k,
        tau=tau,
        seed=0,
        benchmark=bench,
        item_id=f"{pair}-{lang}",
        pair=pair,
        lang=lang,
        stopped_by="stop",
        truncated=rng.random() < 0.1,
        quality_primary=quality if bench == "mgsm" else None,
        chrf_stats=chrf if bench == "flores" else None,
        bw_non_word=rng.randint(0, 2),
        bw_splice=rng.randint(0, 1),
        bw_words=rng.randint(30, 60),
        n_content=40,
        nfe_to_last_content=rng.randint(10, 40),
        tpf_content=rng.uniform(1.0, 4.0),
        nfe_gen_per_word=rng.uniform(0.3, 1.0),
        nfe_total=rng.randint(10, 60),
    )
    # the final-answer extractor reads more answers than flexible-extract (drawn last, so the other
    # columns keep their values)
    if bench == "mgsm":
        base["mgsm_final_correct"] = 1.0 if rng.random() < (0.9 if lang == "en" else 0.7) else 0.0
    return base


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    rng = random.Random(0)
    raw = [
        _row(*dec, lang, bench, pair, rng)
        for dec in DECODERS
        for lang in LANGS
        for bench in ("mgsm", "flores")
        for pair in PAIRS
    ]
    return raw


def test_t1_one_row_per_cell_with_ci(rows):
    t1 = N.t1_scores(rows, n_resamples=200)
    keys = {(r["benchmark"], r["model"], r["decoder"], r["lang"]) for r in t1}
    assert len(t1) == len(keys) == 2 * 4 * 2  # benchmarks x cells x langs
    for r in t1:
        assert r["ci_lo"] <= r["value"] <= r["ci_hi"]
        assert r["n"] == len(PAIRS)
    cell = next(
        r
        for r in t1
        if r["benchmark"] == "mgsm"
        and r["model"] == N.NEMOTRON
        and r["decoder"] == N.AR
        and r["lang"] == "es"
    )
    expected = (
        100
        * sum(
            r["mgsm_final_correct"]
            for r in rows
            if r["benchmark"] == "mgsm"
            and r["lang"] == "es"
            and r["model"].startswith("nemotron")
            and r["rate_kind"] == "autoregressive"
        )
        / len(PAIRS)
    )
    assert cell["value"] == pytest.approx(expected)
    # the secondary column is the flexible-extract mean, named as such
    flexible = (
        100
        * sum(
            r["quality_primary"]
            for r in rows
            if r["benchmark"] == "mgsm"
            and r["lang"] == "es"
            and r["model"].startswith("nemotron")
            and r["rate_kind"] == "autoregressive"
        )
        / len(PAIRS)
    )
    assert flexible != pytest.approx(expected)  # the fixture draws them apart
    assert cell["secondary_value"] == pytest.approx(flexible)
    assert cell["secondary_ci_lo"] <= flexible <= cell["secondary_ci_hi"]
    assert cell["secondary_n"] == len(PAIRS)
    assert cell["primary_scorer"].startswith("final_answer")
    assert cell["secondary_scorer"].startswith("flexible-extract")
    flores = next(r for r in t1 if r["benchmark"] == "flores")
    assert flores["primary_scorer"].startswith("chrF++") and "secondary_value" not in flores


def test_t1_and_t6_refuse_mgsm_rows_without_the_final_answer_column(rows):
    stale = [{**r, "mgsm_final_correct": None} for r in rows]
    with pytest.raises(ValueError, match="bench.py rows"):
        N.t1_scores(stale, n_resamples=20)
    with pytest.raises(ValueError, match="bench.py rows"):
        N.t6_differences(stale, n_resamples=20)
    # FLORES-only inputs are not affected
    only_flores = [r for r in rows if r["benchmark"] == "flores"]
    assert N.t1_scores(only_flores, n_resamples=20)


def test_t6_mgsm_uses_the_final_answer_score(rows):
    t6 = N.t6_differences(rows, n_resamples=50)
    d = next(
        r
        for r in t6
        if r["comparison"] == N.AR_TO_DIFFUSION and r["benchmark"] == "mgsm" and r["lang"] == "es"
    )

    def mean(rate_kind, col):
        vals = [
            r[col]
            for r in rows
            if r["benchmark"] == "mgsm"
            and r["lang"] == "es"
            and r["model"].startswith("nemotron")
            and r["rate_kind"] == rate_kind
        ]
        return 100 * sum(vals) / len(vals)

    want = mean("threshold-prefix", "mgsm_final_correct") - mean(
        "autoregressive", "mgsm_final_correct"
    )
    assert d["value"] == pytest.approx(want)


def test_t2_forwards_per_word_only_where_the_word_count_is_valid():
    from dllm_planners.metrics import broken_words_v2 as bw

    # the report's language lists follow the metric's
    assert set(N.NO_WORD_LANGS) == set(bw.UNSUPPORTED_LANGS)
    assert set(N.MARK_WORD_LANGS) == set(bw.MARK_JOINED_LANGS)
    rng = random.Random(1)
    dec = DECODERS[1]
    langs = ("es", "en", "bn", "ja")
    data = [_row(*dec, lang, "mgsm", pair, rng) for lang in langs for pair in PAIRS]
    for r in data:
        if r["lang"] == "ja":  # items.py writes null there: no word count
            r["nfe_gen_per_word"] = None
    t2 = N.t2_speed(data, n_resamples=50)
    fpw = {r["lang"]: r for r in t2 if r["metric"] == "forwards_per_word"}
    assert set(fpw) == set(langs)
    # es and en: the plain mean of the item values, as in experiment 1
    for lang in ("es", "en"):
        vals = [r["nfe_gen_per_word"] for r in data if r["lang"] == lang]
        assert fpw[lang]["value"] == pytest.approx(sum(vals) / len(vals))
        assert fpw[lang]["n"] == len(PAIRS) and "note" not in fpw[lang]
    assert fpw["bn"]["value"] is not None and "combining marks" in fpw["bn"]["note"]
    ja = fpw["ja"]
    assert ja["value"] is None and ja["ci_lo"] is None and ja["n"] == 0
    assert "no whitespace word boundaries" in ja["note"]
    # the other T2 metrics of ja are there
    assert {r["metric"] for r in t2 if r["lang"] == "ja"} >= {"tokens_per_forward", "nfe_total"}


def test_t3_t4_labels(rows):
    t3 = N.t3_word_breaks(rows, n_resamples=100)
    assert {r["lang"] for r in t3} == {"es", "en"}
    assert all(r["lexicon"] == "full" for r in t3)
    t4 = N.t4_length_cuts(rows, n_resamples=100)
    assert all(0 <= r["value"] <= 100 for r in t4)


def test_t6_paired_differences_named_apart(rows):
    t6 = N.t6_differences(rows, n_resamples=200)
    names = {r["comparison"] for r in t6}
    assert names == {N.AR_TO_DIFFUSION, N.QWEN_TO_FAST}
    t1 = {
        (r["benchmark"], r["model"], r["decoder"], r["lang"]): r["value"]
        for r in N.t1_scores(rows, n_resamples=50)
    }
    d = next(
        r
        for r in t6
        if r["comparison"] == N.AR_TO_DIFFUSION and r["benchmark"] == "mgsm" and r["lang"] == "es"
    )
    want = t1[("mgsm", N.NEMOTRON, "PARD t=0.9", "es")] - t1[("mgsm", N.NEMOTRON, N.AR, "es")]
    assert d["value"] == pytest.approx(want)
    assert d["ci_lo"] <= d["value"] <= d["ci_hi"]
    q = next(
        r
        for r in t6
        if r["comparison"] == N.QWEN_TO_FAST and r["benchmark"] == "mgsm" and r["lang"] == "en"
    )
    assert q["anchor"] == "Qwen AR"


def test_t6_l2r_family_is_the_gate_statistic(rows):
    """Third family: each Nemotron diffusion decoder minus Nemotron L2R (same weights), paired by
    item per language and benchmark, named apart from the AR and Qwen families."""
    rng = random.Random(2)
    nem = "nemotron-labs-diffusion-3b"
    l2r = [
        _row(nem, "threshold-prefix", None, 1.0, "diffusion", lang, bench, pair, rng)
        for lang in LANGS
        for bench in ("mgsm", "flores")
        for pair in PAIRS
    ]
    t6 = N.t6_differences([*rows, *l2r], n_resamples=200)
    assert {r["comparison"] for r in t6} == {
        N.AR_TO_DIFFUSION,
        N.L2R_TO_DIFFUSION,
        N.QWEN_TO_FAST,
    }
    fam = [r for r in t6 if r["comparison"] == N.L2R_TO_DIFFUSION]
    # PARD t=0.9 against L2R: one row per benchmark and language; L2R is not its own contrast
    assert {(r["benchmark"], r["lang"], r["decoder"]) for r in fam} == {
        (b, lang, "PARD t=0.9") for b in ("mgsm", "flores") for lang in LANGS
    }
    assert {r["anchor"] for r in fam} == {f"{N.NEMOTRON} {N.L2R}"}
    t1 = {
        (r["benchmark"], r["model"], r["decoder"], r["lang"]): r["value"]
        for r in N.t1_scores([*rows, *l2r], n_resamples=50)
    }
    for r in fam:
        want = (
            t1[(r["benchmark"], N.NEMOTRON, "PARD t=0.9", r["lang"])]
            - t1[(r["benchmark"], N.NEMOTRON, N.L2R, r["lang"])]
        )
        assert r["value"] == pytest.approx(want)
        assert r["ci_lo"] <= r["value"] <= r["ci_hi"] and r["n"] == len(PAIRS)
    # the AR family now also reports L2R as a Nemotron decoder; Fast-dLLM v2 is untouched
    ar = {(r["decoder"], r["lang"]) for r in t6 if r["comparison"] == N.AR_TO_DIFFUSION}
    assert ("L2R", "es") in ar and ("PARD t=0.9", "es") in ar


def test_report_writes_tables_and_figures(rows, tmp_path: Path):
    pytest.importorskip("matplotlib")
    cost = [
        {
            "tokenizer_id": "nvidia/nemotron-x",
            "models": "nemotron",
            "lang": lang,
            "mean_ratio": ratio,
            "ci_lo": ratio - 0.1,
            "ci_hi": ratio + 0.1,
            "median_ratio": ratio,
        }
        for lang, ratio in (("en", 1.0), ("es", 1.3))
    ]
    out = tmp_path / "report"
    written = N.build_report(rows, cost, out, n_resamples=50)
    names = {p.name for p in written}
    for t in (
        "T1_scores",
        "T2_speed",
        "T3_word_breaks",
        "T4_length_cuts",
        "T5_token_cost",
        "T6_paired_differences",
    ):
        assert f"{t}.csv" in names
    for fig in (
        "A1_scores_es_en",
        "A2_score_vs_forwards",
        "A3_word_breaks",
        "B1_mgsm_by_tier",
        "B2_pard_word_breaks",
        "B3_tpf_vs_token_cost",
    ):
        assert (out / f"{fig}.png").stat().st_size > 0
        assert (out / f"{fig}.csv").exists()
    with (out / "T1_scores.csv").open(newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 16


def test_report_without_token_cost_writes_every_other_table(rows, tmp_path: Path):
    out = tmp_path / "report"
    written = N.build_report(rows, None, out, n_resamples=50, figures=False)
    names = {p.name for p in written}
    for t in ("T1_scores", "T2_speed", "T3_word_breaks", "T4_length_cuts", "T6_paired_differences"):
        assert f"{t}.csv" in names and (out / f"{t}.csv").stat().st_size > 0
    assert "T5_token_cost.csv" not in names and not (out / "T5_token_cost.csv").exists()
    note = (out / "T5_token_cost.absent.txt").read_text(encoding="utf-8")
    assert note.startswith("T5 absent: ") and "token-cost" in note
    # the other tables are the ones a report with token-cost rows writes
    cost = [
        {
            "tokenizer_id": "nvidia/nemotron-x",
            "models": "nemotron",
            "lang": "en",
            "mean_ratio": 1.0,
            "ci_lo": 0.9,
            "ci_hi": 1.1,
            "median_ratio": 1.0,
        }
    ]
    full = tmp_path / "full"
    N.build_report(rows, cost, full, n_resamples=50, figures=False)
    for t in ("T1_scores", "T2_speed", "T3_word_breaks", "T4_length_cuts", "T6_paired_differences"):
        assert (out / f"{t}.csv").read_text() == (full / f"{t}.csv").read_text(), t
    assert (full / "T5_token_cost.csv").is_file() and not (
        full / "T5_token_cost.absent.txt"
    ).exists()
    # a custom reason is written as given
    N.build_report(
        rows, None, tmp_path / "r2", n_resamples=50, figures=False, token_cost_absent="why"
    )
    assert (tmp_path / "r2" / "T5_token_cost.absent.txt").read_text() == "T5 absent: why\n"


def test_report_figures_without_token_cost_skip_only_b3(rows, tmp_path: Path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "report"
    N.build_report(rows, None, out, n_resamples=50)
    for fig in ("A1_scores_es_en", "A2_score_vs_forwards", "A3_word_breaks", "B1_mgsm_by_tier"):
        assert (out / f"{fig}.png").stat().st_size > 0
    assert not (out / "B3_tpf_vs_token_cost.png").exists()
    assert (out / "B3_tpf_vs_token_cost.absent.txt").read_text().startswith("B3 absent: ")


def _capture_save(monkeypatch):
    """Replace `_save` so a figure function hands back (figure, data) instead of writing files."""
    got: dict = {}

    def save(fig, out_dir, name, data):
        got["fig"], got["data"] = fig, list(data)
        return []

    monkeypatch.setattr(N, "_save", save)
    return got


def _t3_row(model, decoder, lang, bench, value=2.0):
    return {
        "benchmark": bench,
        "model": model,
        "decoder": decoder,
        "lang": lang,
        "metric": "broken_per_100",
        "value": value,
        "ci_lo": value - 0.5,
        "ci_hi": value + 0.5,
        "n": 12,
    }


def test_a3_has_a_panel_per_benchmark_and_only_the_four_design_decoders(monkeypatch, tmp_path):
    # Codex finding 5: the MGSM rows no longer hide FLORES+, and decoders outside the design
    # (AR, threshold, k=3, a grouping variant) are not drawn
    pytest.importorskip("matplotlib")
    got = _capture_save(monkeypatch)
    decoders = ("L2R", "PARD t=0.9", "k=2", "k=4", "k=3", "k=2 one-per-word", "AR")
    t3 = [
        _t3_row(model, dec, lang, bench)
        for bench in ("mgsm", "flores")
        for model in (N.NEMOTRON, N.FAST, N.QWEN)
        for dec in decoders
        for lang in ("es", "en", "de")
    ]
    N.fig_a3(t3, tmp_path)
    assert len(got["fig"].axes) == 2
    assert {r["benchmark"] for r in got["data"]} == {"mgsm", "flores"}
    assert {r["decoder"] for r in got["data"]} == {"L2R", "PARD t=0.9", "k=2", "k=4"}
    assert {r["model"] for r in got["data"]} == {N.NEMOTRON, N.FAST}
    assert {r["lang"] for r in got["data"]} == {"es", "en"}
    for ax in got["fig"].axes:  # the four decoders per panel, in the design's order
        assert [t.get_text() for t in ax.get_xticklabels()] == ["L2R", "PARD t=0.9", "k=2", "k=4"]


def _t2_tpf(model, lang, value, decoder="PARD t=0.9"):
    return {
        "benchmark": "mgsm",
        "model": model,
        "decoder": decoder,
        "lang": lang,
        "metric": "tokens_per_forward",
        "value": value,
        "ci_lo": value - 0.1,
        "ci_hi": value + 0.1,
        "n": 12,
    }


def _cost(tokenizer, lang, ratio):
    return {
        "tokenizer": tokenizer,
        "lang": lang,
        "ratio": ratio,
        "ci_lo": ratio - 0.05,
        "ci_hi": ratio + 0.05,
    }


def test_b3_joins_each_model_to_its_own_tokenizer(monkeypatch, tmp_path):
    # Codex finding 7: Fast-dLLM v2 points exist and use the Qwen tokenizer's cost; the Nemotron
    # x-values do not move with the tokenizer choice of the other model
    pytest.importorskip("matplotlib")
    got = _capture_save(monkeypatch)
    t2 = [
        _t2_tpf(model, lang, v)
        for model, v in ((N.NEMOTRON, 3.0), (N.FAST, 2.0))
        for lang in ("es", "en")
    ] + [_t2_tpf(N.QWEN, "es", 1.0, "AR"), _t2_tpf(N.NEMOTRON, "es", 1.5, "k=2")]
    cost = {
        N.NEMOTRON: [_cost("nemotron", "en", 1.0), _cost("nemotron", "es", 1.3)],
        N.FAST: [_cost("qwen2.5", "en", 1.0), _cost("qwen2.5", "es", 1.7)],
    }
    N.fig_b3(t2, cost, tmp_path)
    pts = {(r["model"], r["lang"]): r for r in got["data"]}
    assert set(pts) == {(N.NEMOTRON, "es"), (N.NEMOTRON, "en"), (N.FAST, "es"), (N.FAST, "en")}
    assert (
        pts[(N.NEMOTRON, "es")]["token_cost"] == 1.3
        and pts[(N.NEMOTRON, "es")]["tokenizer"] == "nemotron"
    )
    assert (
        pts[(N.FAST, "es")]["token_cost"] == 1.7 and pts[(N.FAST, "es")]["tokenizer"] == "qwen2.5"
    )
    # a model without a tokenizer entry has no points; Nemotron's are unchanged
    got.clear()
    N.fig_b3(t2, {N.NEMOTRON: cost[N.NEMOTRON]}, tmp_path)
    assert {r["model"] for r in got["data"]} == {N.NEMOTRON}


def test_report_b3_has_both_models_from_the_token_cost_rows(rows, tmp_path: Path):
    pytest.importorskip("matplotlib")

    def cost_row(tok, models, lang, ratio):
        return {
            "tokenizer_id": tok,
            "models": models,
            "lang": lang,
            "mean_ratio": ratio,
            "ci_lo": ratio - 0.1,
            "ci_hi": ratio + 0.1,
            "median_ratio": ratio,
        }

    cost = [
        cost_row(tok, models, lang, ratio)
        for tok, models, factor in (
            ("nemotron", "Nemotron-Labs Diffusion 3B", 1.0),
            ("qwen2.5", "Fast-dLLM v2 7B, Qwen2.5-7B-Instruct", 1.5),
        )
        for lang, ratio in (("en", 1.0), ("es", 1.3 * factor))
    ]
    out = tmp_path / "report"
    N.build_report(rows, cost, out, n_resamples=50)
    with (out / "B3_tpf_vs_token_cost.csv").open(newline="", encoding="utf-8") as fh:
        b3 = list(csv.DictReader(fh))
    assert {(r["model"], r["tokenizer"]) for r in b3} == {
        (N.NEMOTRON, "nemotron"),
        (N.FAST, "qwen2.5"),
    }


def test_tiers_fixed():
    assert {lang for lang, t in N.TIERS.items() if t == 2} == {"de", "es", "fr", "ja", "zh"}
    assert {lang for lang, t in N.TIERS.items() if t == 1} == {"ru", "th"}
    assert {lang for lang, t in N.TIERS.items() if t == 0} == {"bn", "sw", "te"}
    assert N.LANG_ORDER[0] == "en"


def test_duplicate_reference_cell_names_both_sources(rows):
    a = [dict(r, _source="results/cp4-dllm-mgsm/items.csv") for r in rows]
    dup = [
        dict(r, _source="results/cp3-dllm-mgsm/items.csv")
        for r in rows
        if r["model"].startswith("fast") and r["benchmark"] == "mgsm"
    ]
    with pytest.raises(ValueError, match="cp4-dllm-mgsm.*cp3-dllm-mgsm"):
        N.t1_scores(a + dup, n_resamples=10)
