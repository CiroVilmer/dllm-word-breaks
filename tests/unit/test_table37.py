"""Table 37 driver, the checkpoint-0 power recompute and the per-tau broken-word rows
(`analysis/table37.py`, `analysis/items.py`, `scripts/table37.py`), on synthetic items rows and
hand-built broken_words@2 rows. No GPU, no model, no dictionaries. The numbers are simulation
results, not experiment results."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from dllm_planners.analysis import contrasts as C
from dllm_planners.analysis import items as I
from dllm_planners.analysis import table37 as T
from dllm_planners.metrics import broken_words_v2 as v2
from dllm_planners.metrics.base import write_rows
from tests.support.fake_lexicon import fake_lexicon
from tests.support.word_traces import make_manifest, make_result, toks

MODEL = "fast-dllm-v2-7b"
SETTING = {1: "k1-b16", 4: "k4-b16"}
EXP = {"mgsm": "cp0-pilot-mgsm", "flores": "cp0-pilot-flores", "ifeval": "cp0-pilot-ifeval"}
COND = {"mgsm": "mgsm-cot-0shot", "flores": "flores-plus-devtest", "ifeval": "ifeval"}


def item_row(bench, i, lang, k, broken, words, *, split="main", bw_tau=1.5, **extra):
    row = dict.fromkeys(I.RESULTS_COLUMNS_V0)
    pair = f"{bench}-{i:04d}"
    row.update(
        schema_version=I.RESULTS_SCHEMA_VERSION,
        experiment=EXP[bench],
        run_id=f"{EXP[bench]}-{MODEL}-{SETTING[k]}-s0",
        cell_id=f"cell-{bench}-{k}",
        model=MODEL,
        setting=SETTING[k],
        rate_kind="topk",
        count_rule="top-k",
        grouping_rule="co-reveal",
        k=k,
        seed=0,
        benchmark=bench,
        prompt_condition=COND[bench],
        split=split,
        item_id=f"{bench}-{lang}-{i:04d}",
        pair=pair,
        lang=lang,
        bw_tau=bw_tau,
        bw_words=words,
        bw_broken=broken,
        nfe_decode=40,
        out_words=20,
    )
    row.update(extra)
    return row


RATE = {"mgsm": 0.02, "flores": 0.08, "ifeval": 0.04}


def synthetic_rows(sizes=(("mgsm", 30), ("flores", 40), ("ifeval", 25)), seed=7, **kw):
    """es breaks more at k=4 than en does: a positive Q3a.2 contrast."""
    rng = np.random.default_rng(seed)
    rows = []
    for bench, n in sizes:
        for i in range(n):
            for lang in ("es", "en"):
                for k in (1, 4):
                    extra = 0.03 if (lang == "es" and k == 4) else 0.01 if k == 4 else 0.0
                    words = int(rng.integers(20, 120))
                    broken = int(rng.binomial(words, RATE[bench] + extra))
                    rows.append(item_row(bench, i, lang, k, broken, words, **kw))
    return rows


def rate(rows, bench, lang, k):
    sel = [
        r
        for r in rows
        if r["lang"] == lang and r["k"] == k and (bench is None or r["benchmark"] == bench)
    ]
    return 100 * sum(r["bw_broken"] for r in sel) / sum(r["bw_words"] for r in sel)


def hand_did(rows, bench=None):
    return (rate(rows, bench, "es", 4) - rate(rows, bench, "es", 1)) - (
        rate(rows, bench, "en", 4) - rate(rows, bench, "en", 1)
    )


# --- items.py: pooled contrast rows, STATS ------------------------------------------------------


def test_contrast_rows_pooled_maps_pairs_to_strata_and_pools_across_experiments():
    rows = synthetic_rows()
    out, strata, dropped = I.contrast_rows_pooled(rows, "broken_per_100")
    assert dropped == 0 and len(out) == len(rows)
    assert strata["mgsm-0003"] == "mgsm" and strata["flores-0039"] == "flores"
    assert set(strata.values()) == {"mgsm", "flores", "ifeval"} and len(strata) == 95
    with pytest.raises(ValueError, match="several experiment"):
        I.contrast_rows(rows, "broken_per_100")  # the per-benchmark function still refuses


def test_pooled_estimate_equals_hand_did_over_three_strata():
    rows = synthetic_rows()
    table = {r["scope"]: r for r in T.table37(rows, model=MODEL, k_low=1, k_high=4, tau=1.5,
                                               n_resamples=300)}  # fmt: skip
    assert table["pooled"]["estimate"] == pytest.approx(hand_did(rows))
    for bench in ("mgsm", "flores", "ifeval"):
        assert table[bench]["estimate"] == pytest.approx(hand_did(rows, bench))
    assert table["pooled"]["n_pairs"] == 95 and table["mgsm"]["n_pairs"] == 30


def test_a_pair_in_two_strata_raises():
    rows = synthetic_rows()
    rows[0] = {**rows[0], "pair": "flores-0000"}  # an mgsm row claiming a flores pair id
    with pytest.raises(ValueError, match="two strata|several strata"):
        I.contrast_rows_pooled(rows, "broken_per_100")


def test_strata_key_in_cell_keys_raises():
    with pytest.raises(ValueError, match="strata_key"):
        I.contrast_rows_pooled(
            synthetic_rows(), "broken_per_100", cell_keys=("model", "benchmark", "lang")
        )


def test_two_experiments_inside_one_stratum_raise():
    rows = synthetic_rows()
    rows += [{**r, "experiment": "cp0-main-mgsm"} for r in rows if r["benchmark"] == "mgsm"][:4]
    with pytest.raises(ValueError, match="experiment"):
        I.contrast_rows_pooled(rows, "broken_per_100")


def test_null_bw_rows_are_dropped_and_counted():
    rows = synthetic_rows()
    rows[0] = {**rows[0], "bw_words": None, "bw_broken": None}
    rows[5] = {**rows[5], "bw_broken": None}
    out, _, dropped = I.contrast_rows_pooled(rows, "broken_per_100")
    assert dropped == 2 and len(out) == len(rows) - 2
    table = {r["scope"]: r for r in T.table37(rows, model=MODEL, k_low=1, k_high=4, tau=1.5,
                                               n_resamples=100)}  # fmt: skip
    assert table["pooled"]["n_dropped_null"] == 2
    assert table[rows[0]["benchmark"]]["n_dropped_null"] >= 1
    # the pairs of the dropped rows leave the paired contrast and are counted too
    assert table["pooled"]["n_dropped_unpaired"] >= 1 and table["pooled"]["n_pairs"] < 95


def test_stats_gain_nfe_decode_per_word():
    assert I.CONTRAST_STATS["nfe_decode_per_word"] == ("nfe_decode", "out_words")
    out, _, _ = I.contrast_rows_pooled(synthetic_rows(sizes=(("mgsm", 3),)), "nfe_decode_per_word")
    assert out[0]["stats"] == (40.0, 20.0)


# --- validation status ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("precision", "kappa", "status"),
    [
        (0.80, 0.60, "validated"),  # both bars inclusive
        (0.95, 0.90, "validated"),
        (0.7999, 0.90, "failed validation"),
        (0.90, 0.5999, "failed validation"),
        (None, 0.70, "unvalidated"),
        (0.90, None, "unvalidated"),
        (None, None, "unvalidated"),
        # controller ruling 2026-11-09: any present value below its bar fails
        (0.7, None, "failed validation"),
        (None, 0.5, "failed validation"),
    ],
)
def test_validation_status(precision, kappa, status):
    assert T.validation_status(precision, kappa) == status


def test_table37_labels_only_pooled_and_carries_validation():
    rows = synthetic_rows()
    out = T.table37(
        rows,
        model=MODEL,
        k_low=1,
        k_high=4,
        tau=1.5,
        n_resamples=300,
        validation={
            "es": {"precision": 0.85, "kappa": 0.7},
            "en": {"precision": 0.7, "kappa": 0.7},
        },
    )
    assert [r["scope"] for r in out] == ["pooled", "mgsm", "flores", "ifeval"]
    pooled = out[0]
    assert pooled["label"] in ("yes", "no", "reverse", "inconclusive")
    assert all(r["label"] is None and r["effect_below_delta"] is None for r in out[1:])
    assert all(r["exploratory"] is None for r in out[1:])  # unlabelled rows
    assert pooled["validation_es"] == "validated" and pooled["validation_en"] == "failed validation"
    assert pooled["exploratory"] is True
    assert (pooled["n_resamples"], pooled["seed"], pooled["margin"]) == (300, 0, 1.0)
    assert pooled["ci90_low"] > pooled["ci95_low"] and pooled["ci90_high"] < pooled["ci95_high"]
    default = T.table37(rows, model=MODEL, k_low=1, k_high=4, tau=1.5, n_resamples=50)[0]
    assert default["validation_es"] == default["validation_en"] == "unvalidated"
    assert default["exploratory"] is False


def test_table37_label_follows_decide_no_first(monkeypatch):
    rows = synthetic_rows()
    seen = {}
    real = C.decide

    def spy(result, direction, **kw):
        seen.update(direction=C.Direction(direction), **kw)
        return real(result, direction, **kw)

    monkeypatch.setattr(T.C, "decide", spy)
    T.table37(rows, model=MODEL, k_low=1, k_high=4, tau=1.5, n_resamples=50)
    assert seen["direction"] is C.Direction.POSITIVE and seen["delta"] == 1.0
    assert seen["precedence"] == "no-first"


def test_table37_refuses_rows_scored_at_another_tau():
    rows = synthetic_rows()
    with pytest.raises(ValueError, match="tau"):
        T.table37(rows, model=MODEL, k_low=1, k_high=4, tau=2.0, n_resamples=10)


def test_table37_refuses_two_settings_for_one_k():
    rows = synthetic_rows()
    rows += [{**r, "setting": "k4-b8"} for r in rows if r["k"] == 4][:3]
    with pytest.raises(ValueError, match="k=4"):
        T.table37(rows, model=MODEL, k_low=1, k_high=4, tau=1.5, n_resamples=10)
    # a grouping arm at the same k is not the co-reveal cell and is ignored
    arms = synthetic_rows()
    arms += [
        {**r, "setting": "k4-gopw-b16", "grouping_rule": "one-per-word"}
        for r in arms
        if r["k"] == 4
    ]
    out = T.table37(arms, model=MODEL, k_low=1, k_high=4, tau=1.5, n_resamples=10)
    assert out[0]["setting_high"] == "k4-b16"


@pytest.mark.parametrize("split", ["pilot", "full"])
def test_table37_refuses_pilot_and_full_rows(split):
    # prompt-final: the 50 pilot items per benchmark and language stay out of the main analysis;
    # "full" (the unsuffixed dataset) holds them too
    rows = synthetic_rows(sizes=(("mgsm", 25),), split=split)
    with pytest.raises(ValueError, match="main"):
        T.table37(rows, model=MODEL, k_low=1, k_high=4, tau=1.5, n_resamples=10)


def test_table37_accepts_main_and_sub_splits():
    rows = synthetic_rows(sizes=(("mgsm", 25),), split="sub100")
    rows += synthetic_rows(sizes=(("ifeval", 25),))
    assert T.table37(rows, model=MODEL, k_low=1, k_high=4, tau=1.5, n_resamples=10)[0]["n_pairs"]


def test_table37_refuses_a_benchmark_outside_table_37():
    rows = synthetic_rows(sizes=(("mgsm", 25),))
    rows += [{**r, "benchmark": "mmluprox", "pair": "mmluprox-0000"} for r in rows[:4]]
    with pytest.raises(ValueError, match="mmluprox"):
        T.table37(rows, model=MODEL, k_low=1, k_high=4, tau=1.5, n_resamples=10)


def test_table37_raises_without_any_scored_pair():
    rows = [{**r, "bw_words": None, "bw_broken": None, "bw_tau": None} for r in synthetic_rows()]
    with pytest.raises(ValueError, match="broken_words@2"):
        T.table37(rows, model=MODEL, k_low=1, k_high=4, tau=1.5, n_resamples=10)


def test_validation_values_are_checked_and_table36_strings_are_missing():
    norm = T.normalize_validation(
        {
            "es": {"precision": "0.85", "kappa": "undefined"},
            "en": {"precision": "absent: no human labels"},
        }
    )
    assert norm == {
        "es": {"precision": 0.85, "kappa": None},
        "en": {"precision": None, "kappa": None},
    }
    assert T.normalize_validation({"es": {"kappa": -0.2}})["es"]["kappa"] == -0.2
    for bad in (
        {"es": {"precision": 1.2}},
        {"es": {"precision": -0.1}},
        {"es": {"kappa": 1.5}},
        {"es": {"precision": "high"}},
        {"es": {"precision": [0.9]}},
        {"es": {"precision": True}},
        {"es": 0.9},
        {"fr": {"precision": 0.9}},
    ):
        with pytest.raises(ValueError):
            T.normalize_validation(bad)


def test_read_validation_takes_a_table36_csv(tmp_path):
    from dllm_planners.analysis.table36 import ABSENT, ABSENT_SECOND

    path = tmp_path / "table36.csv"
    path.write_text(
        "lang,precision,ci_lo,ci_hi,kappa,recall,n_flagged,n_double\n"
        f"es,0.85,0.7,0.9,0.65,not estimated,100,40\n"
        f"en,0.9,0.8,0.95,{ABSENT_SECOND},not estimated,100,0\n",
        encoding="utf-8",
    )
    got = T.read_validation(path)
    assert got == {
        "es": {"precision": 0.85, "kappa": 0.65},
        "en": {"precision": 0.9, "kappa": None},
    }
    assert T.validation_status(**got["es"]) == "validated"
    assert T.validation_status(**got["en"]) == "unvalidated"
    absent = tmp_path / "absent.csv"
    absent.write_text(f"lang,precision,kappa\nes,{ABSENT},{ABSENT}\n", encoding="utf-8")
    assert T.read_validation(absent)["es"] == {"precision": None, "kappa": None}


def test_selector_matches_the_planner_block_a_real_run_writes():
    # the items columns k and grouping_rule come from the manifest's planner.describe()
    # (analysis/items.py build_item_rows); rate_kind from the spec's cell (bench/spec.py)
    from dllm_planners.bench.spec import TOPK_KIND
    from dllm_planners.decoding.planners.planner import build_planner

    block = build_planner("topk", "co-reveal", tau=None, k=4).describe()
    assert block["count"]["params"]["k"] == 4 and block["grouping"]["rule"] == "co-reveal"
    assert TOPK_KIND == "topk"


def test_table37_absent_benchmark_gives_an_empty_row():
    rows = synthetic_rows(sizes=(("mgsm", 25), ("ifeval", 25)))
    out = {r["scope"]: r for r in T.table37(rows, model=MODEL, k_low=1, k_high=4, tau=1.5,
                                             n_resamples=50)}  # fmt: skip
    assert out["flores"]["n_pairs"] == 0 and out["flores"]["estimate"] is None
    assert out["pooled"]["n_pairs"] == 50


# --- power recompute ------------------------------------------------------------------------


def test_power_single_stratum_resized_se_matches_prereg_rule_1():
    rows = synthetic_rows(sizes=(("mgsm", 50),), split="pilot")
    p = T.power_recompute(rows, model=MODEL, k_low=1, k_high=4, tau=1.5, draw_sizes={"mgsm": 200})
    # prereg §4 rule 1: SE at main n = SE_boot x sqrt(n_pilot / n_main)
    assert p["se_full"] == pytest.approx(p["se_pilot_pooled"] * math.sqrt(50 / 200), rel=0.03)
    assert p["sde_m1"] == pytest.approx(C.sde_from_se(p["se_full"]).sde)
    assert p["sde_m5"] == pytest.approx(C.sde_from_se(p["se_full"], n_tests=5).sde)
    assert p["no_reach"] == pytest.approx(C.sde_from_se(p["se_full"]).no_reach)
    assert p["margin"] == 1.0 and p["n_resamples"] == 10_000 and p["seed"] == 0
    assert p["n_pilot"] == 50 and p["n_full"] == 200


def test_power_default_draw_sizes_are_the_main_n():
    rows = synthetic_rows(sizes=(("mgsm", 50), ("flores", 50), ("ifeval", 50)), split="pilot")
    p = T.power_recompute(rows, model=MODEL, k_low=1, k_high=4, tau=1.5, n_resamples=200)
    assert json.loads(p["n_full_by_stratum"]) == {"flores": 962, "ifeval": 491, "mgsm": 200}
    assert json.loads(p["n_pilot_by_stratum"]) == {"flores": 50, "ifeval": 50, "mgsm": 50}
    assert p["n_full"] == 1653 and p["se_full"] < p["se_pilot_pooled"]


def test_power_with_an_explicit_subset_of_benchmarks():
    rows = synthetic_rows(sizes=(("mgsm", 30), ("ifeval", 30)), split="pilot")
    p = T.power_recompute(
        rows,
        model=MODEL,
        k_low=1,
        k_high=4,
        tau=1.5,
        draw_sizes={"mgsm": 200, "ifeval": 491},
        n_resamples=100,
    )
    assert json.loads(p["n_full_by_stratum"]) == {"ifeval": 491, "mgsm": 200}
    with pytest.raises(ValueError, match="draw_sizes"):  # implicit: the default names flores
        T.power_recompute(rows, model=MODEL, k_low=1, k_high=4, tau=1.5, n_resamples=10)


def test_power_refuses_strata_without_a_draw_size_and_main_rows():
    rows = synthetic_rows(sizes=(("mgsm", 30), ("flores", 30)), split="pilot")
    with pytest.raises(ValueError, match="draw_sizes"):
        T.power_recompute(rows, model=MODEL, k_low=1, k_high=4, tau=1.5, draw_sizes={"mgsm": 200})
    main = synthetic_rows(sizes=(("mgsm", 30),))
    with pytest.raises(ValueError, match="pilot"):
        T.power_recompute(main, model=MODEL, k_low=1, k_high=4, tau=1.5, draw_sizes={"mgsm": 200})


# --- per-tau rows ---------------------------------------------------------------------------


def bw_rows(run_id, cell_id, samples):
    """broken_words@2 rows of one run from (sample_id, lang, tokens) with the fake lexicon."""
    out = []
    for sid, lang, tokens in samples:
        meta = {"experiment": "cp0-pilot-mgsm", "run_id": run_id, "cell_id": cell_id}
        out += v2.score_sample(
            make_result(tokens, sample_id=sid),
            make_manifest(),
            lang=lang,
            meta=meta,
            lexicon=fake_lexicon(),
        )
    return out


# "económ" has Zipf 1.62 in the fake lexicon: known at tau 1.5, a broken non-word at tau 2.0
ECONOM = toks("el", (["econ", "óm"], [1, 1]), "sube")


def test_broken_words_at_tau_rebuilds_each_tau_from_by_tau():
    rows = bw_rows("r", "c", [("mgsm-es-0000", "es", ECONOM)])
    at15 = I.broken_words_at_tau(rows, 1.5)["mgsm-es-0000"]
    at20 = I.broken_words_at_tau(rows, 2.0)["mgsm-es-0000"]
    assert at15["bw_tau"] == 1.5 and at20["bw_tau"] == 2.0
    assert at15["bw_words"] == at20["bw_words"] == 3
    assert (at15["bw_broken"], at20["bw_broken"]) == (0, 1)
    assert at15 == I.broken_words_by_sample(rows)["mgsm-es-0000"]  # 1.5 is the stored primary


def test_rows_at_tau_replaces_bw_columns_per_run(tmp_path):
    run4 = f"cp0-pilot-mgsm-{MODEL}-k4-b16-s0"
    run1 = f"cp0-pilot-mgsm-{MODEL}-k1-b16-s0"
    write_rows(
        tmp_path / "cp0-pilot-mgsm/metrics/broken_words@2" / f"{run4}.jsonl",
        bw_rows(run4, "cell-mgsm-4", [("mgsm-es-0000", "es", ECONOM)]),
    )
    write_rows(
        tmp_path / "cp0-pilot-mgsm/metrics/broken_words@2" / f"{run1}.jsonl",
        bw_rows(run1, "cell-mgsm-1", [("mgsm-es-0000", "es", toks("el", "agua", "sube"))]),
    )
    items = [item_row("mgsm", 0, "es", 4, 0, 3), item_row("mgsm", 0, "es", 1, 0, 3)]
    at20 = I.rows_at_tau(items, 2.0, results_root=tmp_path)
    at15 = I.rows_at_tau(items, 1.5, results_root=tmp_path)
    assert [r["bw_broken"] for r in at15] == [0, 0]
    assert [r["bw_broken"] for r in at20] == [1, 0]  # only the k=4 run has "económ"
    assert all(r["bw_tau"] == 2.0 for r in at20) and items[0]["bw_tau"] == 1.5  # not mutated
    other = [{**items[0], "run_id": "missing-run"}]
    with pytest.raises(ValueError, match="no broken_words@2 rows"):
        I.rows_at_tau(other, 2.0, results_root=tmp_path)


# --- CLI ------------------------------------------------------------------------------------


def _cli():
    path = Path(__file__).resolve().parents[2] / "scripts" / "table37.py"
    spec = importlib.util.spec_from_file_location("table37_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_items(tmp_path, rows):
    paths = []
    for bench in sorted({r["benchmark"] for r in rows}):
        path = tmp_path / EXP[bench] / I.ITEMS_NAME
        I.write_items_csv(path, [r for r in rows if r["benchmark"] == bench])
        paths.append(str(path))
    return paths


def test_cli_power_and_table_write_their_files(tmp_path, capsys):
    cli = _cli()
    sizes = (("mgsm", 25), ("flores", 25), ("ifeval", 25))
    pilot = _write_items(tmp_path / "pilot", synthetic_rows(sizes=sizes, split="pilot"))
    items = _write_items(tmp_path / "main", synthetic_rows(sizes=sizes))
    out = tmp_path / "out"
    assert (
        cli.main(["power", "--items", *pilot, "--out-dir", str(out), "--n-resamples", "200"]) == 0
    )
    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith("SDE m=1: ") and first.endswith(" vs margin 1")
    assert len(first.split()[2]) == 4  # x.xx
    assert (out / "sde.csv").read_text(encoding="utf-8").startswith("contrast,")
    validation = tmp_path / "validation.json"
    validation.write_text(json.dumps({"es": {"precision": 0.9, "kappa": 0.65}}), encoding="utf-8")
    argv = ["table", "--items", *items, "--out-dir", str(out), "--validation", str(validation)]
    assert cli.main([*argv, "--n-resamples", "200"]) == 0
    csv_text = (out / "table37.csv").read_text(encoding="utf-8")
    assert csv_text.splitlines()[0].startswith("scope,") and len(csv_text.splitlines()) == 5
    md = (out / "table37.md").read_text(encoding="utf-8")
    assert "es: validated" in md and "en: unvalidated" in md and "| pooled |" in md


def test_cli_tau_2_rebuilds_from_the_stored_rows(tmp_path):
    cli = _cli()
    rows = [
        item_row("mgsm", i, lang, k, 0, 3)
        for i in range(25)
        for lang in ("es", "en")
        for k in (1, 4)
    ]
    # a grouping arm at k=4 with no broken_words@2 rows: left out before the rebuild
    arms = [
        {
            **r,
            "setting": "k4-gopw-b16",
            "grouping_rule": "one-per-word",
            "run_id": r["run_id"].replace("k4-b16", "k4-gopw-b16"),
            "cell_id": "cell-mgsm-arm",
        }
        for r in rows
        if r["k"] == 4
    ]
    items = _write_items(tmp_path, rows + arms)
    out = tmp_path / "out"
    # no broken_words@2 rows next to the items: tau 2.0 cannot be rebuilt and says so
    with pytest.raises(SystemExit, match="broken_words@2"):
        cli.main(["table", "--items", *items, "--out-dir", str(out), "--tau", "2.0"])
    # stored rows: every output is "el agua sube" (3 words, none broken at either tau) except the
    # k=4 es output of pair 0, "el económ sube" (broken at tau 2.0 only)
    for k in (1, 4):
        run_id, cell_id = rows[0]["run_id"].replace("k1-", f"k{k}-"), f"cell-mgsm-{k}"
        samples = [
            (r["item_id"], r["lang"], ECONOM if (k, r["item_id"]) == (4, "mgsm-es-0000") else
             toks("el", "agua", "sube"))
            for r in rows
            if r["k"] == k
        ]  # fmt: skip
        write_rows(
            tmp_path / EXP["mgsm"] / "metrics/broken_words@2" / f"{run_id}.jsonl",
            bw_rows(run_id, cell_id, samples),
        )
    estimate = {}
    for tau in ("1.5", "2.0"):
        argv = ["table", "--items", *items, "--out-dir", str(out / tau), "--tau", tau]
        assert cli.main([*argv, "--n-resamples", "50"]) == 0
        with (out / tau / "table37.csv").open(encoding="utf-8", newline="") as handle:
            pooled = next(csv.DictReader(handle))
        assert pooled["scope"] == "pooled" and pooled["tau"] == tau
        estimate[tau] = float(pooled["estimate"])
    assert estimate["1.5"] == 0.0
    assert estimate["2.0"] == pytest.approx(100 * 1 / (3 * 25))  # one broken word in es at k=4


def test_cli_power_draw_sizes_subset_prints_the_benchmarks(tmp_path, capsys):
    cli = _cli()
    sizes = (("mgsm", 25), ("ifeval", 25))  # FLORES+ absent
    pilot = _write_items(tmp_path, synthetic_rows(sizes=sizes, split="pilot"))
    out = tmp_path / "out"
    base = ["power", "--items", *pilot, "--out-dir", str(out), "--n-resamples", "100"]
    with pytest.raises(SystemExit, match="draw_sizes"):
        cli.main(base)  # implicit: the default names all three benchmarks
    capsys.readouterr()
    assert cli.main([*base, "--draw-sizes", "mgsm=200,ifeval=491"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("SDE m=1: ")
    assert lines[1] == "Benchmarks used: ifeval, mgsm (left out: flores)"
    for bad in ("mgsm=200,mmlu=5", "mgsm", "mgsm=x", "mgsm=0", "mgsm=1,mgsm=2"):
        with pytest.raises(SystemExit):
            cli.main([*base, "--draw-sizes", bad])


def test_cli_bad_validation_is_a_clean_error(tmp_path):
    cli = _cli()
    items = _write_items(tmp_path, synthetic_rows(sizes=(("mgsm", 25),)))
    validation = tmp_path / "v.json"
    for text in ('{"es": {"precision": 1.5}}', '{"es": {"kappa": "high"}}', "[1, 2]", "not json"):
        validation.write_text(text, encoding="utf-8")
        argv = ["table", "--items", *items, "--out-dir", str(tmp_path / "o")]
        with pytest.raises(SystemExit, match="error: "):
            cli.main([*argv, "--validation", str(validation), "--n-resamples", "10"])
