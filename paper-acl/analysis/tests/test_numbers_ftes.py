"""Tests of the ft-es number module: unit tests on synthetic rows, one integration test on the data."""

import json

import numbers_ftes as F
import numpy as np
import paperlib as P
import pytest


def row(item, n_content, fw, correct=1, nfe=100, nw=0, sp=0, words=10, **extra):
    r = {
        "item_id": item,
        "n_content": str(n_content),
        "nfe_to_last_content": str(fw),
        "mgsm_final_correct": str(correct),
        "nfe_total": str(nfe),
        "bw_non_word": str(nw),
        "bw_splice": str(sp),
        "bw_words": str(words),
    }
    r.update(extra)
    return r


def test_tpf_is_mean_of_per_item_ratios_not_ratio_of_sums():
    rows = [row("a", 10, 5), row("b", 30, 10), row("c", 0, 0)]  # c: empty output, dropped
    assert F.tpf_item(rows[0]) == pytest.approx(2.0)
    assert F.tpf_item(rows[2]) is None
    assert F.mean_tpf(rows) == pytest.approx((2.0 + 3.0) / 2)  # 2.5, not 40 / 15 = 2.667
    with pytest.raises(P.RegistryError):
        F.mean_tpf([row("x", 0, 0)])


def test_accuracy_and_word_breaks():
    rows = [
        row("a", 1, 1, correct=1, nw=1, sp=0, words=40),
        row("b", 1, 1, correct=0, nw=0, sp=1, words=60),
    ]
    assert F.accuracy(rows) == pytest.approx(50.0)
    assert F.word_breaks_per_100(rows) == pytest.approx(100 * 2 / 100)
    with pytest.raises(P.RegistryError):
        F.word_breaks_per_100([row("a", 1, 1, words=0)])


def test_gain_share():
    assert F.gain_share(0.68, 0.80) == pytest.approx(0.85)
    with pytest.raises(P.RegistryError):
        F.gain_share(0.1, 0.0)


def test_aligned_pairs_by_item_and_drops_missing():
    a = [row("x", 4, 2), row("y", 6, 2), row("z", 0, 0)]
    b = [row("y", 2, 2), row("x", 3, 1), row("z", 5, 5)]
    va, vb = F.aligned(a, b, F.tpf_item)
    assert va.tolist() == [2.0, 3.0] and vb.tolist() == [3.0, 1.0]  # sorted ids x, y; z dropped


def test_paired_difference_and_relative_change():
    a = np.array([3.0, 4.0, 5.0, 6.0])
    b = np.array([2.0, 2.0, 4.0, 4.0])
    est, lo, hi = F.paired_diff_ci(a, b, n_resamples=500, seed=1)
    assert est == pytest.approx(1.5) and lo <= est <= hi
    assert lo >= 1.0 and hi <= 2.0  # per-item differences are 1, 2, 1, 2
    est, lo, hi = F.relative_change_ci(b, a, n_resamples=500, seed=1)
    assert est == pytest.approx(100 * (3.0 / 4.5 - 1))
    assert lo <= est <= hi < 0
    m, mlo, mhi = F.mean_ci(np.array([1.0, 1.0, 1.0]), n_resamples=50)
    assert (m, mlo, mhi) == (1.0, 1.0, 1.0)


def test_gate_totals():
    rec = {
        "adapter_keys": ["k1", "k2"],
        "tests": {
            "x1": {
                k: {"b1": {"n": 16, "n_identical": 16}, "b32": {"n": 32, "n_identical": 31}}
                for k in ("k1", "k2")
            }
        },
    }
    assert F.gate_totals(rec) == (94, 96)


def test_verdict_flag():
    assert F.verdict_flag("more_tpf_quality_within_margin", F.Q2_WITHIN) == 1
    assert F.verdict_flag("more_tpf_quality_loss_not_ruled_out", F.Q2_WITHIN) == 0
    assert F.verdict_flag("no_detectable_forgetting\n", F.Q3_NONE) == 1
    assert F.verdict_flag("forgetting_not_ruled_out", F.Q3_NONE) == 0


def _jsonl(rows):
    return [json.dumps({"id": i, "prompt_ids": [0] * p, "target_ids": [0] * a}) for i, p, a in rows]


def test_token_split_counts_prompt_and_answer_once_per_example():
    n, p, a, by_id = F.token_split(_jsonl([("x", 3, 5), ("y", 2, 4)]) + [""])
    assert (n, p, a) == (2, 5, 9) and by_id == {"x": 8, "y": 6}
    with pytest.raises(P.RegistryError):
        F.token_split(_jsonl([("x", 1, 1), ("x", 1, 1)]))


def test_log_token_mismatches():
    by_id = {"x": 8, "y": 6, "z": 1}
    log = [
        {"kind": "train", "tokens": 14, "example_ids": ["x", "y"]},
        {"kind": "train", "tokens": 9, "example_ids": ["x", "z"]},
        {"kind": "train", "tokens": 99, "example_ids": ["x", "z"]},  # wrong
        {"kind": "val", "step": 0},
    ]
    assert F.log_token_mismatches(log, by_id) == 1


def test_epochs_at():
    assert F.epochs_at(169, 32, 7206) == pytest.approx(0.7505, abs=1e-4)
    assert F.epochs_at(676, 32, 7206) == pytest.approx(3.0019, abs=1e-4)
    with pytest.raises(P.RegistryError):
        F.epochs_at(1, 32, 0)


def test_val_points_and_chain_hours():
    text = "\n".join(
        json.dumps(r)
        for r in (
            {"kind": "val", "step": 0, "val_fixed": 1.0},
            {"kind": "train", "step": 1},
            {"kind": "val", "step": 676, "val_fixed": 1.1},
        )
    )
    pts = F.val_points(text)
    assert sorted(pts) == [0, 676] and pts[676]["val_fixed"] == 1.1
    chain = (
        "[2026-12-04T05:43:43Z] train m1 start attempt=1\n"
        "[2026-12-04T09:53:51Z] train m1 exit=0 diverged=True {}\n"
    )
    assert F.chain_hours(chain, "m1") == pytest.approx(4 + 10 / 60 + 8 / 3600)
    with pytest.raises(P.RegistryError):
        F.chain_hours(chain, "m2")


def test_pooled_ratio_is_ratio_of_sums_and_drops_empty_outputs():
    rows = [row("a", 10, 5), row("b", 30, 10), row("c", 0, 0)]
    assert F.pooled_ratio(rows, F.tpf_pair) == pytest.approx(40 / 15)  # not (2 + 3) / 2
    assert F.tpf_pair(rows[2]) is None
    assert F.wb_pair(row("a", 1, 1, nw=2, sp=1, words=30)) == (3.0, 30.0)
    wb = [row("a", 1, 1, nw=1, words=40), row("b", 1, 1, sp=1, words=60)]
    assert F.pooled_ratio(wb, F.wb_pair, 100.0) == pytest.approx(2.0)
    with pytest.raises(P.RegistryError):
        F.pooled_ratio([row("x", 0, 0)], F.tpf_pair)


def test_paired_ratio_diff_ci_resamples_both_ratios():
    a = [row("x", 6, 2), row("y", 8, 2), row("z", 0, 0)]  # z empty: dropped from the pair
    b = [row("y", 4, 2), row("x", 2, 2), row("z", 5, 5)]
    est, lo, hi, n = F.paired_ratio_diff_ci(a, b, F.tpf_pair, n_resamples=300, seed=1)
    assert n == 2 and est == pytest.approx(14 / 4 - 6 / 4)  # 3.5 - 1.5
    assert lo <= est <= hi
    wa = [row("x", 1, 1, nw=2, words=100), row("y", 1, 1, sp=2, words=100)]
    wb = [row("x", 1, 1, nw=1, words=100), row("y", 1, 1, sp=1, words=100)]
    est, lo, hi, n = F.paired_ratio_diff_ci(wa, wb, F.wb_pair, scale=100.0, n_resamples=300)
    assert n == 2 and est == pytest.approx(1.0) and lo == pytest.approx(1.0) == hi
    with pytest.raises(P.RegistryError):
        F.paired_ratio_diff_ci([row("x", 1, 1)], [row("q", 1, 1)], F.tpf_pair)


def test_compare_runs_counts_flips_and_identical_lengths():
    a = [
        row("1", 10, 5, correct=1, nfe=50),
        row("2", 10, 5, correct=1, nfe=50),
        row("3", 10, 5, correct=0, nfe=50),
        row("4", 10, 5, correct=0, nfe=50),
    ]
    b = [
        row("1", 10, 5, correct=1, nfe=50),  # same
        row("2", 10, 5, correct=0, nfe=51),  # flip (a only), different nfe
        row("3", 11, 5, correct=1, nfe=50),  # flip (b only), different n_content
        row("4", 10, 5, correct=0, nfe=50),  # same
    ]
    out = F.compare_runs(a, b)
    assert (out["n"], out["flips"], out["a_only"], out["b_only"], out["same"]) == (4, 2, 1, 1, 2)
    assert out["acc_a"] == 50.0 and out["acc_b"] == 50.0
    with pytest.raises(P.RegistryError):
        F.compare_runs(a, b[:3])


def _data_root():
    try:
        return P.default_data_root()
    except Exception:  # noqa: BLE001
        return None


ROOT = _data_root()
HAS_DATA = ROOT is not None and (ROOT / "results" / "ft-es-c1-mgsm-es" / "items.csv").exists()


@pytest.mark.skipif(
    not HAS_DATA, reason="no results/ft-es-c1-mgsm-es/items.csv under the data root"
)
def test_register_hits_the_outline_targets():
    reg = P.Registry(ROOT)
    F.register(reg)
    d = reg.display
    assert all(k.startswith("ft.") for k in reg.entries)
    # P5: MGSM-es tokens per forward, difference, accuracy; English
    assert (d("ft.tpf.m0.es"), d("ft.tpf.m1.es"), d("ft.tpf.m2.es")) == ("2.27", "2.74", "3.08")
    assert d("ft.dtpf.m2.es.est") == "+0.81" and d("ft.dtpf.m2.es.ci") == "[+0.74, +0.88]"
    assert (d("ft.acc.m0.es"), d("ft.acc.m2.es")) == ("83.5", "84.0")
    assert d("ft.dacc.m2.es.est") == "+0.5" and d("ft.dacc.m2.es.ci") == "[-4.0, +4.5]"
    assert (d("ft.tpf.m0.en"), d("ft.tpf.m2.en")) == ("2.40", "3.13")
    # P8: confidence-scale control
    assert d("ft.tpf.m1cs13.es") == "3.16"
    # P6: data-size curve
    assert d("ft.curve.m2.p25.dtpf.est") == "+0.68" and d("ft.curve.p25.tokens") == "1.5"
    assert d("ft.curve.m2.p100.dtpf.est") == "+0.81"
    # P4: training
    assert d("ft.train.rank") == "32" and d("ft.train.tokens") == "6.1"
    assert d("ft.gate.ar.identical") == d("ft.gate.ar.n") == "96"
    # P8: FLORES+
    assert d("ft.dchrf.m2.est") == "-0.59" and d("ft.dchrf.m2.ci") == "[-0.92, -0.27]"
    # P7: wall clock
    assert (d("ft.clock.unmerged.b32"), d("ft.clock.merged.b32"), d("ft.clock.merged.b1")) == (
        "1.24",
        "0.86",
        "0.79",
    )
    # the tokens-per-forward definition reproduces the published cells from items.csv
    rows = [r for r in P.load_items(ROOT, ["ft-es-c1-mgsm-es"]) if r["setting"] == "ptau0.9-b32"]
    m2 = [r for r in rows if r["model"] == F.MODEL_KEYS["m2"]]
    assert F.mean_tpf(m2) == pytest.approx(reg.value("ft.tpf.m2.es"), abs=1e-12)
    assert all(F.tpf_item(r) == pytest.approx(float(r["tpf_content"])) for r in m2)
    # review round 1 additions (SYNTHESIS Part B rows 25-33 and 43)
    # B25: registered checks and their verdict flags
    assert d("ft.dtpf.m2-m1.es.est") == "+0.34" and d("ft.dtpf.m2-m1.es.ci") == "[+0.28, +0.40]"
    assert d("ft.dacc.m2-m1.es.ci") == "[-5.5, +5.0]" and d("ft.q.delta") == "5"
    assert (d("ft.q2.ruledout"), d("ft.q3.m2.ruledout"), d("ft.q3.m1.ruledout")) == ("0", "0", "1")
    assert "more_tpf_quality_loss_not_ruled_out" in reg.entries["ft.q2.ruledout"].note
    assert "forgetting_not_ruled_out" in reg.entries["ft.q3.m2.ruledout"].note
    assert "no_detectable_forgetting" in reg.entries["ft.q3.m1.ruledout"].note
    # B26: unique training tokens (7,206 examples, one pass) and epochs at the curve points
    assert d("ft.data.tokens.exact") == "2,044,040"
    assert (d("ft.data.tokens"), d("ft.data.tokens.prompt"), d("ft.data.tokens.answer")) == (
        "2.0",
        "0.5",
        "1.5",
    )
    assert reg.value("ft.data.tokens.exact") == (
        reg.value("ft.data.tokens.prompt.exact") + reg.value("ft.data.tokens.answer.exact")
    )
    assert d("ft.data.tokens.manifest") == "2.16" and d("ft.train.tokens") == "6.1"
    assert [d(f"ft.curve.p{p}.epochs") for p in (25, 50, 75, 100)] == [
        "0.75",
        "1.50",
        "2.25",
        "3.00",
    ]
    # B27: word breaks, the paper's definition and the published all-subtype column
    assert d("ft.dwb.m2.es.est") == "-0.05" and d("ft.dwb.m1.es.ci") == "[-0.20, -0.02]"
    assert d("ft.dwb.all.m2.es.est") == "+0.01" and d("ft.dwb.all.m2.es.ci") == "[-0.09, +0.10]"
    # B28: pooled tokens per forward
    assert (d("ft.tpf.pooled.m0.es"), d("ft.tpf.pooled.m1.es"), d("ft.tpf.pooled.m2.es")) == (
        "2.22",
        "2.63",
        "2.90",
    )
    assert (
        d("ft.dtpf.pooled.m2.es.est") == "+0.68"
        and d("ft.dtpf.pooled.m2.es.ci") == "[+0.60, +0.75]"
    )
    # B29: the same M0 configuration in two experiments
    assert (d("ft.m0repro.flips"), d("ft.m0repro.same"), d("ft.m0repro.n")) == ("8", "89", "200")
    assert (d("ft.m0repro.acc.nemo"), d("ft.m0repro.acc.ft")) == ("85.5", "83.5")
    assert reg.value("ft.m0repro.flips") == (
        reg.value("ft.m0repro.flips.nemoonly") + reg.value("ft.m0repro.flips.ftonly")
    )
    # B30: FLORES+ first-line cut next to the extracted span used by ft.dchrf.*
    assert d("ft.dchrf.first.m2.est") == "+2.61" and d("ft.dchrf.first.m1.ci") == "[+0.59, +3.09]"
    assert d("ft.chrf.first.m0") == "13.10" and d("ft.flores.labelline.m0") == "787"
    assert d("ft.dchrf.m2.est") == "-0.59"
    # B32: validation loss and the divergence flags
    assert (d("ft.val.start"), d("ft.val.end.m1"), d("ft.val.end.m2")) == (
        "1.0942",
        "1.0996",
        "1.1062",
    )
    assert d("ft.train.diverged.m1") == d("ft.train.diverged.m2") == "1"
    assert (d("ft.loss.native.m2.start"), d("ft.loss.native.m2.end")) == ("1.437", "1.297")
    # B33: wall-clock details
    assert d("ft.clock.batch") == "32" and d("ft.clock.batch.b1") == "1"
    assert (d("ft.clock.mem.m0.b32"), d("ft.clock.mem.merged.b32")) == ("10.0", "15.9")
    assert (d("ft.clock.merged.identical.b32"), d("ft.clock.merged.identical.b32.n")) == (
        "123",
        "200",
    )
    assert (d("ft.clock.merged.identical.b1"), d("ft.clock.merged.identical.b1.n")) == ("25", "50")
    assert (d("ft.clock.fused.b32"), d("ft.clock.m0active.b32")) == ("0.96", "0.49")
    # B43: cost of checkpoint 2; training hours agree with the vault note
    assert d("ft.cost.cp2") == "1.74"
    assert (d("ft.cost.l4h.m1.chain"), d("ft.cost.l4h.m2.chain")) == ("4.17", "4.21")


def test_tau_tag():
    assert (F.tau_tag("0.7"), F.tau_tag("0.95"), F.tau_tag("0.55"), F.tau_tag("0.9")) == (
        "t07",
        "t095",
        "t055",
        "t09",
    )


HAS_SWEEP = HAS_DATA and (ROOT / "results" / "ft-es-c3-tau" / "items.csv").exists()


@pytest.mark.skipif(not HAS_SWEEP, reason="no results/ft-es-c3-tau/items.csv under the data root")
def test_threshold_sweep_matches_the_checkpoint_3_report():
    reg = P.Registry(ROOT)
    F.register(reg)
    d = reg.display
    # points of the report of record (checkpoint 3, Q6)
    assert (d("ft.sweep.m0.t07.tau"), d("ft.sweep.m0.t055.tau")) == ("0.7", "0.55")
    assert (d("ft.sweep.m0.t07.tpf"), d("ft.sweep.m0.t07.acc")) == ("2.99", "81.5")
    assert (d("ft.sweep.m0.t055.tpf"), d("ft.sweep.m0.t055.acc")) == ("3.56", "74.5")
    assert (d("ft.sweep.m2.t09.tpf"), d("ft.sweep.m2.t09.acc")) == ("3.08", "84.0")
    # the tau = 0.9 points are checkpoint 1's cells
    assert d("ft.sweep.m2.t09.tpf") == d("ft.tpf.m2.es")
    # interpolated comparison at M2's tokens per pass (registered, no interval)
    assert (d("ft.sweep.eq.m0"), d("ft.sweep.eq.m1"), d("ft.sweep.eq.m2-m0")) == (
        "81.0",
        "83.6",
        "+3.0",
    )
    # paired across thresholds: M2 at 0.9 minus M0 at 0.7, and word breaks M0 minus M2
    assert d("ft.sweep.dacc.m2-m0t07.est") == "+2.5"
    assert d("ft.sweep.dacc.m2-m0t07.ci") == "[-2.0, +6.5]"
    assert d("ft.sweep.dtpf.m2-m0t07.est") == "+0.09"
    assert d("ft.sweep.dwb.m0t07-m2.est") == "+0.49"
    assert (d("ft.sweep.m0.t07.wb"), d("ft.sweep.m2.t09.wb")) == ("0.66", "0.17")
    assert reg.entries["ft.sweep.dacc.m2-m0t07.est"].status == "exploratory"
