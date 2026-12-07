"""`analysis/speed_report.py` and `scripts/speed_report.py` (ft-es speed plan, phase 3 reader):
layout and refusals on small fake timing outputs, pass/config mapping from the manifest, identity
and first difference, ratios and CI plumbing; and the reproduction of the checkpoint 1 MGSM-es
numbers of M0 and M2 from a timing output synthesised from the stored bench runs (skipped when the
gitignored run directories or the tokenizer are absent). No GPU."""

from __future__ import annotations

import csv
import importlib.util
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from dllm_planners.analysis import speed_report as S

ROOT = Path(__file__).resolve().parents[2]
M0 = S.BASE_MODEL
M2 = f"{S.BASE_MODEL}-ft-m2"
STOP = 11


def cfg_id(model: str, impl: str = "peft-fp32", rows: str = "all", fin: str = "keep") -> str:
    return f"{model},lora_impl={impl},decode_rows={rows},finished_rows={fin}"


def write_timing(
    out: Path,
    configs: Sequence[tuple[str, str, str, str]],
    batches: Sequence[Sequence[str]],
    outputs: Mapping[tuple[int, str, str], dict[str, Any]],
    *,
    passes: int,
    elapsed: Mapping[tuple[int, str, int], float] | None = None,
    complete: bool = True,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """A timing CSV, manifest and JSONLs in `run_timing_configs`' layout. `outputs[(pass,
    config_id, item)]` holds the record's `prompt_ids`, `gen`, and optional counters."""
    out.parent.mkdir(parents=True, exist_ok=True)
    ids = [cfg_id(*c) for c in configs]
    fields = (
        "pass", "config_id", "model", "lora_impl", "decode_rows", "finished_rows", "batch_size",
        "batch_index", "n_samples", "elapsed_s", "batch_sig", "peak_mem_gib",
    )  # fmt: skip
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for p in range(1, passes + 1):
            for c, cid in zip(configs, ids, strict=True):
                for b, batch in enumerate(batches):
                    w.writerow(
                        {"pass": p, "config_id": cid, "model": c[0], "lora_impl": c[1],
                         "decode_rows": c[2], "finished_rows": c[3], "batch_size": len(batches[0]),
                         "batch_index": b, "n_samples": len(batch),
                         "elapsed_s": (elapsed or {}).get((p, cid, b), 1.0),
                         "batch_sig": S.batch_sig(batch), "peak_mem_gib": 2.5}
                    )  # fmt: skip
    files = {}
    for i, cid in enumerate(ids):
        for p in range(1, passes + 1):
            name = f"{out.stem}-pass{p}-config{i}.jsonl"
            files[(p, cid)] = name
            with (out.parent / name).open("w", encoding="utf-8") as fh:
                for b, batch in enumerate(batches):
                    for item in batch:
                        o = outputs[(p, cid, item)]
                        rec = {
                            "pass": p,
                            "config_id": cid,
                            "item_id": item,
                            "batch_index": b,
                            "output_ids": list(o["prompt_ids"]) + list(o["gen"]),
                            "prompt_len": len(o["prompt_ids"]),
                            "stopped_by": o.get("stopped_by", "stop_token"),
                            "nfe_by_role": o.get("nfe_by_role", {"prefill": 1, "decode": 3}),
                            "tokens_processed": o.get("tokens_processed", 100),
                            "batch_fwd": o.get("batch_fwd", 10),
                            "row_present_fwd": o.get("row_present_fwd", 10),
                            "row_active_fwd": o.get("row_active_fwd", 4),
                        }
                        fh.write(json.dumps(rec) + "\n")
    manifest = {
        "command": "timing",
        "git": {"sha": "abc", "dirty": False},
        "complete": complete,
        "spec": {"path": "configs/experiments/none.yaml", "name": "x", "spec_sha": "s"},
        "configs": [
            {
                "index": i,
                "config_id": cid,
                "model": c[0],
                "lora_impl": c[1],
                "decode_rows": c[2],
                "finished_rows": c[3],
                "outputs": {str(p): files[(p, cid)] for p in range(1, passes + 1)},
            }
            for i, (c, cid) in enumerate(zip(configs, ids, strict=True))
        ],  # fmt: skip
        "passes": passes,
        "batches": [list(b) for b in batches],
        "batch_size": len(batches[0]),
        **(extra or {}),
    }
    out.with_name(f"{out.stem}-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return out


CONFIGS = [
    (M0, "peft-fp32", "all", "keep"),
    (M2, "peft-fp32", "all", "keep"),
    (M2, "fused-bf16", "all", "keep"),
    (M2, "peft-fp32", "active", "keep"),
]
BATCHES = [["a", "b"], ["c"]]
PROMPT = [1, 2, 3]


def default_outputs(passes: int = 2) -> dict[tuple[int, str, str], dict[str, Any]]:
    out = {}
    for p in range(1, passes + 1):
        for c in CONFIGS:
            for item in ("a", "b", "c"):
                out[(p, cfg_id(*c), item)] = {"prompt_ids": PROMPT, "gen": [7, 8, 9, STOP]}
    return out


def text_of(model: str, ids: Sequence[int]) -> str:
    """Fake decode: the answer is the number of 9s before the stop (so tests set correctness)."""
    content = S.content(ids, [STOP])
    return f"La respuesta es {content.count(9)}."


ANSWERS = {"a": "1", "b": "1", "c": "1"}


def report(tmp_path: Path, outputs=None, passes: int = 2, **kw) -> S.Report:
    csv_path = write_timing(
        tmp_path / "t" / "b32.csv", CONFIGS, BATCHES, outputs or default_outputs(passes),
        passes=passes, elapsed=kw.pop("elapsed", None),
    )  # fmt: skip
    run = S.load_timing(csv_path)
    return S.build_report(run, ANSWERS, text_of, stop_ids=[STOP], n_resamples=200, seed=0, **kw)


def rows(rep: S.Report, name: str) -> list[dict[str, Any]]:
    return rep.tables[name][1]


# --- loading and refusals -------------------------------------------------------------------------


def test_load_maps_pass_and_config_from_the_manifest(tmp_path: Path) -> None:
    outputs = default_outputs()
    outputs[(2, cfg_id(*CONFIGS[2]), "b")] = {"prompt_ids": PROMPT, "gen": [7, 5, STOP]}
    path = write_timing(tmp_path / "b32.csv", CONFIGS, BATCHES, outputs, passes=2)
    run = S.load_timing(path)
    assert [c.config_id for c in run.configs] == [cfg_id(*c) for c in CONFIGS]
    assert run.passes == 2 and run.item_ids == ["a", "b", "c"]
    assert S.generated(run.records[(2, cfg_id(*CONFIGS[2]))]["b"]) == [7, 5, STOP]
    assert S.generated(run.records[(1, cfg_id(*CONFIGS[2]))]["b"]) == [7, 8, 9, STOP]
    assert len(run.files) == 2 + 2 * len(CONFIGS)


def test_refuses_missing_manifest_or_jsonl(tmp_path: Path) -> None:
    path = write_timing(tmp_path / "b32.csv", CONFIGS, BATCHES, default_outputs(), passes=2)
    (tmp_path / "b32-pass2-config1.jsonl").unlink()
    with pytest.raises(S.SpeedReportError, match="missing per-item output"):
        S.load_timing(path)
    path.with_name("b32-manifest.json").unlink()
    with pytest.raises(S.SpeedReportError, match="missing timing file"):
        S.load_timing(path)


def test_refuses_incomplete_manifest(tmp_path: Path) -> None:
    path = write_timing(
        tmp_path / "b32.csv", CONFIGS, BATCHES, default_outputs(), passes=2, complete=False
    )
    with pytest.raises(S.SpeedReportError, match="complete"):
        S.load_timing(path)


def test_refuses_csv_missing_a_batch_row(tmp_path: Path) -> None:
    path = write_timing(tmp_path / "b32.csv", CONFIGS, BATCHES, default_outputs(), passes=2)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(S.SpeedReportError, match="rows missing"):
        S.load_timing(path)


def test_refuses_a_jsonl_tagged_with_another_config(tmp_path: Path) -> None:
    path = write_timing(tmp_path / "b32.csv", CONFIGS, BATCHES, default_outputs(), passes=2)
    # swap the files of config 0 and 1 in the manifest: the tags no longer match
    mpath = path.with_name("b32-manifest.json")
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m["configs"][0]["outputs"], m["configs"][1]["outputs"] = (
        m["configs"][1]["outputs"],
        m["configs"][0]["outputs"],
    )
    mpath.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(S.SpeedReportError, match="tagged"):
        S.load_timing(path)


def test_refuses_an_item_in_the_wrong_batch_or_missing(tmp_path: Path) -> None:
    path = write_timing(tmp_path / "b32.csv", CONFIGS, BATCHES, default_outputs(), passes=1)
    jl = tmp_path / "b32-pass1-config0.jsonl"
    lines = jl.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[0])
    rec["batch_index"] = 1
    jl.write_text("\n".join([json.dumps(rec), *lines[1:]]) + "\n", encoding="utf-8")
    with pytest.raises(S.SpeedReportError, match="not in that frozen batch"):
        S.load_timing(path)
    jl.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
    with pytest.raises(S.SpeedReportError, match="missing"):
        S.load_timing(path)


def test_refuses_mismatched_batch_sig_and_lora_read_back(tmp_path: Path) -> None:
    path = write_timing(tmp_path / "b32.csv", CONFIGS, BATCHES, default_outputs(), passes=1)
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace(S.batch_sig(["c"]), "0" * 16), encoding="utf-8")
    with pytest.raises(S.SpeedReportError, match="batch_sig"):
        S.load_timing(path)
    path.write_text(text.replace(",fused-bf16,all,keep,", ",peft-bf16,all,keep,"), encoding="utf-8")
    with pytest.raises(S.SpeedReportError, match="read back"):
        S.load_timing(path)


def test_refuses_prompts_that_differ_between_configs(tmp_path: Path) -> None:
    outputs = default_outputs()
    outputs[(2, cfg_id(*CONFIGS[3]), "c")] = {"prompt_ids": [1, 2, 4], "gen": [7, STOP]}
    path = write_timing(tmp_path / "b32.csv", CONFIGS, BATCHES, outputs, passes=2)
    with pytest.raises(S.SpeedReportError, match="other prompt ids"):
        S.load_timing(path)


def test_batch_sig_matches_commit_diag() -> None:
    from dllm_planners.analysis.commit_diag import batch_sig

    assert S.batch_sig(["mgsm-es-0001", "mgsm-es-0002"]) == batch_sig(
        ["mgsm-es-0001", "mgsm-es-0002"]
    )


def test_refuses_items_missing_from_the_dataset(tmp_path: Path) -> None:
    path = write_timing(tmp_path / "b32.csv", CONFIGS, BATCHES, default_outputs(), passes=1)
    run = S.load_timing(path)
    with pytest.raises(S.SpeedReportError, match="not in the dataset"):
        S.build_report(run, {"a": "1"}, text_of, stop_ids=[STOP], n_resamples=10)


# --- identity -------------------------------------------------------------------------------------


def test_first_difference() -> None:
    assert S.first_difference([1, 2, 3], [1, 2, 3]) is None
    assert S.first_difference([1, 2, 3], [1, 5, 3]) == 1
    assert S.first_difference([1, 2], [1, 2, 3]) == 2
    assert S.first_difference([], [4]) == 0


def test_identity_counts_shares_and_summary() -> None:
    a = {"x": [1, 2, STOP], "y": [1, 2, STOP], "z": [1, 2, STOP, 5], "w": [9, STOP]}
    b = {"x": [1, 2, STOP], "y": [1, 3, STOP], "z": [1, 2, STOP], "w": [9, STOP], "only_b": [1]}
    row, diffs = S.identity(a, b, [STOP])
    assert row["n_paired"] == 4
    assert row["identical_outputs"] == 2 and row["identical_outputs_share"] == 0.5
    assert row["identical_content"] == 3  # z differs only after the stop
    assert diffs == {"y": 1, "z": 3}
    assert row["first_diff_min"] == 1 and row["first_diff_max"] == 3
    assert row["first_diff_median"] == 2.0 and row["first_diff_mean"] == 2.0


def test_position_summary_quantiles_match_numpy() -> None:
    import numpy as np

    v = [5, 1, 9, 3, 7, 2]
    s = S.position_summary(v)
    assert s["first_diff_q25"] == pytest.approx(np.percentile(v, 25))
    assert s["first_diff_median"] == pytest.approx(np.percentile(v, 50))
    assert s["first_diff_q75"] == pytest.approx(np.percentile(v, 75))
    assert S.position_summary([])["first_diff_median"] is None


# --- pairs, speed, CIs ----------------------------------------------------------------------------


def test_comparison_pairs_follow_the_plan() -> None:
    configs = [S.Config(i, cfg_id(*c), *c) for i, c in enumerate(CONFIGS)]
    pairs, skipped = S.comparison_pairs(configs)
    got = {(p.rule, p.a, p.b) for p in pairs}
    assert got == {
        ("variant", cfg_id(*CONFIGS[2]), cfg_id(*CONFIGS[1])),
        ("policy", cfg_id(*CONFIGS[3]), cfg_id(*CONFIGS[1])),
        ("model", cfg_id(*CONFIGS[1]), cfg_id(*CONFIGS[0])),
        # the lora_impl variant against M0 with the same policy (the plan's phase 3 ratio)
        ("model", cfg_id(*CONFIGS[2]), cfg_id(*CONFIGS[0])),
    }
    # M2 compaction has no M0 compaction comparator in this run: skipped, listed
    assert skipped == [
        {
            "config": cfg_id(*CONFIGS[3]),
            "rule": "model",
            "comparator": f"{M0},peft-fp32,active,keep",
        }
    ]
    explicit, _ = S.comparison_pairs(configs, [(cfg_id(*CONFIGS[3]), cfg_id(*CONFIGS[0]))])
    assert ("explicit", cfg_id(*CONFIGS[3]), cfg_id(*CONFIGS[0])) in {
        (p.rule, p.a, p.b) for p in explicit
    }
    with pytest.raises(S.SpeedReportError, match="no config"):
        S.comparison_pairs(configs, [("nope", cfg_id(*CONFIGS[0]))])


def test_every_adapter_config_is_paired_with_m0_of_the_same_policy() -> None:
    mk = lambda *c: S.Config(0, cfg_id(*c), *c)  # noqa: E731
    configs = [
        mk(M0, "peft-fp32", "all", "keep"),
        mk(M0, "peft-fp32", "active", "keep"),
        mk(M2, "peft-fp32", "all", "keep"),
        mk(M2, "merged-bf16", "all", "keep"),
        mk(M2, "merged-bf16", "active", "keep"),
        mk(M2, "fused-bf16", "all", "drop"),  # no M0 all/drop in the run
    ]
    pairs, skipped = S.comparison_pairs(configs)
    model = {(p.a, p.b) for p in pairs if p.rule == "model"}
    assert model == {
        (cfg_id(M2, "peft-fp32", "all", "keep"), cfg_id(M0, "peft-fp32", "all", "keep")),
        (cfg_id(M2, "merged-bf16", "all", "keep"), cfg_id(M0, "peft-fp32", "all", "keep")),
        (cfg_id(M2, "merged-bf16", "active", "keep"), cfg_id(M0, "peft-fp32", "active", "keep")),
    }
    assert [s["config"] for s in skipped if s["rule"] == "model"] == [
        cfg_id(M2, "fused-bf16", "all", "drop")
    ]


def test_the_report_carries_the_m0_pair_of_a_variant(tmp_path: Path) -> None:
    rep = report(tmp_path)
    a, b = cfg_id(*CONFIGS[2]), cfg_id(*CONFIGS[0])
    assert any(r["a"] == a and r["b"] == b and r["rule"] == "model" for r in rows(rep, "pairs.csv"))
    assert {r["metric"] for r in rows(rep, "differences.csv") if (r["a"], r["b"]) == (a, b)} == set(
        S.METRICS
    )
    assert "time a/b" in rep.summary and any(p["a"] == a and p["b"] == b for p in rep.meta["pairs"])


def _batch_rows(values: Sequence[float], per_batch: int, cells: Sequence[str]) -> list[dict]:
    """Item rows where every item of frozen batch b has batch_fwd values[b]."""
    return [
        {"cell": c, "item_id": f"i{b}-{k}", "batch_index": b, "batch_fwd": v}
        for c in cells
        for b, v in enumerate(values)
        for k in range(per_batch)
    ]


def test_batch_forwards_interval_resamples_whole_batches() -> None:
    import numpy as np

    from dllm_planners.analysis import ft_es

    values, n_res, seed = [1.0, 2.0, 3.0, 4.0], 2000, 0
    rows = _batch_rows(values, 2, ["x"])
    got = S.cluster_ci(rows, {"x": 1.0}, "batch_forwards", n_resamples=n_res, seed=seed)
    # independent: 4 batch draws per resample (equal sizes: the per-item mean is the batch mean)
    idx = np.random.default_rng(seed).choice(4, size=(n_res, 4), replace=True)
    want = np.quantile(np.asarray(values)[idx].mean(axis=1), [0.025, 0.975])
    assert got == pytest.approx(tuple(want))
    # the item-level interval treats the 8 repeated values as 8 observations: it is narrower
    kw = {"cell_key": lambda r: r["cell"], "n_resamples": n_res, "seed": seed}
    item = ft_es.side_by_side(rows, ["x"], ["batch_forwards"], **kw)[0]
    assert item["x_ci_hi"] - item["x_ci_lo"] < got[1] - got[0]


def test_batch_forwards_paired_interval_uses_the_same_batch_draws() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    rows = _batch_rows(values, 2, ["a"]) + [
        {**r, "cell": "b", "batch_fwd": r["batch_fwd"] + 5.0} for r in _batch_rows(values, 2, ["a"])
    ]
    # b = a + 5 in every batch: the paired difference is -5 in every resample, whatever the draw
    lo, hi = S.cluster_ci(rows, {"a": 1.0, "b": -1.0}, "batch_forwards", n_resamples=500, seed=0)
    assert lo == pytest.approx(-5.0) and hi == pytest.approx(-5.0)
    # independent draws per side would not cancel
    lo_a, hi_a = S.cluster_ci(rows, {"a": 1.0}, "batch_forwards", n_resamples=500, seed=0)
    assert hi_a - lo_a > 0.5


def test_report_batch_forwards_ci_comes_from_the_batches(tmp_path: Path) -> None:
    ok = {k: {**v, "batch_fwd": 10} for k, v in default_outputs(1).items()}
    rep = report(tmp_path / "same", ok, passes=1)
    for r in (q for q in rows(rep, "quality.csv") if q["metric"] == "batch_forwards"):
        assert r["value"] == pytest.approx(10.0)
        assert r["ci_lo"] == pytest.approx(10.0) and r["ci_hi"] == pytest.approx(10.0)
    for d in (x for x in rows(rep, "differences.csv") if x["metric"] == "batch_forwards"):
        assert d["difference"] == pytest.approx(0.0)
        assert d["ci_lo"] == pytest.approx(0.0) and d["ci_hi"] == pytest.approx(0.0)
    # batch 0 = items a, b; batch 1 = item c: other batch values give an interval over batches
    mixed = {
        k: {**v, "batch_fwd": 4 if k[2] in ("a", "b") else 10}
        for k, v in default_outputs(1).items()
    }
    rep = report(tmp_path / "mixed", mixed, passes=1)
    q = next(r for r in rows(rep, "quality.csv") if r["metric"] == "batch_forwards")
    assert q["value"] == pytest.approx(6.0)  # per-item mean: (4 + 4 + 10) / 3
    assert (q["ci_lo"], q["ci_hi"]) == pytest.approx((4.0, 10.0))  # only 2 batches: 4, 6 or 10
    assert "batch_forwards" in rep.meta["bootstrap_clustered"]
    # other metrics keep their item-level interval
    nfe = next(r for r in rows(rep, "quality.csv") if r["metric"] == "nfe")
    assert nfe["ci_lo"] == nfe["ci_hi"] == 4.0


def test_speed_ratios_per_pass_and_mean(tmp_path: Path) -> None:
    m0, m2 = cfg_id(*CONFIGS[0]), cfg_id(*CONFIGS[1])
    elapsed = {(1, m0, 0): 3.0, (1, m0, 1): 1.0, (2, m0, 0): 5.0, (2, m0, 1): 1.0,
               (1, m2, 0): 6.0, (1, m2, 1): 2.0, (2, m2, 0): 2.0, (2, m2, 1): 1.0}  # fmt: skip
    rep = report(tmp_path, elapsed=elapsed)
    speed = {r["config_id"]: r for r in rows(rep, "speed.csv")}
    assert speed[m0]["reference_config"] == m0  # default: M0 peft-fp32 all/keep
    assert speed[m0]["total_s_p1"] == 4.0 and speed[m0]["total_s_p2"] == 6.0
    assert speed[m2]["s_per_sample_p1"] == pytest.approx(8.0 / 3)
    assert speed[m2]["ratio_to_reference_p1"] == pytest.approx(2.0)
    assert speed[m2]["ratio_to_reference_p2"] == pytest.approx(0.5)
    assert speed[m2]["total_s_mean"] == pytest.approx(5.5)
    assert speed[m2]["ratio_to_reference_mean"] == pytest.approx(5.5 / 5.0)
    assert speed[m2]["peak_mem_gib_p1"] == 2.5
    pair = [r for r in rows(rep, "pairs.csv") if r["rule"] == "model" and r["a"] == m2]
    assert [r["pass"] for r in pair] == [1, 2, "mean"]
    assert pair[0]["time_ratio"] == pytest.approx(2.0)
    assert pair[2]["time_ratio"] == pytest.approx(5.5 / 5.0)
    rep2 = report(tmp_path / "r", elapsed=elapsed, reference_config=m2)
    assert {r["config_id"]: r for r in rows(rep2, "speed.csv")}[m0]["ratio_to_reference_p1"] == 0.5


def test_quality_differences_identity_and_repeatability(tmp_path: Path) -> None:
    outputs = default_outputs()
    fused = cfg_id(*CONFIGS[2])
    # fused-bf16, pass 1: item b gets two 9s (wrong answer) and differs at position 2
    outputs[(1, fused, "b")] = {"prompt_ids": PROMPT, "gen": [7, 8, 9, 9, STOP]}
    # fused-bf16, pass 2: item c is cut by length (no stop) and differs from pass 1 at 1
    outputs[(2, fused, "c")] = {"prompt_ids": PROMPT, "gen": [7, 9, 8, 8], "stopped_by": "length",
                                "nfe_by_role": {"prefill": 1, "decode": 7}}  # fmt: skip
    rep = report(tmp_path, outputs)
    q = {(r["pass"], r["config_id"], r["metric"]): r for r in rows(rep, "quality.csv")}
    assert q[(1, fused, "accuracy")]["value"] == pytest.approx(2 / 3)
    assert q[(1, cfg_id(*CONFIGS[1]), "accuracy")]["value"] == 1.0
    assert q[(1, fused, "accuracy")]["n"] == 3
    # tokens per forward = content / nfe_total: 3/4 for the defaults
    assert q[(1, cfg_id(*CONFIGS[0]), "tpf_all_items")]["value"] == pytest.approx(0.75)
    assert q[(2, fused, "cap_hits")]["value"] == pytest.approx(1 / 3)
    assert q[(2, fused, "nfe")]["value"] == pytest.approx((4 + 4 + 8) / 3)
    for r in rows(rep, "quality.csv"):
        assert r["ci_lo"] <= r["value"] <= r["ci_hi"]
    d = {(r["rule"], r["pass"], r["metric"]): r for r in rows(rep, "differences.csv")}
    acc = d[("variant", 1, "accuracy")]
    assert acc["difference"] == pytest.approx(-1 / 3)
    assert (acc["a_only"], acc["b_only"], acc["n_paired"]) == (0, 1, 3)
    assert acc["n_resamples"] == 200 and acc["seed"] == 0
    pairs = {(r["rule"], r["pass"]): r for r in rows(rep, "pairs.csv")}
    v1 = pairs[("variant", 1)]
    assert (v1["identical_outputs"], v1["n_differ"], v1["first_diff_median"]) == (2, 1, 3)
    assert pairs[("policy", 1)]["identical_outputs"] == 3
    rep_rows = {r["config_id"]: r for r in rows(rep, "repeatability.csv")}
    r = rep_rows[fused]
    assert (r["identical_outputs"], r["n_differ"]) == (1, 2)  # b (pass 1 differs) and c
    assert rep_rows[cfg_id(*CONFIGS[0])]["identical_outputs_share"] == 1.0
    firsts = {(x["kind"], x["pass"], x["item_id"]): x["first_diff"]
              for x in rows(rep, "first_diff_items.csv")}  # fmt: skip
    assert firsts[("repeat", 2, "c")] == 1 and firsts[("repeat", 2, "b")] == 3
    assert "## Speed" in rep.summary and "Repeatability" in rep.summary


def test_reference_run_identity(tmp_path: Path) -> None:
    run_dir = tmp_path / "bench-run"
    for item, gen in (("a", [7, 8, 9, STOP]), ("b", [7, 0, STOP])):
        d = run_dir / "samples" / item
        d.mkdir(parents=True)
        (d / "result.json").write_text(
            json.dumps({"sample_id": item, "prompt_ids": PROMPT, "output_ids": gen}),
            encoding="utf-8",
        )
    rep = report(tmp_path, passes=1, reference_run=run_dir)
    ref = rows(rep, "reference_run.csv")
    assert len(ref) == len(CONFIGS)
    assert all(r["n_paired"] == 2 and r["identical_prompts"] == 2 for r in ref)
    assert all(r["identical_outputs"] == 1 and r["first_diff_min"] == 1 for r in ref)
    assert rep.meta["reference_run"]["n_timed_items_missing"] == 1
    with pytest.raises(S.SpeedReportError, match="samples"):
        report(tmp_path / "x", passes=1, reference_run=tmp_path / "nowhere")


def test_write_report_writes_every_table(tmp_path: Path) -> None:
    rep = report(tmp_path)
    S.write_report(rep, tmp_path / "out", {"kind": "speed-report"})
    names = {p.name for p in (tmp_path / "out").iterdir()}
    assert {*rep.tables, "summary.md", "manifest.json"} == names


# --- script ---------------------------------------------------------------------------------------


def _script():
    spec = importlib.util.spec_from_file_location(
        "_speed_report", ROOT / "scripts" / "speed_report.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_refuses_a_non_mgsm_dataset_and_writes_nothing(tmp_path: Path, capsys) -> None:
    path = write_timing(tmp_path / "b32.csv", CONFIGS, BATCHES, default_outputs(), passes=1)
    flores = ROOT / "datasets" / "ifeval-v1-main.jsonl"
    rc = _script().main(
        ["--timing", str(path), "--dataset", str(flores), "--out-dir", str(tmp_path / "out")]
    )
    assert rc == 1
    assert "refused" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def _mgsm_run(tmp_path: Path, spec: Mapping[str, Any]) -> S.TimingRun:
    path = write_timing(
        tmp_path / "b32.csv", CONFIGS, BATCHES, default_outputs(), passes=1, extra={"spec": spec}
    )
    return S.load_timing(path)


def _no_spec(_recorded: str) -> Path | None:
    return None


def _never(_path: Path, _sha: str) -> dict[str, list[str]]:
    raise AssertionError("the spec's cell ids must not be consulted")


def test_dataset_identity_uses_the_recorded_dataset_sha() -> None:
    spec = {"path": "x.yaml", "spec_sha": "s", "dataset_name": "d", "dataset_sha256": "aa"}
    ok = S.check_dataset_identity(spec, "aa", find_spec=_no_spec, spec_cell_ids=_never)
    assert "recorded by the timing job" in ok
    with pytest.raises(S.SpeedReportError, match="not the one the timing job scored"):
        S.check_dataset_identity(spec, "bb", find_spec=_no_spec, spec_cell_ids=_never)


def test_dataset_identity_of_an_older_manifest_goes_through_the_cell_ids(tmp_path: Path) -> None:
    spec_file = tmp_path / "spec.yaml"
    spec_file.write_text("name: x\n", encoding="utf-8")
    spec = {"path": "spec.yaml", "spec_sha": S.sha256_file(spec_file)}
    recorded = {"m": "id-aa"}
    seen: list[tuple[Path, str]] = []

    def cell_ids(path: Path, sha: str) -> dict[str, list[str]]:
        """A cell id hashes the dataset sha: the fake derives it the same way."""
        seen.append((path, sha))
        return {"m": [f"id-{sha}", f"id-{sha}-other"], "other": ["z"]}

    def find(recorded_path: str) -> Path | None:
        return spec_file if recorded_path == "spec.yaml" else None

    def check(sha: str, **kw: Any) -> str:
        args: dict[str, Any] = {"find_spec": find, "spec_cell_ids": cell_ids} | kw
        return S.check_dataset_identity(spec, sha, recorded_cell_ids=recorded, **args)

    ok = check("aa")
    assert "cell ids recorded by the timing job" in ok
    assert seen == [(spec_file, "aa")]  # derived with the candidate dataset's sha
    # an edited dataset (a gold answer and its metadata changed, the spec file untouched): the
    # cell ids derived with its sha are not the recorded ones
    with pytest.raises(S.SpeedReportError, match="not the dataset of the timing run"):
        check("bb")
    # a recorded model the spec has no cell for
    with pytest.raises(S.SpeedReportError, match="not the dataset of the timing run"):
        S.check_dataset_identity(
            spec, "aa", find_spec=find, spec_cell_ids=cell_ids, recorded_cell_ids={"gone": "x"}
        )
    # no cell ids recorded
    for none in (None, {}):
        with pytest.raises(S.SpeedReportError, match="no cell ids"):
            S.check_dataset_identity(
                spec, "aa", find_spec=find, spec_cell_ids=cell_ids, recorded_cell_ids=none
            )
    # the spec file is gone
    with pytest.raises(S.SpeedReportError, match="not available"):
        check("aa", find_spec=_no_spec)
    # the spec file changed since the job ran
    spec_file.write_text("name: y\n", encoding="utf-8")
    with pytest.raises(S.SpeedReportError, match="not the spec it ran"):
        check("aa")
    # nothing recorded to check against
    for record in ({"path": "spec.yaml"}, None):
        with pytest.raises(S.SpeedReportError, match="neither a dataset sha256 nor a spec"):
            S.check_dataset_identity(
                record, "aa", find_spec=find, spec_cell_ids=_never, recorded_cell_ids=recorded
            )


MGSM = ROOT / "datasets" / "mgsm-cot-0shot-v1-main.jsonl"


@pytest.mark.skipif(not MGSM.is_file(), reason="the MGSM dataset is absent")
def test_script_checks_the_dataset_against_the_manifest(tmp_path: Path) -> None:
    mod = _script()
    sha = S.sha256_file(MGSM)
    good = {"path": "none.yaml", "spec_sha": "s", "dataset_name": "m", "dataset_sha256": sha}
    answers, record = mod._check_dataset(MGSM, _mgsm_run(tmp_path / "good", good))
    assert answers and record["sha256"] == sha
    assert "recorded by the timing job" in record["spec_check"]
    bad = {**good, "dataset_sha256": "0" * 64}  # a revised dataset: same ids, other gold answers
    with pytest.raises(S.SpeedReportError, match="not the one the timing job scored"):
        mod._check_dataset(MGSM, _mgsm_run(tmp_path / "bad", bad))
    old = {"path": str(tmp_path / "missing.yaml"), "spec_sha": "s"}  # no dataset sha, no spec
    with pytest.raises(S.SpeedReportError, match="cannot be verified"):
        mod._check_dataset(MGSM, _mgsm_run(tmp_path / "old", old))


PHASE2_SPEC = ROOT / "configs" / "experiments" / "ft-es-c1-mgsm-es.yaml"


@pytest.mark.skipif(
    not (MGSM.is_file() and PHASE2_SPEC.is_file()), reason="the MGSM dataset or spec is absent"
)
def test_script_cell_ids_follow_the_dataset_sha() -> None:
    mod = _script()
    sha = S.sha256_file(MGSM)
    ids = mod._spec_cell_ids(PHASE2_SPEC, sha)
    assert ids[M0] and ids[M2]
    other = mod._spec_cell_ids(PHASE2_SPEC, "0" * 64)  # an edited dataset
    for model in (M0, M2):
        assert not set(ids[model]) & set(other[model])


def _provenance(**revisions: str) -> dict[str, Any]:
    return {
        "provenance": {
            "models": {m: {"hf_id": f"org/{m}", "revision": rev} for m, rev in revisions.items()}
        }
    }


class _FakeTokenizer:
    def decode(self, ids: Sequence[int], clean_up_tokenization_spaces: bool = False) -> str:
        return " ".join(map(str, ids))


def _tokenizer_run(tmp_path: Path, extra: Mapping[str, Any]) -> S.TimingRun:
    path = write_timing(
        tmp_path / "t.csv", CONFIGS, BATCHES, default_outputs(1), passes=1, extra=extra
    )
    return S.load_timing(path)


def test_decoder_loads_the_recorded_tokenizer_and_refuses_another_revision(
    tmp_path: Path,
) -> None:
    mod = _script()
    entries = {m: {"hf_id": f"org/{m}", "revision": "r1"} for m in (M0, M2)}
    loads: list[str] = []

    def load(model: str, entry: Mapping[str, Any]) -> _FakeTokenizer:
        loads.append(model)
        return _FakeTokenizer()

    ok = _tokenizer_run(tmp_path / "ok", _provenance(**{M0: "r1", M2: "r1"}))
    decode = mod._decoder(ok, get_entry=entries.__getitem__, load=load)
    assert decode(M0, [1, 2]) == "1 2" and decode(M0, [3]) == "3"
    assert loads == [M0]  # one load per (hf_id, revision), the recorded one

    # the registry moved to another revision since the job ran: refused before any load
    entries[M2] = {"hf_id": f"org/{M2}", "revision": "r2"}
    loads.clear()
    with pytest.raises(S.SpeedReportError, match="registry now names"):
        mod._decoder(ok, get_entry=entries.__getitem__, load=load)
    assert loads == []
    # another model id, same revision
    entries[M2] = {"hf_id": "org/other", "revision": "r1"}
    with pytest.raises(S.SpeedReportError, match="registry now names"):
        mod._decoder(ok, get_entry=entries.__getitem__, load=load)

    # a manifest without the recorded identity cannot be verified
    entries[M2] = {"hf_id": f"org/{M2}", "revision": "r1"}
    for extra in ({}, _provenance(**{M0: "r1"})):
        run = _tokenizer_run(tmp_path / f"n{len(extra)}", extra)
        with pytest.raises(S.SpeedReportError, match="records no model id and revision"):
            mod._decoder(run, get_entry=entries.__getitem__, load=load)


def test_decoder_uses_the_entry_it_validated_even_if_the_registry_changes_mid_run(
    tmp_path: Path,
) -> None:
    mod = _script()
    lookups: list[str] = []
    registry = {m: {"hf_id": f"org/{m}", "revision": "r1"} for m in (M0, M2)}

    def get_entry(model: str) -> Mapping[str, Any]:
        lookups.append(model)
        return registry[model]

    loaded: list[tuple[str, str]] = []

    class _Tok:
        def __init__(self, revision: str) -> None:
            self.revision = revision

        def decode(self, ids: Sequence[int], clean_up_tokenization_spaces: bool = False) -> str:
            return f"{self.revision}:" + " ".join(map(str, ids))

    def load(model: str, entry: Mapping[str, Any]) -> _Tok:
        loaded.append((model, entry["revision"]))
        return _Tok(entry["revision"])

    run = _tokenizer_run(tmp_path, _provenance(**{M0: "r1", M2: "r1"}))
    decode = mod._decoder(run, get_entry=get_entry, load=load)
    n = len(lookups)
    assert n == 2  # one lookup per model, none per item
    # the registry now names another revision for both models: decoding keeps the validated one
    for m in (M0, M2):
        registry[m] = {"hf_id": f"org/{m}", "revision": "r2"}
    assert decode(M0, [1]) == "r1:1" and decode(M2, [2]) == "r1:2" and decode(M0, [3]) == "r1:3"
    assert len(lookups) == n  # decoding never looks the registry up again
    assert loaded == [(M0, "r1"), (M2, "r1")]  # each tokenizer loaded once, from its entry


# --- checkpoint 1 reproduction --------------------------------------------------------------------

RUNS = ROOT / "runs"
CP1_RUNS = {
    M0: RUNS / "ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ptau0.9-b32-s0",
    M2: RUNS / "ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b32-s0",
}
CP1_TABLES = ROOT / "results" / "ft-es" / "checkpoint-1" / "tables" / "report-20261205T183436Z"
DATASET = ROOT / "datasets" / "mgsm-cot-0shot-v1-main.jsonl"


def recorded_inputs(dataset: Path, models: Sequence[str]) -> dict[str, Any]:
    """The `spec` (with the dataset's sha256) and `provenance.models` a current timing manifest
    records, for the models' registry entries."""
    from dllm_planners.models.registry import get_entry

    return {
        "spec": {
            "path": "configs/experiments/none.yaml",
            "name": "x",
            "spec_sha": "s",
            "dataset_name": dataset.stem,
            "dataset_sha256": S.sha256_file(dataset),
        },
        "provenance": {
            "models": {m: {k: get_entry(m).get(k) for k in ("hf_id", "revision")} for m in models}
        },
    }


def timing_from_runs(out: Path, runs: Mapping[str, Path], passes: int = 1) -> Path:
    """A timing output (CSV, manifest, JSONLs) synthesised from stored bench runs: the frozen
    batches and slots from `totals.batch`, prompt + output ids, the row's NFE by role and batch
    counters, and the batch time as wall_s x batch size."""
    results: dict[str, dict[str, dict[str, Any]]] = {}
    for model, run_dir in runs.items():
        results[model] = {
            p.name: json.loads((p / "result.json").read_text(encoding="utf-8"))
            for p in sorted((run_dir / "samples").iterdir())
        }
    first = next(iter(results.values()))
    slots: dict[int, list[tuple[int, str]]] = {}
    for item, r in first.items():
        b = r["totals"]["batch"]
        slots.setdefault(b["batch_index"], []).append((b["slot"], item))
    batches = [[i for _, i in sorted(slots[b])] for b in sorted(slots)]
    configs = [(m, "peft-fp32", "all", "keep") for m in runs]
    outputs, elapsed = {}, {}
    for model, res in results.items():
        cid = cfg_id(model)
        for b, batch in enumerate(batches):
            for item in batch:
                r = res[item]
                t, bb = r["totals"], r["totals"]["batch"]
                assert bb["batch_index"] == b, "the runs must share the frozen batches"
                for p in range(1, passes + 1):
                    outputs[(p, cid, item)] = {
                        "prompt_ids": r["prompt_ids"],
                        "gen": r["output_ids"],
                        "stopped_by": r["stopped_by"],
                        "nfe_by_role": t["nfe_by_role"],
                        "tokens_processed": round(
                            t["tokens_processed_per_token"] * t["n_generated"]
                        ),
                        "batch_fwd": bb["batch_fwd"],
                        "row_present_fwd": bb["row_present_fwd"],
                        "row_active_fwd": bb["row_active_fwd"],
                    }
                    elapsed[(p, cid, b)] = t["wall_s"] * bb["batch_size"]
    return write_timing(
        out, configs, batches, outputs, passes=passes, elapsed=elapsed,
        extra=recorded_inputs(DATASET, runs),
    )  # fmt: skip


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _cp1_ready() -> bool:
    if not all((d / "samples").is_dir() for d in CP1_RUNS.values()) or not DATASET.is_file():
        return False
    try:
        from dllm_planners.models.registry import get_entry
        from dllm_planners.runs.config import default_tokenizer_loader

        default_tokenizer_loader(M0, get_entry(M0))
    except Exception:  # noqa: BLE001 - no local tokenizer: skip
        return False
    return True


@pytest.mark.skipif(not _cp1_ready(), reason="checkpoint 1 run dirs or the tokenizer are absent")
def test_reproduces_checkpoint_1_mgsm_es_m0_m2(tmp_path: Path) -> None:
    timing = timing_from_runs(tmp_path / "cp1.csv", CP1_RUNS, passes=2)
    out = tmp_path / "out"
    mod = _script()
    rc = mod.main(
        ["--timing", str(timing), "--dataset", str(DATASET), "--out-dir", str(out),
         "--reference-run", str(CP1_RUNS[M2])]
    )  # fmt: skip
    assert rc == 0
    quality = _csv(out / "quality.csv")
    side = {r["metric"]: r for r in _csv(CP1_TABLES / "mgsm-es_side_by_side.csv")}
    empty = {
        r["cell"]: r for r in _csv(CP1_TABLES / "mgsm-es_empty_outputs.csv") if r["kind"] == "arm"
    }
    for model, arm in ((M0, "M0"), (M2, "M2")):
        got = {
            r["metric"]: r for r in quality if r["pass"] == "1" and r["config_id"] == cfg_id(model)
        }
        for metric in ("accuracy", "nfe", "cap_hits", "empty", "content_tokens", "batch_forwards"):
            want = side[metric]
            for ours, theirs in (
                ("value", arm),
                ("ci_lo", f"{arm}_ci_lo"),
                ("ci_hi", f"{arm}_ci_hi"),
            ):
                if metric == "batch_forwards" and ours != "value":
                    continue  # checkpoint 1 resamples items; here whole frozen batches (below)
                assert float(got[metric][ours]) == float(want[theirs]), (arm, metric, ours)
            if metric == "batch_forwards":
                lo, hi = float(got[metric]["ci_lo"]), float(got[metric]["ci_hi"])
                assert lo <= float(got[metric]["value"]) <= hi
                assert (lo, hi) != (float(want[f"{arm}_ci_lo"]), float(want[f"{arm}_ci_hi"]))
            assert got[metric]["n"] == want[f"{arm}_n"] == "200"
        e = empty[arm]
        for ours, theirs in (("value", "tpf_all_items"), ("ci_lo", "tpf_all_items_ci_lo"),
                             ("ci_hi", "tpf_all_items_ci_hi")):  # fmt: skip
            assert float(got["tpf_all_items"][ours]) == float(e[theirs]), (arm, ours)
    diffs = {
        r["metric"]: r
        for r in _csv(CP1_TABLES / "mgsm-es_differences.csv")
        if r["comparison"] == "M2 - M0"
    }
    ours = {
        r["metric"]: r
        for r in _csv(out / "differences.csv")
        if r["rule"] == "model" and r["pass"] == "1"
    }
    for metric in ("accuracy", "nfe", "cap_hits", "content_tokens", "batch_forwards"):
        for k in ("difference", "ci_lo", "ci_hi"):
            if metric == "batch_forwards" and k != "difference":
                continue  # cluster bootstrap over the frozen batches, not checkpoint 1's items
            assert float(ours[metric][k]) == float(diffs[metric][k]), (metric, k)
        assert ours[metric]["a_only"] == diffs[metric]["a_only"]
    tpf_diff = next(
        r for r in _csv(CP1_TABLES / "mgsm-es_empty_outputs.csv") if r["comparison"] == "M2 - M0"
    )
    assert float(ours["tpf_all_items"]["difference"]) == float(tpf_diff["tpf_all_items_difference"])
    assert float(ours["tpf_all_items"]["ci_lo"]) == float(tpf_diff["tpf_all_items_ci_lo"])
    # identity: checkpoint 1's agreement table has 0 identical output ids for M0 vs M2
    pair = next(r for r in _csv(out / "pairs.csv") if r["rule"] == "model" and r["pass"] == "1")
    assert pair["identical_outputs"] == "0" and pair["n_paired"] == "200"
    # the synthetic pass 2 is a copy: identical; M2 against its own bench run: identical
    assert all(r["identical_outputs"] == "200" for r in _csv(out / "repeatability.csv"))
    ref = {r["config_id"]: r for r in _csv(out / "reference_run.csv") if r["pass"] == "1"}
    assert ref[cfg_id(M2)]["identical_outputs"] == "200"
    assert ref[cfg_id(M2)]["identical_prompts"] == "200"
    assert ref[cfg_id(M0)]["identical_outputs"] == "0"
