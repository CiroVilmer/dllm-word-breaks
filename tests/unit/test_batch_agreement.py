"""Batch-vs-batch-1 agreement (check d): analysis/batch_agreement.py and its CLI, on fake inputs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from dllm_planners.analysis.batch_agreement import (
    agreement,
    compare,
    keep_vs_drop,
    load_source,
    replicate,
)
from dllm_planners.trace.manifest import SCHEMA_VERSION


def speed_json(
    path: Path, scope: str, batches, outputs, *, repeats=1, model="m", prompt_lens=None, **extra
):
    """A minimal timing file of speed/dllm.py or speed/ar.py: `outputs` maps id -> ids, or
    (id, repeat) -> ids to make repeats differ."""
    per_batch = []
    for rep in range(repeats):
        for ids in batches:
            rows = [outputs.get((i, rep), outputs.get(i)) for i in ids]
            entry = {"repeat": rep, "ids": list(ids), "wall_s": 1.0, "output_ids": rows}
            if prompt_lens is not None:
                entry["prompt_lens"] = [prompt_lens[i] for i in ids]
            per_batch.append(entry)
    data = {
        "scope": scope,
        "batch": max(len(b) for b in batches),
        "batch_requested": max(len(b) for b in batches),
        "batches": batches,
        "repeats": repeats,
        "per_batch": per_batch,
        **({"model": model} if model is not None else {}),
        **extra,
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def run_dir(
    path: Path,
    outputs,
    *,
    fwds=None,
    paradigm="block-diffusion",
    engine=None,
    key="m",
    extra=None,
    regime_extra=None,
):
    """A minimal run directory: manifest.json plus samples/<id>/result.json with generated-only
    output_ids and one token row each (reveal_fwd from `fwds`). `extra` adds manifest keys,
    `regime_extra` regime keys."""
    regime = {**({} if engine is None else {"engine": engine}), **(regime_extra or {})}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "model": {"key": key, "paradigm": paradigm},
        "regime": regime,
        **(extra or {}),
    }
    path.mkdir(parents=True)
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    batch_of = {}
    if engine is not None and engine.get("name") == "batched":
        batch_of = {i: len(b) for b in engine["batches"] for i in b}
    for item, ids in outputs.items():
        rows = [
            {"pos": 10 + k, "id": t, "reveal_fwd": (fwds or {}).get(item, list(range(len(ids))))[k]}
            for k, t in enumerate(ids)
        ]
        totals = {"n_generated": len(ids)}
        if item in batch_of:
            totals["batch"] = {"batch_size": batch_of[item]}
        result = {
            "schema_version": SCHEMA_VERSION,
            "sample_id": item,
            "prompt_ids": [1, 2, 3],
            "output_ids": list(ids),
            "tokens": rows,
            "totals": totals,
        }
        sample = path / "samples" / item
        sample.mkdir(parents=True)
        (sample / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return path


def test_identical_outputs_share_one():
    ref = {"a": [1, 2, 3], "b": [4, 5]}
    out = agreement(ref, {"a": [1, 2, 3], "b": [4, 5]})
    assert out["n_items"] == 2 and out["n_identical"] == 2
    assert out["share_identical"] == 1.0
    assert out["first_diff_token"] == {"a": None, "b": None}
    assert out["median_first_diff"] is None


def test_first_diff_token_index():
    ref = {"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8], "d": [9]}
    other = {"a": [1, 9, 3], "b": [4, 5, 6], "c": [7, 8, 0], "d": [0]}
    out = agreement(ref, other)
    # c: other is longer, a pure length difference -> index of the first missing token (2)
    assert out["first_diff_token"] == {"a": 1, "b": None, "c": 2, "d": 0}
    assert out["n_identical"] == 1 and out["share_identical"] == 0.25
    assert out["median_first_diff"] == 1  # median of [1, 2, 0]
    # reference longer than other: still the index of the first missing token
    assert agreement({"x": [1, 2, 3]}, {"x": [1]})["first_diff_token"] == {"x": 1}


def test_refuses_different_item_sets():
    with pytest.raises(ValueError, match=r"only in reference: \['b'\].*only in other: \['c'\]"):
        agreement({"a": [1], "b": [2]}, {"a": [1], "c": [2]})
    with pytest.raises(ValueError, match="no item"):
        agreement({}, {})


def test_dllm_first_diff_forward_from_traces(tmp_path):
    engine1 = {"name": "batched", "batch_size": 1, "batches": [["a"], ["b"]]}
    engine2 = {"name": "batched", "batch_size": 2, "batches": [["a", "b"]]}
    ref = run_dir(tmp_path / "b1", {"a": [1, 2, 3], "b": [4, 5]}, engine=engine1)
    other = run_dir(
        tmp_path / "b2",
        {"a": [1, 7, 3], "b": [4, 5]},
        fwds={"a": [3, 9, 12], "b": [3, 4]},
        engine=engine2,
    )
    report = compare(load_source(ref), load_source(other))
    assert report["first_diff_token"] == {"a": 1, "b": None}
    # the batch forward index of the first differing token, read on the OTHER side
    assert report["first_diff_fwd"] == {"a": 9, "b": None}
    assert report["reference"]["batch"] == 1 and report["other"]["batch"] == 2
    assert report["n_identical"] == 1


def test_first_diff_fwd_none_past_the_other_end(tmp_path):
    engine = {"name": "batched", "batch_size": 2, "batches": [["a", "b"]]}
    ref = run_dir(tmp_path / "r", {"a": [1, 2, 3], "b": [4]}, engine={**engine, "batch_size": 1})
    other = run_dir(tmp_path / "o", {"a": [1, 2], "b": [4]}, engine=engine)
    report = compare(load_source(ref), load_source(other))
    assert report["first_diff_token"]["a"] == 2
    assert report["first_diff_fwd"]["a"] is None  # the other side has no token there


def test_no_first_diff_fwd_for_unbatched_or_speed_other(tmp_path):
    # a loop-engine run directory (decode() or the AR trace loop) is not a batch decoder
    loop = run_dir(tmp_path / "loop", {"a": [1, 2]})
    assert load_source(loop).batch == 1  # loaded: one sample per decode call
    engine = {"name": "batched", "batch_size": 2, "batches": [["a"]]}
    batched = run_dir(tmp_path / "b", {"a": [1, 3]}, engine=engine)
    with pytest.raises(ValueError, match="not a batch decoder"):
        compare(load_source(loop), load_source(batched))
    with pytest.raises(ValueError, match="not a batch decoder"):
        compare(load_source(batched), load_source(loop))
    s1 = speed_json(tmp_path / "s1.json", "dllm-batched", [["a"]], {"a": [1, 2]})
    s2 = speed_json(tmp_path / "s2.json", "dllm-batched", [["a"]], {"a": [1, 3]})
    assert compare(load_source(s1), load_source(s2))["first_diff_fwd"] is None


DLLM_SETTINGS = {
    "max_new_tokens": 64,
    "selection": "threshold",
    "tau": 0.9,
    "dtype": "bfloat16",
    "revision": "r" * 40,
    "stop_ids": [151645],
    "block_cache": True,
    "small_block": 8,
}


def test_refuses_tau_mismatch(tmp_path):
    a = speed_json(tmp_path / "a.json", "dllm-batched", [["a"]], {"a": [1]}, **DLLM_SETTINGS)
    b = speed_json(
        tmp_path / "b.json", "dllm-batched", [["a"]], {"a": [1]}, **{**DLLM_SETTINGS, "tau": 0.7}
    )
    with pytest.raises(ValueError, match=r"different settings \(planner\).*0\.9.*0\.7"):
        compare(load_source(a), load_source(b))


def test_refuses_max_new_tokens_mismatch(tmp_path):
    a = speed_json(tmp_path / "a.json", "ar-only", [["a"]], {"a": [1]}, max_new_tokens=64)
    b = speed_json(tmp_path / "b.json", "ar-only", [["a"]], {"a": [1]}, max_new_tokens=128)
    with pytest.raises(ValueError, match=r"different settings \(max_new_tokens\)"):
        compare(load_source(a), load_source(b))


def test_refuses_fixed_length_mismatch(tmp_path):
    a = speed_json(tmp_path / "a.json", "ar-only", [["a"]], {"a": [1]}, fixed_length=False)
    b = speed_json(tmp_path / "b.json", "ar-only", [["a"]], {"a": [1]}, fixed_length=True)
    with pytest.raises(ValueError, match=r"different settings \(fixed_length\)"):
        compare(load_source(a), load_source(b))


def test_no_cache_files_compare_and_mixed_cache_is_refused(tmp_path):
    """Check (d)'s no-block-cache diagnostic: B=1 and B=8 both without the cache compare; a
    no-cache side against a cached side is refused (block_cache is a compared setting)."""
    off = {**DLLM_SETTINGS, "block_cache": False, "diagnostic": "no-block-cache (check d)"}
    one = speed_json(
        tmp_path / "1.json", "dllm-batched", [["a"], ["b"]], {"a": [1], "b": [2]}, **off
    )
    eight = speed_json(
        tmp_path / "8.json", "dllm-batched", [["a", "b"]], {"a": [1], "b": [3]}, **off
    )
    report = compare(load_source(one), load_source(eight))
    assert report["n_items"] == 2 and "block_cache" in report["settings_compared"]
    on = speed_json(
        tmp_path / "on.json", "dllm-batched", [["a", "b"]], {"a": [1], "b": [3]}, **DLLM_SETTINGS
    )
    with pytest.raises(ValueError, match=r"different settings \(block_cache\)"):
        compare(load_source(one), load_source(on))
    with pytest.raises(ValueError, match=r"different settings \(block_cache\)"):
        compare(load_source(on), load_source(one))


def test_accepts_keep_vs_drop(tmp_path):
    keep = {**DLLM_SETTINGS, "finished_rows": "keep"}
    drop = {**DLLM_SETTINGS, "finished_rows": "drop"}
    a = speed_json(tmp_path / "a.json", "dllm-batched", [["a"]], {"a": [1]}, **keep)
    b = speed_json(tmp_path / "b.json", "dllm-batched", [["a"]], {"a": [1]}, **drop)
    report = compare(load_source(a), load_source(b))
    assert report["n_identical"] == 1 and "finished_rows" not in report["settings_compared"]
    assert report["other"]["settings"]["finished_rows"] == "drop"  # echoed, not compared
    assert report["notes"] == []


def _finished_rows_pair(tmp_path, batch_ref, rows_ref, batch_other, rows_other):
    """Two dllm timing files over items a, b with the given realized batch sizes (1 or 2)."""

    def side(name, batch, rows):
        batches = [["a", "b"]] if batch == 2 else [["a"], ["b"]]
        return speed_json(
            tmp_path / name,
            "dllm-batched",
            batches,
            {"a": [1], "b": [2]},
            **{**DLLM_SETTINGS, "finished_rows": rows},
        )

    return (
        load_source(side("ref.json", batch_ref, rows_ref)),
        load_source(side("other.json", batch_other, rows_other)),
    )


@pytest.mark.parametrize(("batch_other", "rows_ref"), [(2, "keep"), (2, "drop"), (1, "keep")])
def test_keep_vs_drop_accepted_with_b1_reference(tmp_path, batch_other, rows_ref):
    other_rows = "drop" if rows_ref == "keep" else "keep"
    ref, other = _finished_rows_pair(tmp_path, 1, rows_ref, batch_other, other_rows)
    assert compare(ref, other)["n_identical"] == 2


def test_keep_vs_drop_refused_when_the_reference_is_not_the_b1_side(tmp_path):
    ref, other = _finished_rows_pair(tmp_path, 2, "keep", 1, "drop")
    with pytest.raises(
        ValueError, match=r"reference side must be the B = 1 side.*batch 2.*batch 1"
    ):
        compare(ref, other)


def test_keep_vs_drop_refused_when_neither_side_is_b1(tmp_path):
    ref, other = _finished_rows_pair(tmp_path, 2, "keep", 2, "drop")
    with pytest.raises(ValueError, match=r"only when one side is at B = 1.*batch 2.*batch 2"):
        compare(ref, other)


def test_equal_finished_rows_at_b_gt_1_are_compared(tmp_path):
    ref, other = _finished_rows_pair(tmp_path, 2, "keep", 2, "keep")
    assert compare(ref, other)["n_identical"] == 2


def test_keep_vs_drop_refused_for_run_dirs_too(tmp_path):
    engine = {"name": "batched", "block_cache": True, "small_block": 8}
    outs = {"a": [1], "b": [2]}
    ref = run_dir(
        tmp_path / "ref",
        outs,
        engine={**engine, "finished_rows": "keep", "batch_size": 2, "batches": [["a", "b"]]},
    )
    other = run_dir(
        tmp_path / "other",
        outs,
        engine={
            **engine,
            "finished_rows": "drop",
            "batch_size": 1,
            "batches": [["a"], ["b"]],
        },
    )
    with pytest.raises(ValueError, match="reference side must be the B = 1 side"):
        compare(load_source(ref), load_source(other))


# --- keep-vs-drop mode (the smoke's drop sensitivity row; never check d) ----------------------


def _kd_side(tmp_path, name, rows, outputs, *, batches=(("a", "b"),), **overrides):
    return load_source(
        speed_json(
            tmp_path / name,
            "dllm-batched",
            [list(b) for b in batches],
            outputs,
            **{**DLLM_SETTINGS, **({} if rows is None else {"finished_rows": rows}), **overrides},
        )
    )


def test_keep_vs_drop_accepted_and_labelled(tmp_path):
    ref = _kd_side(tmp_path, "keep.json", "keep", {"a": [1, 2, 3], "b": [4, 5]})
    other = _kd_side(tmp_path, "drop.json", "drop", {"a": [1, 9, 3], "b": [4, 5]})
    report = keep_vs_drop(ref, other)
    assert report["comparison"] == "keep-vs-drop"
    assert (report["reference_batch"], report["other_batch"]) == (2, 2)
    assert report["n_items"] == 2 and report["n_identical"] == 1
    assert report["share_identical"] == 0.5
    assert report["first_diff_token"] == {"a": 1, "b": None}
    assert report["median_first_diff"] == 1
    assert report["reference"]["settings"]["finished_rows"] == "keep"
    assert report["other"]["settings"]["finished_rows"] == "drop"
    assert "finished_rows" not in report["settings_compared"]
    assert "comparison" not in compare(
        ref, _kd_side(tmp_path, "k2.json", "keep", {"a": [1], "b": [2]})
    )


def test_keep_vs_drop_accepts_a_batched_run_dir_keep_side(tmp_path):
    engine = {
        "name": "batched",
        "block_cache": True,
        "small_block": 8,
        "finished_rows": "keep",
        "batch_size": 2,
        "batches": [["a", "b"]],
    }
    ref = load_source(run_dir(tmp_path / "keep", {"a": [1, 2], "b": [3]}, engine=engine))
    other = _kd_side(tmp_path, "drop.json", "drop", {"a": [1, 2], "b": [3]})
    report = keep_vs_drop(ref, other)
    assert report["comparison"] == "keep-vs-drop" and report["n_identical"] == 2
    assert report["notes"]  # run dir against a timing file: the equivalence note


@pytest.mark.parametrize("swap", [False, True], ids=["ref-b2", "ref-b1"])
def test_keep_vs_drop_refuses_a_different_realized_batch(tmp_path, swap):
    outs = {"a": [1], "b": [2]}
    two = _kd_side(tmp_path, "two.json", "keep", outs)
    one = _kd_side(tmp_path, "one.json", "drop", outs, batches=(("a",), ("b",)))
    if swap:
        two = _kd_side(tmp_path, "two2.json", "drop", outs)
        one = _kd_side(tmp_path, "one2.json", "keep", outs, batches=(("a",), ("b",)))
    with pytest.raises(ValueError, match=r"same realized batch size.*reference.*other"):
        keep_vs_drop(two, one) if not swap else keep_vs_drop(one, two)


def test_keep_vs_drop_refuses_another_differing_setting(tmp_path):
    outs = {"a": [1], "b": [2]}
    ref = _kd_side(tmp_path, "k.json", "keep", outs)
    other = _kd_side(tmp_path, "d.json", "drop", outs, tau=0.7)
    with pytest.raises(ValueError, match=r"different settings \(planner\)"):
        keep_vs_drop(ref, other)
    other = _kd_side(tmp_path, "d2.json", "drop", outs, block_cache=False)
    with pytest.raises(ValueError, match=r"different settings \(block_cache\)"):
        keep_vs_drop(ref, other)


@pytest.mark.parametrize(
    ("ref_rows", "other_rows", "match"),
    [
        ("drop", "keep", r"reference must be 'keep' and other 'drop'"),
        ("keep", "keep", r"reference must be 'keep' and other 'drop'"),
        ("drop", "drop", r"reference must be 'keep' and other 'drop'"),
        (None, "drop", r"record finished_rows"),
        ("keep", None, r"record finished_rows"),
    ],
    ids=["reversed", "both-keep", "both-drop", "ref-missing", "other-missing"],
)
def test_keep_vs_drop_refuses_wrong_roles(tmp_path, ref_rows, other_rows, match):
    outs = {"a": [1], "b": [2]}
    ref = _kd_side(tmp_path, "r.json", ref_rows, outs)
    other = _kd_side(tmp_path, "o.json", other_rows, outs)
    with pytest.raises(ValueError, match=match):
        keep_vs_drop(ref, other)


def test_keep_vs_drop_refuses_an_ar_side_and_a_loop_run(tmp_path):
    outs = {"a": [1], "b": [2]}
    dllm_keep = _kd_side(tmp_path, "k.json", "keep", outs)
    ar = load_source(
        speed_json(tmp_path / "ar.json", "ar-only", [["a", "b"]], outs, finished_rows="drop")
    )
    with pytest.raises(ValueError, match="different kinds of model"):
        keep_vs_drop(dllm_keep, ar)
    ar_keep = load_source(
        speed_json(tmp_path / "ark.json", "ar-only", [["a", "b"]], outs, finished_rows="keep")
    )
    with pytest.raises(ValueError, match="both sides must be Fast-dLLM v2 batched"):
        keep_vs_drop(ar_keep, ar)
    ar2 = load_source(speed_json(tmp_path / "ar2.json", "ar-only", [["a", "b"]], outs))
    with pytest.raises(ValueError, match="different kinds of model"):
        keep_vs_drop(ar2, dllm_keep)
    ar_hf = load_source(
        run_dir(
            tmp_path / "hf",
            outs,
            paradigm="autoregressive",
            engine={"name": "hf-generate", "batch_size": 2, "batches": [["a", "b"]]},
        )
    )
    with pytest.raises(ValueError, match="different kinds of model"):
        keep_vs_drop(ar_hf, dllm_keep)
    loop = load_source(run_dir(tmp_path / "loop", outs))
    with pytest.raises(ValueError, match="not a batch decoder"):
        keep_vs_drop(loop, _kd_side(tmp_path, "d.json", "drop", outs))


def test_keep_vs_drop_refuses_different_items_and_models(tmp_path):
    ref = _kd_side(tmp_path, "k.json", "keep", {"a": [1], "b": [2]})
    other = _kd_side(tmp_path, "d.json", "drop", {"a": [1], "c": [2]}, batches=(("a", "c"),))
    with pytest.raises(ValueError, match="different items"):
        keep_vs_drop(ref, other)
    other = _kd_side(tmp_path, "d2.json", "drop", {"a": [1], "b": [2]}, model="other-model")
    with pytest.raises(ValueError, match="different models"):
        keep_vs_drop(ref, other)


def test_dllm_speed_json_vs_batched_run_dir(tmp_path):
    ref = speed_json(
        tmp_path / "b1.json",
        "dllm-batched",
        [["a"], ["b"]],
        {"a": [1, 2], "b": [3]},
        **DLLM_SETTINGS,
    )
    engine = {
        "name": "batched",
        "batch_size": 2,
        "block_cache": True,
        "small_block": 8,
        "finished_rows": "keep",
        "batches": [["a", "b"]],
    }
    extra = {
        "dtype": {"requested": "auto", "effective": "torch.bfloat16"},
        "planner": {
            "name": "threshold x co-reveal",
            "count": {"rule": "threshold", "params": {"tau": 0.9}},
            "grouping": {"rule": "co-reveal", "params": {}},
        },
    }
    model = {"revision": "r" * 40, "stop_ids": [151645]}

    def make(name, tau):
        path = run_dir(
            tmp_path / name,
            {"a": [1, 2], "b": [3]},
            engine=engine,
            extra=extra,
            regime_extra={"max_new_tokens": 64},
        )
        manifest = json.loads((path / "manifest.json").read_text("utf-8"))
        manifest["model"].update(model)
        manifest["planner"]["count"]["params"]["tau"] = tau
        (path / "manifest.json").write_text(json.dumps(manifest), "utf-8")
        return path

    report = compare(load_source(ref), load_source(make("run", 0.9)))
    assert report["n_identical"] == 2 and report["first_diff_fwd"] == {"a": None, "b": None}
    assert set(report["settings_compared"]) == {
        "max_new_tokens",
        "dtype",
        "revision",
        "stop_ids",
        "block_cache",
        "small_block",
        "planner",
        "conf_scale",  # both sides at 1.0: dLLM sides always carry it
        "adapter",  # both sides without an adapter: every side always carries it
    }
    assert len(report["notes"]) == 1 and "unmeasured on GPU" in report["notes"][0]
    assert report["other"]["settings"]["planner"]["params"] == {"tau": 0.9}  # run-dir fields echoed
    with pytest.raises(ValueError, match="planner"):
        compare(load_source(ref), load_source(make("run-tau", 0.8)))


def test_hf_generate_run_dir_vs_ar_speed_json(tmp_path):
    ref = speed_json(
        tmp_path / "b1.json",
        "ar-only",
        [["a"], ["b"]],
        {"a": [1, 2], "b": [3]},
        max_new_tokens=64,
        fixed_length=False,
        dtype="bfloat16",
    )
    engine = {"name": "hf-generate", "batch_size": 4, "batches": [["a", "b"], ["c", "d"]]}
    other = run_dir(
        tmp_path / "hf",
        {"a": [1, 2], "b": [9]},
        paradigm="autoregressive",
        engine=engine,
        extra={"dtype": {"effective": "torch.bfloat16"}},
        regime_extra={"decoding": {"max_new_tokens": 64}},
    )
    report = compare(load_source(ref), load_source(other))
    assert report["other"]["family"] == "ar" and report["other"]["decoder"] == "hf-generate"
    assert report["other"]["batch"] == 2  # the recorded batch that holds the run's samples
    assert report["other"]["batch_requested"] == 4
    assert report["first_diff_fwd"] is None and report["first_diff_token"]["b"] == 0
    assert {"max_new_tokens", "fixed_length", "dtype"} <= set(report["settings_compared"])
    assert report["notes"] == []


def test_refuses_malformed_result(tmp_path):
    engine = {"name": "batched", "batch_size": 1, "batches": [["a"]]}
    path = run_dir(tmp_path / "r", {"a": [1]}, engine=engine)
    result_path = path / "samples" / "a" / "result.json"
    result = json.loads(result_path.read_text("utf-8"))
    del result["tokens"][0]["reveal_fwd"]
    result_path.write_text(json.dumps(result), "utf-8")
    with pytest.raises(ValueError, match="malformed result.json"):
        load_source(path)
    del result["tokens"]
    result_path.write_text(json.dumps(result), "utf-8")
    with pytest.raises(ValueError, match="tokens"):
        load_source(path)


def test_speed_json_both_scopes(tmp_path):
    for scope in ("dllm-batched", "ar-only"):
        outs = {"a": [1, 2], "b": [3], "c": [4, 5, 6]}
        b1 = speed_json(tmp_path / f"{scope}-1.json", scope, [["c"], ["a"], ["b"]], outs)
        b2 = speed_json(
            tmp_path / f"{scope}-2.json",
            scope,
            [["c", "a"], ["b"]],
            {**outs, "a": [1, 9]},
            repeats=2,
        )
        report = compare(load_source(b1), load_source(b2))
        assert report["n_items"] == 3 and report["n_identical"] == 2
        assert report["first_diff_token"]["a"] == 1
        assert report["reference"]["scope"] == scope and report["other"]["batch"] == 2
        assert report["other"]["repeat_mismatch"] == []


def test_repeat_mismatch_is_reported_and_repeat_zero_used(tmp_path):
    path = speed_json(
        tmp_path / "s.json",
        "dllm-batched",
        [["a", "b"]],
        {"a": [1, 2], "b": [3], ("b", 1): [3, 3]},
        repeats=2,
    )
    src = load_source(path)
    assert src.outputs == {"a": [1, 2], "b": [3]}
    assert src.repeat_mismatch == ["b"]


def test_refuses_dllm_vs_ar(tmp_path):
    d = speed_json(tmp_path / "d.json", "dllm-batched", [["a"]], {"a": [1]})
    a = speed_json(tmp_path / "a.json", "ar-only", [["a"]], {"a": [1]})
    with pytest.raises(ValueError, match="dllm-batched.*ar-only"):
        compare(load_source(d), load_source(a))
    ar_run = run_dir(tmp_path / "ar", {"a": [1]}, paradigm="autoregressive")
    with pytest.raises(ValueError, match="different kinds of model"):
        compare(load_source(d), load_source(ar_run))


def test_refuses_different_models(tmp_path):
    d1 = speed_json(tmp_path / "1.json", "dllm-batched", [["a"]], {"a": [1]}, model="x")
    d2 = speed_json(tmp_path / "2.json", "dllm-batched", [["a"]], {"a": [1]}, model="y")
    with pytest.raises(ValueError, match="different models"):
        compare(load_source(d1), load_source(d2))
    d3 = speed_json(tmp_path / "3.json", "dllm-batched", [["a"]], {"a": [1]}, model=None)
    assert compare(load_source(d1), load_source(d3))["n_identical"] == 1  # no model: no check


def test_refuses_memory_check_and_oom_files(tmp_path):
    mem = tmp_path / "mem.json"
    mem.write_text(json.dumps({"scope": "ar-only", "batch": 2, "ids": ["a", "b"]}), "utf-8")
    with pytest.raises(ValueError, match="memory-check"):
        load_source(mem)
    oom = speed_json(tmp_path / "oom.json", "dllm-batched", [["a"]], {"a": [1]})
    data = json.loads(oom.read_text("utf-8"))
    oom.write_text(json.dumps({**data, "per_batch": [], "oom_at_batch": 1}), "utf-8")
    with pytest.raises(ValueError, match="OOM"):
        load_source(oom)


def test_refuses_item_twice_in_one_repeat(tmp_path):
    path = speed_json(tmp_path / "s.json", "ar-only", [["a"], ["a"]], {"a": [1]})
    with pytest.raises(ValueError, match="twice"):
        load_source(path)


def load_cli():
    spec = importlib.util.spec_from_file_location(
        "batch_agreement_cli",
        Path(__file__).resolve().parents[2] / "scripts" / "batch_agreement.py",
    )
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


def test_cli_writes_json(tmp_path, capsys):
    cli = load_cli()
    b1 = speed_json(tmp_path / "b1.json", "ar-only", [["a"], ["b"]], {"a": [1, 2], "b": [3]})
    b2 = speed_json(tmp_path / "b2.json", "ar-only", [["a", "b"]], {"a": [1, 2], "b": [4]})
    out = tmp_path / "agree.json"
    args = ["--reference", str(b1), "--other", str(b2), "--json", str(out)]
    assert cli.main(args) == 0
    report = json.loads(out.read_text("utf-8"))
    assert report["share_identical"] == 0.5
    assert report["reference"]["path"] == str(b1) and report["other"]["path"] == str(b2)
    assert "1/2 identical" in capsys.readouterr().out
    bad = speed_json(tmp_path / "bad.json", "ar-only", [["a"]], {"a": [1, 2]})
    with pytest.raises(SystemExit, match="only in reference"):
        cli.main(["--reference", str(b1), "--other", str(bad)])


def test_cli_keep_vs_drop_flag(tmp_path, capsys):
    cli = load_cli()
    keep = _kd_side(tmp_path, "keep.json", "keep", {"a": [1, 2], "b": [3]})
    drop = _kd_side(tmp_path, "drop.json", "drop", {"a": [1, 9], "b": [3]})
    base = ["--reference", keep.path, "--other", drop.path]
    # default (check d): finished_rows differing at B = 2 on both sides is refused
    with pytest.raises(SystemExit, match="only when one side is at B = 1"):
        cli.main(base)
    out = tmp_path / "kd.json"
    assert cli.main([*base, "--keep-vs-drop", "--json", str(out)]) == 0
    report = json.loads(out.read_text("utf-8"))
    assert report["comparison"] == "keep-vs-drop" and report["n_identical"] == 1
    assert (report["reference_batch"], report["other_batch"]) == (2, 2)
    text = capsys.readouterr().out
    assert "keep-vs-drop" in text and "1/2 identical" in text
    # reversed roles are refused through the CLI too
    with pytest.raises(SystemExit, match="reference must be 'keep'"):
        cli.main(["--reference", drop.path, "--other", keep.path, "--keep-vs-drop"])


def _ids(n):
    return [f"i{k:02d}" for k in range(n)]


def _intersect_pair(tmp_path, *, n_ref=50, n_other=48, prompt_lens=None, **kw):
    ref_ids, other_ids = _ids(n_ref), _ids(n_other)
    ref = speed_json(
        tmp_path / "b1.json",
        "ar-only",
        [[i] for i in ref_ids],
        {i: [1, 2] for i in ref_ids},
        prompt_lens=prompt_lens,
        **kw,
    )
    other = speed_json(
        tmp_path / "b8.json",
        "ar-only",
        [other_ids[k : k + 8] for k in range(0, n_other, 8)],
        {i: [1, 2] for i in other_ids},
        prompt_lens=prompt_lens,
        **kw,
    )
    return ref, other


def test_strict_refuses_50_vs_48_and_names_the_two_ids(tmp_path):
    ref, other = _intersect_pair(tmp_path)
    with pytest.raises(ValueError, match=r"only in reference: \['i48', 'i49'\]"):
        compare(load_source(ref), load_source(other))


def test_intersect_reports_48_and_lists_the_excluded_ids(tmp_path):
    ref, other = _intersect_pair(tmp_path)
    out = compare(load_source(ref), load_source(other), intersect=True)
    assert out["intersect"] is True and out["n_items"] == 48
    assert out["excluded_reference"] == ["i48", "i49"] and out["excluded_other"] == []
    assert out["n_identical"] == 48 and out["share_identical"] == 1.0
    assert sorted(out["first_diff_token"]) == _ids(48)
    strict = compare(load_source(ref), load_source(ref))
    assert strict["intersect"] is False
    assert strict["excluded_reference"] == [] and strict["excluded_other"] == []


def test_intersect_excluded_other_is_sorted_and_empty_intersection_raises():
    out = agreement({"a": [1]}, {"b": [1], "a": [1], "c": [1]}, intersect=True)
    assert out["excluded_other"] == ["b", "c"] and out["excluded_reference"] == []
    with pytest.raises(ValueError, match="no item"):
        agreement({"a": [1]}, {"b": [1]}, intersect=True)


def test_first_diff_block_and_sub_block_from_prompt_len():
    # prompt_len 40, first diff at token 5 -> p = 45 -> block 1, sub-block (45 % 32) // 8 = 1
    ref = {"a": list(range(10)), "same": [1, 2]}
    other = {"a": [0, 1, 2, 3, 4, 99, 6, 7, 8, 9], "same": [1, 2]}
    out = agreement(ref, other, prompt_lens={"a": 40, "same": 40})
    assert out["first_diff_token"] == {"a": 5, "same": None}
    assert out["first_diff_block"] == {"a": 1, "same": None}
    assert out["first_diff_sub_block"] == {"a": 1, "same": None}
    # p = 31 -> block 0, sub-block 3; p = 32 -> block 1, sub-block 0
    edge = agreement(
        {"x": [1, 2], "y": [1, 2]}, {"x": [1, 9], "y": [1, 9]}, prompt_lens={"x": 30, "y": 31}
    )
    assert edge["first_diff_block"] == {"x": 0, "y": 1}
    assert edge["first_diff_sub_block"] == {"x": 3, "y": 0}


def test_block_is_null_without_prompt_lens():
    out = agreement({"a": [1, 2]}, {"a": [1, 9]})
    assert out["first_diff_token"] == {"a": 1}
    assert out["first_diff_block"] == {"a": None} and out["first_diff_sub_block"] == {"a": None}


def test_compare_takes_prompt_lens_from_a_timing_file(tmp_path):
    lens = {"a": 40, "b": 3}
    ref = speed_json(
        tmp_path / "r.json",
        "dllm-batched",
        [["a"], ["b"]],
        {"a": list(range(8)), "b": [1]},
        prompt_lens=lens,
    )
    other = speed_json(
        tmp_path / "o.json",
        "dllm-batched",
        [["a", "b"]],
        {"a": [0, 1, 2, 3, 4, 9, 6, 7], "b": [1]},
        prompt_lens=lens,
    )
    out = compare(load_source(ref), load_source(other))
    assert out["first_diff_block"] == {"a": 1, "b": None}
    assert out["first_diff_sub_block"] == {"a": 1, "b": None}


def test_block_and_sub_block_are_null_for_ar_sides(tmp_path):
    # the 32 / 8 geometry is Fast-dLLM v2's; HF generate has no blocks, so AR reports none
    lens = {"a": 40, "b": 3}
    ref = speed_json(
        tmp_path / "r.json",
        "ar-only",
        [["a"], ["b"]],
        {"a": list(range(8)), "b": [1]},
        prompt_lens=lens,
    )
    other = speed_json(
        tmp_path / "o.json",
        "ar-only",
        [["a", "b"]],
        {"a": [0, 1, 2, 3, 4, 9, 6, 7], "b": [1]},
        prompt_lens=lens,
    )
    out = compare(load_source(ref), load_source(other))
    assert out["first_diff_token"] == {"a": 5, "b": None}
    assert out["first_diff_block"] == {"a": None, "b": None}
    assert out["first_diff_sub_block"] == {"a": None, "b": None}


def test_compare_takes_prompt_lens_from_a_run_dir_trace(tmp_path):
    e1 = {"name": "batched", "batch_size": 1, "batches": [["a"]]}
    e2 = {"name": "batched", "batch_size": 1, "batches": [["a"]]}
    ref = run_dir(tmp_path / "r", {"a": [1, 2, 3]}, engine=e1)
    other = run_dir(tmp_path / "o", {"a": [1, 2, 9]}, engine=e2)
    # the fake trace records prompt_ids of length 3: p = 3 + 2 = 5 -> block 0, sub-block 0
    out = compare(load_source(ref), load_source(other))
    assert out["first_diff_block"] == {"a": 0} and out["first_diff_sub_block"] == {"a": 0}


def test_keep_vs_drop_with_equal_48_id_sets_is_unchanged(tmp_path):
    ids = _ids(48)
    rows = [ids[k : k + 8] for k in range(0, 48, 8)]
    outs = {i: [1, 2] for i in ids}
    keep = speed_json(tmp_path / "k.json", "dllm-batched", rows, outs, finished_rows="keep")
    drop = speed_json(tmp_path / "d.json", "dllm-batched", rows, outs, finished_rows="drop")
    out = keep_vs_drop(load_source(keep), load_source(drop))
    assert out["comparison"] == "keep-vs-drop" and out["n_items"] == 48
    assert out["intersect"] is False and out["excluded_reference"] == []


def test_cli_intersect_prints_the_exclusion_count(tmp_path, capsys):
    cli = load_cli()
    ref, other = _intersect_pair(tmp_path)
    with pytest.raises(SystemExit, match="only in reference"):
        cli.main(["--reference", str(ref), "--other", str(other)])
    out = tmp_path / "x.json"
    assert (
        cli.main(
            ["--reference", str(ref), "--other", str(other), "--intersect", "--json", str(out)]
        )
        == 0
    )
    text = capsys.readouterr().out
    assert "48/48 identical" in text and "excluded 2 reference, 0 other" in text
    assert "i48" in text and "i49" in text
    assert json.loads(out.read_text("utf-8"))["excluded_reference"] == ["i48", "i49"]


# --- replicate mode (same decoder, settings, items and batch size; never check d) -------------


def _rep_side(tmp_path, name, outputs, *, rows="drop", batches=(("a", "b"),), **overrides):
    return _kd_side(tmp_path, name, rows, outputs, batches=batches, **overrides)


def _rep_engine(batches):
    return {
        "name": "batched",
        "block_cache": True,
        "small_block": 8,
        "finished_rows": "drop",
        "batch_size": 2,
        "batches": batches,
    }


def test_replicate_of_identical_runs_is_all_identical(tmp_path):
    outs = {"a": [1, 2, 3], "b": [4, 5]}
    report = replicate(_rep_side(tmp_path, "r1.json", outs), _rep_side(tmp_path, "r2.json", outs))
    assert report["comparison"] == "replicate"
    assert (report["reference_batch"], report["other_batch"]) == (2, 2)
    assert report["n_items"] == 2 and report["n_identical"] == 2
    assert report["share_identical"] == 1.0
    assert report["first_diff_token"] == {"a": None, "b": None}
    assert report["median_first_diff"] is None


def test_replicate_reports_the_first_difference_with_block_and_sub_block(tmp_path):
    lens = {"a": 30, "b": 5}
    ref = _rep_side(tmp_path, "r1.json", {"a": [1, 2, 3, 4], "b": [4, 5]}, prompt_lens=lens)
    other = _rep_side(tmp_path, "r2.json", {"a": [1, 2, 9, 4], "b": [4, 5]}, prompt_lens=lens)
    report = replicate(ref, other)
    assert report["n_identical"] == 1
    assert report["first_diff_token"] == {"a": 2, "b": None}
    # p = 30 + 2 = 32: block 1, sub-block 0
    assert report["first_diff_block"] == {"a": 1, "b": None}
    assert report["first_diff_sub_block"] == {"a": 0, "b": None}
    assert report["median_first_diff"] == 2


def test_replicate_accepts_other_experiment_names_and_git_shas(tmp_path):
    engine = _rep_engine([["a", "b"]])
    ref = run_dir(
        tmp_path / "cp3",
        {"a": [1, 2], "b": [3]},
        engine=engine,
        extra={"experiment": "cp3-dllm-mgsm", "git": {"sha": "a" * 40}},
    )
    other = run_dir(
        tmp_path / "cp4",
        {"a": [1, 7], "b": [3]},
        engine=engine,
        extra={"experiment": "cp4-dllm-mgsm", "git": {"sha": "b" * 40}},
    )
    report = replicate(load_source(ref), load_source(other))
    assert report["comparison"] == "replicate"
    assert report["n_items"] == 2 and report["n_identical"] == 1
    assert report["first_diff_token"] == {"a": 1, "b": None}
    assert report["reference"]["path"] == str(ref) and report["other"]["path"] == str(other)
    # a batched run directory on the other side gives the batch forward index
    assert report["first_diff_fwd"] == {"a": 1, "b": None}


@pytest.mark.parametrize("swap", [False, True], ids=["ref-b2", "ref-b1"])
def test_replicate_refuses_different_realized_batch_sizes(tmp_path, swap):
    outs = {"a": [1], "b": [2]}
    b2 = _rep_side(tmp_path, "b2.json", outs)
    b1 = _rep_side(tmp_path, "b1.json", outs, batches=(("a",), ("b",)))
    ref, other = (b1, b2) if swap else (b2, b1)
    with pytest.raises(ValueError, match="same realized batch size"):
        replicate(ref, other)


def test_replicate_refuses_different_models_and_revisions(tmp_path):
    outs = {"a": [1], "b": [2]}
    ref = _rep_side(tmp_path, "r1.json", outs)
    with pytest.raises(ValueError, match="different models"):
        replicate(ref, _rep_side(tmp_path, "m2.json", outs, model="other"))
    with pytest.raises(ValueError, match=r"different settings \(revision\)"):
        replicate(ref, _rep_side(tmp_path, "v2.json", outs, revision="s" * 40))


@pytest.mark.parametrize(
    ("key", "value"), [("tau", 0.8), ("max_new_tokens", 32), ("block_cache", False)]
)
def test_replicate_refuses_different_token_determining_settings(tmp_path, key, value):
    outs = {"a": [1], "b": [2]}
    ref = _rep_side(tmp_path, "r1.json", outs)
    other = _rep_side(tmp_path, "r2.json", outs, **{key: value})
    with pytest.raises(ValueError, match="different settings"):
        replicate(ref, other)


def test_replicate_refuses_different_finished_rows(tmp_path):
    outs = {"a": [1], "b": [2]}
    ref = _rep_side(tmp_path, "keep.json", outs, rows="keep")
    other = _rep_side(tmp_path, "drop.json", outs, rows="drop")
    with pytest.raises(ValueError, match="same finished_rows"):
        replicate(ref, other)


def test_replicate_refuses_different_item_sets_unless_intersect(tmp_path):
    ref = _rep_side(tmp_path, "r1.json", {"a": [1], "b": [2]})
    other = _rep_side(
        tmp_path, "r2.json", {"a": [1], "b": [9], "c": [3]}, batches=(("a", "b"), ("c",))
    )
    with pytest.raises(ValueError, match=r"only in other: \['c'\]"):
        replicate(ref, other)
    report = replicate(ref, other, intersect=True)
    assert report["comparison"] == "replicate" and report["intersect"] is True
    assert report["n_items"] == 2 and report["n_identical"] == 1
    assert report["excluded_other"] == ["c"] and report["excluded_reference"] == []


def test_replicate_refuses_an_ar_vs_dllm_pair_and_a_loop_run(tmp_path):
    outs = {"a": [1], "b": [2]}
    dllm = _rep_side(tmp_path, "d.json", outs)
    ar = load_source(speed_json(tmp_path / "ar.json", "ar-only", [["a", "b"]], outs))
    with pytest.raises(ValueError, match="different kinds of model"):
        replicate(dllm, ar)
    loop = load_source(run_dir(tmp_path / "loop", outs))
    with pytest.raises(ValueError, match="not a batch decoder"):
        replicate(dllm, loop)


def test_check_d_output_is_unchanged_and_not_labelled(tmp_path):
    outs = {"a": [1, 2], "b": [3]}
    b2 = _rep_side(tmp_path, "b2.json", outs)
    b1 = _rep_side(tmp_path, "b1.json", outs, batches=(("a",), ("b",)))
    report = compare(b1, b2)
    assert "comparison" not in report and "reference_batch" not in report
    assert (report["reference"]["batch"], report["other"]["batch"]) == (1, 2)
    # the same pair is refused by replicate, so the two modes never blur
    with pytest.raises(ValueError, match="same realized batch size"):
        replicate(b1, b2)


def test_cli_replicate_flag(tmp_path, capsys):
    cli = load_cli()
    ref = _rep_side(tmp_path, "r1.json", {"a": [1, 2], "b": [3]})
    other = _rep_side(tmp_path, "r2.json", {"a": [1, 9], "b": [3]})
    base = ["--reference", ref.path, "--other", other.path]
    out = tmp_path / "rep.json"
    assert cli.main([*base, "--replicate", "--json", str(out)]) == 0
    report = json.loads(out.read_text("utf-8"))
    assert report["comparison"] == "replicate" and report["n_identical"] == 1
    text = capsys.readouterr().out
    assert "replicate" in text and "1/2 identical" in text
    with pytest.raises(SystemExit):
        cli.main([*base, "--replicate", "--keep-vs-drop"])
    b1 = _rep_side(tmp_path, "b1.json", {"a": [1, 2], "b": [3]}, batches=(("a",), ("b",)))
    with pytest.raises(SystemExit, match="same realized batch size"):
        cli.main(["--reference", b1.path, "--other", other.path, "--replicate"])


# --- conf_scale (D2): token-determining, compared on dLLM sides ------------------------------

BATCHED_ENGINE = {
    "name": "batched",
    "finished_rows": "keep",
    "batch_size": 2,
    "batches": [["a", "b"]],
}


def _d2_side(tmp_path, name, scale=None, *, batch=2):
    engine = {**BATCHED_ENGINE, "batch_size": batch, "batches": [["a", "b"]]}
    if batch == 1:
        engine["batches"] = [["a"], ["b"]]
    regime = {} if scale is None else {"conf_scale": scale}
    outs = {"a": [1, 2], "b": [3]}
    return load_source(run_dir(tmp_path / name, outs, engine=engine, regime_extra=regime))


def test_refuses_a_d2_run_against_an_unscaled_run(tmp_path):
    unscaled = _d2_side(tmp_path, "b1", batch=1)
    d2 = _d2_side(tmp_path, "b2-cs", 1.15)
    with pytest.raises(ValueError, match=r"different settings \(conf_scale\)"):
        compare(unscaled, d2)
    other = _d2_side(tmp_path, "b2-cs13", 1.3)
    with pytest.raises(ValueError, match=r"different settings \(conf_scale\)"):
        replicate(d2, other)
    with pytest.raises(ValueError, match=r"different settings \(conf_scale\)"):
        replicate(_d2_side(tmp_path, "b2", None), d2)
    timing = load_source(
        speed_json(tmp_path / "t.json", "dllm-batched", [["a", "b"]], {"a": [1, 2], "b": [3]})
    )
    with pytest.raises(ValueError, match=r"different settings \(conf_scale\)"):
        compare(timing, d2)  # a timing file is always at 1.0


def test_accepts_runs_at_the_same_scale_or_both_unscaled(tmp_path):
    report = compare(_d2_side(tmp_path, "b1-cs", 1.15, batch=1), _d2_side(tmp_path, "b2-cs", 1.15))
    assert report["n_identical"] == 2 and report["settings_compared"].count("conf_scale") == 1
    assert report["reference"]["settings"]["conf_scale"] == 1.15
    plain = compare(_d2_side(tmp_path, "b1", batch=1), _d2_side(tmp_path, "b2"))
    assert plain["n_identical"] == 2 and plain["reference"]["settings"]["conf_scale"] == 1.0
    # an explicit 1.0 is the official softmax, the same as none
    assert replicate(_d2_side(tmp_path, "x", 1.0), _d2_side(tmp_path, "y"))["n_identical"] == 2


# --- adapter (LoRA): token-determining, compared on every side ------------------------------------


def _adapter_side(tmp_path, name, fingerprint=None, *, scope="bidirectional", batch=2):
    side = run_dir(
        tmp_path / name,
        {"a": [1, 2], "b": [3]},
        engine={**BATCHED_ENGINE, "batch_size": batch, "batches": [["a", "b"]]},
    )
    if fingerprint is not None:
        manifest = json.loads((side / "manifest.json").read_text("utf-8"))
        manifest["model"]["adapter"] = {"path": "art/m1", "fingerprint": fingerprint,
                                        "scope": scope, "step": 4}  # fmt: skip
        (side / "manifest.json").write_text(json.dumps(manifest), "utf-8")
    return load_source(side)


def test_refuses_runs_with_other_adapter_weights_under_one_model_key(tmp_path):
    a = _adapter_side(tmp_path, "a", "a" * 64)
    b = _adapter_side(tmp_path, "b", "b" * 64)
    assert a.model == b.model  # same registry key and revision: only the adapter differs
    with pytest.raises(ValueError, match=r"different settings \(adapter\)"):
        replicate(a, b)
    with pytest.raises(ValueError, match=r"different settings \(adapter\)"):
        compare(a, b)
    # an adapter against none, and another scope, are refused too
    with pytest.raises(ValueError, match=r"different settings \(adapter\)"):
        replicate(a, _adapter_side(tmp_path, "plain"))
    with pytest.raises(ValueError, match=r"different settings \(adapter\)"):
        replicate(a, _adapter_side(tmp_path, "c", "a" * 64, scope="causal"))
    timing = load_source(
        speed_json(tmp_path / "t.json", "dllm-batched", [["a", "b"]], {"a": [1, 2], "b": [3]})
    )
    with pytest.raises(ValueError, match=r"different settings \(adapter\)"):
        compare(timing, a)  # a timing file loads no adapter


def test_accepts_runs_with_the_same_adapter_or_none(tmp_path):
    same = replicate(_adapter_side(tmp_path, "a", "a" * 64), _adapter_side(tmp_path, "b", "a" * 64))
    assert same["n_identical"] == 2 and same["settings_compared"].count("adapter") == 1
    assert same["reference"]["settings"]["adapter"]["fingerprint"] == "a" * 64
    plain = replicate(_adapter_side(tmp_path, "x"), _adapter_side(tmp_path, "y"))
    assert plain["reference"]["settings"]["adapter"] == {"fingerprint": None, "scope": None}
