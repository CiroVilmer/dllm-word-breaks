"""Bench spec: rate kind `topk` and the per-group `eos_suppress` key (parsing, slugs, run ids,
cell ids, and the tag the scorer reads back from the slug)."""

import pytest
import yaml

from dllm_planners.bench.plan import fallback_s_per_sample
from dllm_planners.bench.spec import SpecError, expand, load_spec
from dllm_planners.metrics.broken_words import cell_tag
from tests.support.bench_fakes import write_dataset

LLADA = "llada-8b-instruct"
V2 = "fast-dllm-v2-1.5b"


def spec_of(tmp_path, cells, *, max_new=64, name="t"):
    dataset = tmp_path / "data.jsonl"
    if not dataset.exists():
        write_dataset(dataset, ["it-a", "it-b"])
    path = tmp_path / f"{name}.yaml"
    body = {
        "name": name,
        "dataset": str(dataset),
        "max_new_tokens": max_new,
        "seeds": [0],
        "cells": cells,
    }
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return load_spec(path)


def topk(model=V2, k=(1, 2, 4, 8), **extra):
    return {"model": model, "rate": {"kind": "topk", "k": list(k)}, **extra}


def steps(model=LLADA, values=(1, 2), **extra):
    return {"model": model, "rate": {"kind": "steps_fraction", "values": list(values)}, **extra}


def test_topk_resolves_to_planner_topk_with_k(tmp_path):
    cells = expand(spec_of(tmp_path, [topk()]))
    assert [c.slug for c in cells] == ["k1", "k2", "k4", "k8"]
    assert [c.run_id for c in cells] == [f"t-{V2}-k{k}-s0" for k in (1, 2, 4, 8)]
    for cell, k in zip(cells, (1, 2, 4, 8), strict=True):
        assert cell.rate_kind == "topk"
        assert (cell.config.planner, cell.config.k, cell.config.steps) == ("topk", k, None)
        assert cell.config.tau is None


@pytest.mark.parametrize(
    "rate",
    [
        {"kind": "topk"},
        {"kind": "topk", "k": []},
        {"kind": "topk", "k": [0]},
        {"kind": "topk", "k": [-2]},
        {"kind": "topk", "k": [1.5]},
        {"kind": "topk", "k": [True]},
        {"kind": "topk", "k": 4},
        {"kind": "topk", "values": [4]},
        {"kind": "topk", "k": [4], "tau": [0.9]},
    ],
)
def test_topk_rejects_malformed_k(tmp_path, rate):
    with pytest.raises(SpecError, match=r"rate\.k|k must be >= 1|rate: unknown keys"):
        spec_of(tmp_path, [{"model": V2, "rate": rate}])


def test_topk_run_ids_and_cell_ids_never_collide_with_other_kinds(tmp_path):
    # steps 64 / 64 = 1 token per step and k = 1 are different planners, so different cells
    spec = spec_of(
        tmp_path,
        [
            topk(model=LLADA, k=(1, 2)),
            steps(values=(1, 2)),
            {"model": V2, "rate": {"kind": "threshold", "tau": [1.0]}},
            topk(k=(1,)),
        ],
    )
    cells = expand(spec)
    assert len({c.run_id for c in cells}) == len(cells)
    assert len({c.cell_id for c in cells}) == len(cells)


def test_topk_slug_keeps_the_tag(tmp_path):
    (cell,) = expand(spec_of(tmp_path, [topk(k=(4,), tag="greedy")]))
    assert cell.slug == "k4-greedy"
    assert cell_tag(cell.slug) == "greedy"
    assert cell_tag("k4") is None


def test_eos_suppress_absent_or_true_is_todays_cell(tmp_path):
    absent, explicit_on, off = (
        expand(spec_of(tmp_path, [steps(values=(1,), **extra)], name=f"x{i}"))[0]
        for i, extra in enumerate(({}, {"eos_suppress": True}, {"eos_suppress": False}))
    )
    assert absent.eos_suppress is None and explicit_on.eos_suppress is True
    assert off.eos_suppress is False
    # the same decode: same config, same cell id, same slug (only the spec name differs)
    assert absent.config == explicit_on.config and absent.cell_id == explicit_on.cell_id
    assert absent.slug == explicit_on.slug == "steps64"
    assert absent.config.no_eos_suppress is False
    assert off.config.no_eos_suppress is True
    assert off.cell_id != absent.cell_id
    assert off.slug == "steps64-noeos"


def test_groups_differing_only_in_eos_suppress_get_distinct_run_ids_and_tags(tmp_path):
    spec = spec_of(
        tmp_path,
        [
            topk(model=LLADA, k=(2,)),
            topk(model=LLADA, k=(2,), eos_suppress=False),
            topk(model=LLADA, k=(2,), eos_suppress=False, tag="greedy"),
        ],
    )
    on, off, off_tagged = expand(spec)
    assert [c.slug for c in (on, off, off_tagged)] == ["k2", "k2-noeos", "k2-noeos-greedy"]
    assert len({on.run_id, off.run_id, off_tagged.run_id}) == 3
    # the paired contrast groups by the tag read from the slug: on and off never share a group
    assert cell_tag(on.slug) != cell_tag(off.slug)
    assert cell_tag(off.slug) != cell_tag(off_tagged.slug)


@pytest.mark.parametrize("value", ["yes", 1, 0, None, "false"])
def test_eos_suppress_must_be_a_bool(tmp_path, value):
    with pytest.raises(SpecError, match="eos_suppress must be true or false"):
        spec_of(tmp_path, [steps(eos_suppress=value)])


def test_fallback_estimate_scales_with_k(tmp_path):
    cells = expand(spec_of(tmp_path, [topk(k=(1, 2, 8))]))
    times = [fallback_s_per_sample(c) for c in cells]
    assert times[0] == pytest.approx(2 * times[1]) and times[0] == pytest.approx(8 * times[2])
