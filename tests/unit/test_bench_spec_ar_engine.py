"""Bench spec: the `engine` / `batch` keys of rate kind `autoregressive` and `derive_from`
(parsing, slugs, run ids, RunConfig fields, cell ids; existing ids unchanged)."""

from dataclasses import replace

import pytest
import yaml

from dllm_planners.bench.spec import SpecError, expand, load_spec, make_cell_id
from dllm_planners.runs import RunConfig, validate_config
from tests.support.bench_fakes import write_dataset

QWEN7 = "qwen2.5-7b-instruct-ar"
V2 = "fast-dllm-v2-7b"
DREAM = "dream-7b-instruct"


def spec_of(tmp_path, cells, *, name="t"):
    dataset = tmp_path / "data.jsonl"
    if not dataset.exists():
        write_dataset(dataset, ["it-a", "it-b", "it-c"])
    path = tmp_path / f"{name}.yaml"
    body = {"name": name, "dataset": str(dataset), "max_new_tokens": 16, "seeds": [0]}
    path.write_text(yaml.safe_dump({**body, "cells": cells}), encoding="utf-8")
    return load_spec(path)


def gen(batch=(1, 16), pairs_with=V2, **extra):
    rate = {"kind": "autoregressive", "engine": "hf-generate", "batch": list(batch)}
    return {"model": QWEN7, "pairs_with": pairs_with, "rate": rate, **extra}


def loop(pairs_with=V2, **extra):
    return {"model": QWEN7, "pairs_with": pairs_with, "rate": {"kind": "autoregressive"}, **extra}


def test_hf_generate_expands_one_cell_per_batch(tmp_path):
    cells = expand(spec_of(tmp_path, [gen(batch=(1, 3, 16))]))
    assert [c.slug for c in cells] == ["ar-gen-b1", "ar-gen-b3", "ar-gen-b16"]
    assert [c.run_id for c in cells] == [f"t-{QWEN7}-ar-gen-b{b}-s0" for b in (1, 3, 16)]
    for cell, b in zip(cells, (1, 3, 16), strict=True):
        assert (cell.config.engine, cell.config.batch_size) == ("hf-generate", b)
        assert cell.config.derive_from is None
        assert cell.rate_kind == "autoregressive"
    assert len({c.cell_id for c in cells}) == 3


def test_loop_cell_keeps_its_slug_and_config(tmp_path):
    (cell,) = expand(spec_of(tmp_path, [loop()]))
    assert cell.slug == "ar"
    assert (cell.config.engine, cell.config.batch_size, cell.config.derive_from) == (
        "loop",
        1,
        None,
    )


def test_engine_loop_explicit_is_the_same_cell(tmp_path):
    explicit = {**loop(), "rate": {"kind": "autoregressive", "engine": "loop"}}
    a = expand(spec_of(tmp_path, [loop()], name="a"))[0]
    b = expand(spec_of(tmp_path, [explicit], name="b"))[0]
    assert a.cell_id == b.cell_id and a.slug == b.slug


@pytest.mark.parametrize(
    "rate",
    [
        {"kind": "autoregressive", "engine": "vllm", "batch": [1]},
        {"kind": "autoregressive", "engine": "hf-generate"},
        {"kind": "autoregressive", "engine": "hf-generate", "batch": []},
        {"kind": "autoregressive", "engine": "hf-generate", "batch": [0]},
        {"kind": "autoregressive", "engine": "hf-generate", "batch": [2, 2]},
        {"kind": "autoregressive", "engine": "hf-generate", "batch": [1.5]},
        {"kind": "autoregressive", "engine": "hf-generate", "batch": 4},
        {"kind": "autoregressive", "batch": [4]},
        {"kind": "autoregressive", "engine": "loop", "batch": [1]},
    ],
)
def test_bad_engine_or_batch_is_rejected(tmp_path, rate):
    with pytest.raises(SpecError):
        spec_of(tmp_path, [{"model": QWEN7, "pairs_with": V2, "rate": rate}])


def test_engine_only_on_autoregressive(tmp_path):
    bad = {"model": "fast-dllm-v2-7b", "rate": {"kind": "threshold", "tau": [0.9], "batch": [1]}}
    with pytest.raises(SpecError):
        spec_of(tmp_path, [bad])


def test_derive_from_needs_hf_generate_and_a_tag(tmp_path):
    with pytest.raises(SpecError, match="derive_from"):
        spec_of(tmp_path, [loop(pairs_with=DREAM, derive_from=V2, tag="dream")], name="a")
    with pytest.raises(SpecError, match="tag"):
        spec_of(tmp_path, [gen(pairs_with=DREAM, derive_from=V2)], name="b")
    with pytest.raises(SpecError, match="derive_from"):
        spec_of(tmp_path, [gen(pairs_with=DREAM, derive_from=DREAM, tag="d")], name="c")
    cells = expand(spec_of(tmp_path, [gen(pairs_with=DREAM, derive_from=V2, tag="dream")]))
    assert [c.slug for c in cells] == ["ar-gen-b1-dream", "ar-gen-b16-dream"]
    assert all(c.config.derive_from == V2 for c in cells)


def test_derived_cell_id_differs_from_a_direct_cell(tmp_path):
    derived = expand(spec_of(tmp_path, [gen(pairs_with=DREAM, derive_from=V2, tag="d")], name="a"))
    direct = expand(spec_of(tmp_path, [gen(pairs_with=DREAM, tag="d")], name="b"))
    assert {c.cell_id for c in derived}.isdisjoint({c.cell_id for c in direct})


def test_limit_enters_the_cell_id_only_with_batch_above_one(tmp_path):
    b1a, b4a = expand(spec_of(tmp_path, [gen(batch=(1, 4))], name="a"))
    b1b, b4b = expand(spec_of(tmp_path, [gen(batch=(1, 4), limit=2)], name="b"))
    assert b1a.cell_id == b1b.cell_id  # batch 1: raising the limit resumes the same cell
    assert b4a.cell_id != b4b.cell_id  # batch > 1: the batches depend on the item set


def test_new_fields_left_out_of_the_hash_at_their_default():
    cfg = RunConfig(model=QWEN7, pairs_with=V2, max_new_tokens=64)
    args = ("sha", QWEN7, "rev")
    explicit = replace(cfg, engine="loop", batch_size=1, derive_from=None)
    assert make_cell_id(*args, cfg) == make_cell_id(*args, explicit)
    assert make_cell_id(*args, cfg) != make_cell_id(*args, replace(cfg, engine="hf-generate"))
    assert make_cell_id(*args, cfg, limit=5) == make_cell_id(*args, cfg)


def test_validate_config_engine_rules():
    ok = RunConfig(model=QWEN7, pairs_with=V2, engine="hf-generate", batch_size=8)
    assert validate_config(ok) == []
    derived = replace(ok, pairs_with=DREAM, derive_from=V2)
    assert validate_config(derived) == []
    for bad, words in (
        (RunConfig(model="fast-dllm-v2-7b", engine="hf-generate"), "autoregressive"),
        (RunConfig(model="fast-dllm-v2-7b", batch_size=2), "autoregressive"),
        (replace(ok, engine="vllm"), "--engine"),
        (replace(ok, engine="loop"), "--batch-size"),
        (replace(ok, batch_size=0), "--batch-size"),
        (replace(ok, engine="loop", batch_size=1, derive_from=V2), "--derive-from"),
        (replace(ok, derive_from="llada-8b-instruct"), "--derive-from"),
        (replace(ok, derive_from=V2), "--derive-from"),  # its own pair
    ):
        problems = validate_config(bad)
        assert problems and words in problems[0], (bad, problems)


def test_gen_slug_is_not_read_as_a_tag():
    from dllm_planners.metrics.broken_words import cell_tag

    assert cell_tag("ar-gen-b16") is None
    assert cell_tag("ar-gen-b16-dream") == "dream"
    assert cell_tag("ar-x") == "x" and cell_tag("ar") is None


def test_loop_tag_cannot_fake_the_gen_slug(tmp_path):
    with pytest.raises(SpecError, match="gen-b"):
        spec_of(tmp_path, [loop(tag="gen-b4")])
    assert expand(spec_of(tmp_path, [loop(tag="general")], name="ok"))[0].slug == "ar-general"
