"""Nemotron cells in specs, run configs and plans (plan Task 5): batched diffusion and AR cells,
the `batching` rate key, explicit profile permissions, the plan fallback constants, the KV policy
and FLOP parser, and the speed scripts' refusals. CPU only, no weights."""

import json
from pathlib import Path

import pytest
import torch
import yaml

from dllm_planners.bench.plan import FALLBACK_S_PER_SAMPLE, plan, plan_lines
from dllm_planners.bench.spec import SpecError, expand, load_spec
from dllm_planners.runs.config import RunConfig, validate_config
from dllm_planners.runs.profiles import (
    NEMOTRON_AR_PROFILE,
    NEMOTRON_PROFILE,
    PROFILES,
    V2_PROFILE,
)
from tests.support.bench_fakes import write_dataset

DLLM = "nemotron-labs-diffusion-3b"
AR = "nemotron-labs-diffusion-3b-ar"
V2 = "fast-dllm-v2-1.5b"
CONFIGS = Path(__file__).parent / "data" / "model_configs"


def make(tmp_path, cells, *, max_new=64, name="nem"):
    dataset = tmp_path / f"{name}.jsonl"
    write_dataset(dataset, ["it-a", "it-b", "it-c"])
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


PARD = {
    "model": DLLM,
    "rate": {"kind": "threshold-prefix", "tau": [1.0, 0.9], "engine": "batched", "batch": [32]},
}  # noqa: E501
TOPK = {"model": DLLM, "rate": {"kind": "topk", "k": [2, 4], "engine": "batched", "batch": [32]}}
AR_B = {"model": AR, "rate": {"kind": "autoregressive", "engine": "batched", "batch": [32]}}


# --- plan accepts the experiment's cells -------------------------------------------------------


def test_plan_accepts_the_brief_cells(tmp_path):
    p = plan(make(tmp_path, [PARD, TOPK, AR_B]), runs_dir=tmp_path / "runs")
    assert p.problems == [], p.problems
    slugs = [c.cell.slug for c in p.cells]
    assert slugs == ["ptau1.0-b32", "ptau0.9-b32", "k2-b32", "k4-b32", "ar-b32"]
    for c in p.cells:
        assert c.cell.config.engine == "batched" and c.cell.config.batch_size == 32
        assert c.s_per_sample is not None and c.estimate_source == "fallback"
    assert any("batch=32" in line for line in plan_lines(p))


def test_ar_batched_cell_resolves_to_top_k_one_with_its_pair(tmp_path):
    (cell,) = expand(make(tmp_path, [AR_B]))
    cfg = cell.run_config
    assert cell.run_id == f"nem-{AR}-ar-b32-s0"
    assert (cfg.engine, cfg.batch_size, cfg.pairs_with) == ("batched", 32, None)
    assert validate_config(cfg) == []


def test_ar_batched_is_refused_for_a_model_without_a_batched_ar_decoder(tmp_path):
    cell = {
        "model": "qwen3-0.6b-ar",
        "rate": {"kind": "autoregressive", "engine": "batched", "batch": [2]},
    }  # noqa: E501
    with pytest.raises(SpecError, match="batched AR decoder"):
        make(tmp_path, [cell])


def test_ar_tag_cannot_fake_the_batch_marker(tmp_path):
    cell = {"model": AR, "rate": {"kind": "autoregressive"}, "tag": "b32"}
    with pytest.raises(SpecError, match="b<digits>"):
        make(tmp_path, [cell])


def test_nemotron_ar_keeps_refusing_hf_generate_and_derive(tmp_path):
    gen = RunConfig(model=AR, engine="hf-generate", batch_size=2)
    assert "hf-generate" in validate_config(gen)[0]
    loop = RunConfig(model=AR)
    assert validate_config(loop) == []
    batched = RunConfig(model=AR, engine="batched", batch_size=4)
    assert validate_config(batched) == []


def test_nemotron_diffusion_accepts_loop_and_batched():
    for engine, batch in (("loop", 1), ("batched", 8)):
        cfg = RunConfig(
            model=DLLM, planner="threshold-prefix", tau=0.9, engine=engine, batch_size=batch
        )
        assert validate_config(cfg) == [], engine


def test_nemotron_refuses_new_tokens_not_a_multiple_of_32(tmp_path):
    cfg = RunConfig(model=DLLM, planner="topk", k=2, max_new_tokens=48, engine="batched")
    assert "multiple of 32" in validate_config(cfg)[0]
    p = plan(make(tmp_path, [TOPK], max_new=80), runs_dir=tmp_path / "runs")
    assert any("multiple of 32" in problem for problem in p.problems)


# --- explicit profile permissions --------------------------------------------------------------


def test_profile_flags():
    from dllm_planners.runs.config import GROUPINGS

    assert V2_PROFILE.allows_threshold_prefix and set(V2_PROFILE.allowed_groupings) == set(
        GROUPINGS
    )
    assert NEMOTRON_PROFILE.allows_threshold_prefix
    assert NEMOTRON_PROFILE.allowed_groupings == ("co-reveal",)
    assert NEMOTRON_AR_PROFILE.allowed_groupings == ("co-reveal",)
    assert not NEMOTRON_AR_PROFILE.allows_threshold_prefix
    assert NEMOTRON_PROFILE.allows_length_bucketing and NEMOTRON_AR_PROFILE.allows_length_bucketing
    assert not V2_PROFILE.allows_length_bucketing
    for key in ("qwen3-0.6b-mdlm", "llada-8b-instruct", "qwen2.5-7b-instruct-ar"):
        assert not PROFILES[key].allows_threshold_prefix
        assert PROFILES[key].allowed_groupings == ("co-reveal",)


def test_v2_keeps_its_permissions():
    for grouping in ("one-per-word", "random-paced", "no-adjacent-pair", "shifted-boundary"):
        cfg = RunConfig(
            model=V2, planner="topk", k=2, grouping=grouping, engine="batched", batch_size=4
        )  # noqa: E501
        assert validate_config(cfg) == [], grouping
    assert validate_config(RunConfig(model=V2, planner="threshold-prefix", tau=0.9)) == []


def test_messages_no_longer_say_fast_dllm_v2_only_for_nemotron_permissions():
    llada = RunConfig(model="llada-8b-instruct", planner="threshold-prefix", tau=0.9)
    (msg,) = validate_config(llada)
    assert "threshold-prefix" in msg and "Nemotron" in msg
    words = RunConfig(model=DLLM, planner="topk", k=2, grouping="one-per-word")
    (msg,) = validate_config(words)
    assert "piece table" in msg


# --- batching key ------------------------------------------------------------------------------


def with_batching(cell, value):
    return {**cell, "rate": {**cell["rate"], "batching": value}}


def test_length_bucketed_slug_cell_and_plan(tmp_path):
    spec = make(
        tmp_path,
        [TOPK, with_batching(TOPK, "length-bucketed"), with_batching(AR_B, "length-bucketed")],
    )  # noqa: E501
    p = plan(spec, runs_dir=tmp_path / "runs")
    assert p.problems == [], p.problems
    slugs = [c.cell.slug for c in p.cells]
    assert slugs == ["k2-b32", "k4-b32", "k2-b32-lb", "k4-b32-lb", "ar-b32-lb"]
    padded, bucketed = p.cells[0].cell, p.cells[2].cell
    assert padded.config.batching == "padded" and bucketed.config.batching == "length-bucketed"
    assert padded.cell_id != bucketed.cell_id
    assert all(c.s_per_sample is not None for c in p.cells)


def test_explicit_padded_is_the_default_cell(tmp_path):
    (a, _) = expand(make(tmp_path, [TOPK], name="a"))
    (b, _) = expand(make(tmp_path, [with_batching(TOPK, "padded")], name="b"))
    assert a.cell_id == b.cell_id and a.slug == b.slug


def test_batching_refused_outside_nemotron_batched_cells(tmp_path):
    with pytest.raises(SpecError, match="batching"):
        make(
            tmp_path,
            [with_batching({"model": DLLM, "rate": {"kind": "topk", "k": [2]}}, "length-bucketed")],
        )  # noqa: E501
    with pytest.raises(SpecError, match="batching"):
        make(tmp_path, [with_batching(TOPK, "sorted")])
    v2 = {
        "model": V2,
        "rate": {
            "kind": "threshold",
            "tau": [0.9],
            "engine": "batched",
            "batch": [2],
            "batching": "length-bucketed",
        },
    }  # noqa: E501
    p = plan(make(tmp_path, [v2], name="v2"), runs_dir=tmp_path / "runs")
    assert any("length-bucketed" in problem for problem in p.problems), p.problems


@pytest.mark.parametrize("tag", ["lb", "lb-x"])
@pytest.mark.parametrize("cell", [TOPK, AR_B], ids=["topk", "ar"])
def test_tag_cannot_fake_the_length_bucketed_marker(tmp_path, tag, cell):
    with pytest.raises(SpecError, match="length-bucketed"):
        make(tmp_path, [{**cell, "tag": tag}])


def test_experiment_1_style_tags_still_parse(tmp_path):
    # Codex finding 8: `b16` on a Qwen AR cell and `lb` on a batched Fast-dLLM v2 cell were valid
    # before the Nemotron reservations and stay valid (those models cannot use the feature)
    qwen = {"model": "qwen3-0.6b-ar", "rate": {"kind": "autoregressive"}, "tag": "b16"}
    (cell,) = expand(make(tmp_path, [qwen], name="q"))
    assert cell.slug == "ar-b16"
    v2 = {
        "model": V2,
        "rate": {"kind": "threshold", "tau": [0.9], "engine": "batched", "batch": [2]},
        "tag": "lb",
    }
    (cell,) = expand(make(tmp_path, [v2], name="v"))
    assert cell.slug == "tau0.9-b2-lb"


def test_nemotron_keeps_its_mispairing_guards(tmp_path):
    # the reservations still hold where the feature exists: Nemotron AR `b<digits>`, Nemotron
    # batched `lb`; and `b<digits>` on a threshold/topk cell of any model, as before
    with pytest.raises(SpecError, match="b<digits>"):
        make(tmp_path, [{"model": AR, "rate": {"kind": "autoregressive"}, "tag": "b16"}])
    with pytest.raises(SpecError, match="b<digits>"):
        make(tmp_path, [{"model": V2, "rate": {"kind": "topk", "k": [2]}, "tag": "b16-x"}])
    with pytest.raises(SpecError, match="length-bucketed"):
        make(tmp_path, [{**TOPK, "tag": "lb"}], name="n")


def test_lb_tag_is_fine_on_a_loop_cell(tmp_path):
    loop = {"model": DLLM, "rate": {"kind": "topk", "k": [2]}, "tag": "lb"}
    (cell,) = expand(make(tmp_path, [loop]))
    assert cell.slug == "k2-lb"


def test_length_bucketed_batches_rule():
    from dllm_planners.speed.batching import batches_for, canonical_batches

    lens = {"a": 5, "b": 7, "c": 5, "d": 7, "e": 7, "f": 3}
    assert batches_for(lens, 2, "length-bucketed") == [["b", "d"], ["e"], ["a", "c"], ["f"]]
    assert batches_for(lens, 2, "padded") == canonical_batches(lens, 2)
    assert batches_for(lens, 2) == canonical_batches(lens, 2)
    with pytest.raises(ValueError):
        batches_for(lens, 2, "sorted")


def test_omit_when_default_keeps_v2_cell_ids():
    from dllm_planners.bench.spec import OMIT_WHEN_DEFAULT

    assert "batching" in OMIT_WHEN_DEFAULT


# --- plan fallback -----------------------------------------------------------------------------


def test_fallback_constants_for_both_nemotron_keys():
    assert FALLBACK_S_PER_SAMPLE[DLLM] > 0 and FALLBACK_S_PER_SAMPLE[AR] > 0


def test_qwen_ar_cells_stay_unmeasured(tmp_path):
    ar = {"model": "qwen3-0.6b-ar", "rate": {"kind": "autoregressive"}}
    (cell,) = plan(make(tmp_path, [ar]), runs_dir=tmp_path / "runs").cells
    assert cell.s_per_sample is None and cell.estimate_source == "unmeasured"


# --- KV policy and FLOP parser -----------------------------------------------------------------


def test_kv_policy_keeps_the_prefix_and_recomputes_the_block():
    from dllm_planners.speed.cost import KV_NEMOTRON, KVTraffic, kv_policy_for, kv_traffic

    assert kv_policy_for(DLLM) == KV_NEMOTRON
    assert kv_policy_for(AR) == "ar-dynamic-cache"
    assert kv_traffic(KV_NEMOTRON, "prefill", q_tokens=40, n_ctx=40) == KVTraffic(0, 40, 0)
    decode = kv_traffic(KV_NEMOTRON, "decode", q_tokens=32, n_ctx=72)
    assert (decode.read, decode.write) == (40, 0)  # the block reads the cache, writes nothing
    commit = kv_traffic(KV_NEMOTRON, "commit", q_tokens=32, n_ctx=72)
    assert (commit.read, commit.write) == (40, 32)


def test_flop_parser_reads_the_nemotron_config():
    from dllm_planners.speed.arch import dims_from_config

    for key in (DLLM, AR):
        dims = dims_from_config(json.loads((CONFIGS / f"{key}.json").read_text("utf-8")))
        assert (dims.n_layers, dims.d_model, dims.n_heads, dims.n_kv_heads) == (26, 3072, 32, 8)
        assert (dims.head_dim, dims.d_ff, dims.vocab_size) == (128, 9216, 131072)
        assert dims.family == "nemotron_labs_diffusion"
        assert not dims.tied_embeddings and not dims.qkv_bias and not dims.qk_norm


def test_flop_parser_refuses_a_block_diff_paradigm():
    from dllm_planners.speed.arch import dims_from_config

    raw = json.loads((CONFIGS / f"{DLLM}.json").read_text("utf-8"))
    with pytest.raises(ValueError, match="dlm_paradigm"):
        dims_from_config({**raw, "dlm_paradigm": "block_diff"})


# --- speed scripts -----------------------------------------------------------------------------


def test_speed_ar_refuses_the_same_weights_ar_key():
    from dllm_planners.speed.ar import ar_keys, require_ar_key

    assert AR not in ar_keys()
    with pytest.raises(ValueError, match="nemotron_smoke"):
        require_ar_key(AR)
    assert require_ar_key("qwen3-0.6b-ar")["paradigm"] == "autoregressive"


def test_speed_dllm_refuses_nemotron_naming_the_smoke_script(capsys):
    import importlib.util

    script = Path(__file__).resolve().parents[2] / "scripts" / "speed_dllm.py"
    spec = importlib.util.spec_from_file_location("speed_dllm_nem", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert DLLM not in module.batched_keys()
    with pytest.raises(SystemExit):
        module.main(["--model", DLLM])
    assert "nemotron_smoke.py" in capsys.readouterr().err


def test_serving_keeps_nemotron_on_the_loop():
    from dllm_planners.serving.types import is_batched_model

    assert is_batched_model(V2) and not is_batched_model(DLLM) and not is_batched_model(AR)


# --- batch adapter -----------------------------------------------------------------------------


def test_record_steps_false_records_no_forward_time():
    from dllm_planners.decoding.planners.planner import build_planner
    from dllm_planners.models.nemotron_batch import NemotronBatchAdapter
    from tests.support.stub_nemotron import StubNemotronModel

    prompts = [[5] * 12, [6] * 7]
    for mode in ("diffusion", "ar"):
        adapter = NemotronBatchAdapter(StubNemotronModel(), mode=mode)
        planner = build_planner("threshold-prefix", tau=0.9) if mode == "diffusion" else None
        out = adapter.decode(prompts, 32, planner=planner, record_steps=False)
        assert all(row.counters.t_forward_s == 0.0 for row in out.rows), mode
        assert all(row.steps == () for row in out.rows)
        assert out.wall_s > 0.0


def test_ar_name_is_the_same_in_the_loop_and_batched_adapters(monkeypatch):
    from dllm_planners.models import nemotron_ar, nemotron_batch
    from dllm_planners.models.registry import get_entry
    from tests.support.stub_nemotron import StubNemotronModel

    fake = lambda entry, dtype, device="cuda": (StubNemotronModel(), None)  # noqa: E731
    monkeypatch.setattr(nemotron_ar, "load_nemotron", fake)
    monkeypatch.setattr(nemotron_batch, "load_nemotron", fake)
    entry = get_entry(AR)
    single, _ = nemotron_ar.load_nemotron_ar(entry, torch.float32, device="cpu", pair=DLLM)
    batch, _ = nemotron_batch.load_nemotron_ar_batch(entry, torch.float32, device="cpu", pair=DLLM)
    assert single.spec.name == batch.spec.name == entry["hf_id"]
    assert batch.decoding_record(64)["max_new_tokens"] == 64
