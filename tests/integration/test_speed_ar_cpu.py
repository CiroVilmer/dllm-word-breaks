"""`run_speed` on a tiny random AR model on CPU (no weights, no GPU): scope, schema, sync
discipline, OOM handling, padding and the script's refusal of dLLM keys."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from dllm_planners.models.ar import PairSpec, generate_greedy
from dllm_planners.speed.ar import default_generate, run_ladder, run_speed
from tests.support.tiny_ar import prompt_ids, tiny_ar_model

ROOT = Path(__file__).resolve().parents[2]
PAIR = PairSpec(stop_ids=(5,), prompt="dllm-ids", dllm="qwen3-0.6b-mdlm")
KEY = "qwen3-0.6b-ar"
SCHEMA_KEYS = {
    "scope", "model", "revision", "pairs_with", "batch", "max_new_tokens", "fixed_length",
    "warmup", "repeats", "tokens_per_s", "latency_s", "peak_vram_gib", "oom_at_batch", "env",
}  # fmt: skip


def _prompts():
    return [prompt_ids(5, seed=1), prompt_ids(8, seed=2), prompt_ids(3, seed=3)]


def _run(model, **kw):
    base = dict(
        model_key=KEY, pair=PAIR, batch=1, max_new_tokens=6, fixed_length=False,
        warmup=1, repeats=2, sync=lambda: None,
    )  # fmt: skip
    base.update(kw)
    return run_speed(model, None, _prompts(), **base)


def test_speed_scope_ar_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # also true on a GPU laptop
    out = _run(tiny_ar_model("qwen2"))
    assert out["scope"] == "ar-only"
    assert "no dLLM speed" in out["scope_note"]
    assert out["env"]["cuda"] is None and out["env"]["gpu"] is None
    assert out["peak_vram_gib"] is None and out["oom_at_batch"] is None
    assert SCHEMA_KEYS <= set(out)
    assert out["pairs_with"] == "qwen3-0.6b-mdlm" and out["revision"]
    assert out["tokens_per_s"] > 0
    assert set(out["latency_s"]) >= {"p50", "p90"}
    assert out["latency_s"]["n"] == 2 * 3  # repeats x batches, warmup excluded
    assert len(out["per_request"]) == 6
    json.dumps(out)  # serialisable


def test_speed_refuses_dllm_key():
    with pytest.raises(ValueError, match="qwen3-0.6b-ar"):
        _run(tiny_ar_model("qwen2"), model_key="fast-dllm-v2-1.5b")


def test_speed_sync_only_at_ends():
    events = []
    model = tiny_ar_model("qwen2")

    def gen(m, ids, mask, cfg):
        events.append("gen")
        return default_generate(m, ids, mask, cfg)

    out = _run(model, sync=lambda: events.append("sync"), generate=gen, warmup=2, repeats=3)
    n_timed = 3 * 3
    assert events.count("sync") == 2 * n_timed
    assert events.count("gen") == 2 + n_timed  # warmup runs are not synced or timed
    timed = events[2:]  # the two warmup gens come first
    assert timed == ["sync", "gen", "sync"] * n_timed
    assert out["latency_s"]["n"] == n_timed


def test_speed_oom_recorded_and_ladder_stops():
    def gen(m, ids, mask, cfg):
        if ids.shape[0] >= 4:
            raise torch.cuda.OutOfMemoryError("fake")
        return default_generate(m, ids, mask, cfg)

    model = tiny_ar_model("qwen2")
    out = _run(model, batch=4, generate=gen)
    assert out["oom_at_batch"] == 4 and out["tokens_per_s"] is None and out["latency_s"] is None
    ladder = run_ladder(
        16, model=model, tokenizer=None, prompts=_prompts(), model_key=KEY, pair=PAIR,
        max_new_tokens=4, fixed_length=False, warmup=0, repeats=1, sync=lambda: None, generate=gen,
    )  # fmt: skip
    assert [r["batch"] for r in ladder] == [1, 2, 4]
    assert [r["oom_at_batch"] for r in ladder] == [None, None, 4]


def test_fixed_length_counts_exactly_n_tokens():
    out = _run(tiny_ar_model("llama"), fixed_length=True, max_new_tokens=7)
    assert {r["new_tokens"] for r in out["per_request"]} == {7}


def test_batched_left_padding_matches_single_prompt_greedy():
    model = tiny_ar_model("qwen3")
    prompts = _prompts()
    out = _run(model, batch=3, warmup=0, repeats=1, max_new_tokens=8)
    singles = []
    for p in prompts:
        full = generate_greedy(model, p, PAIR.stop_ids, PAIR.stop_ids[0], 8)[len(p) :]
        n = next((i + 1 for i, t in enumerate(full) if t in PAIR.stop_ids), len(full))
        singles.append(n)
    assert [r["new_tokens"] for r in out["per_request"]] == singles


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "speed_ar_script", ROOT / "scripts" / "speed_ar.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_refuses_dllm_key(capsys):
    script = _load_script()
    with pytest.raises(SystemExit) as exc:
        script.main(["--model", "fast-dllm-v2-1.5b"])
    assert exc.value.code == 2
    assert "qwen2.5-1.5b-instruct-ar" in capsys.readouterr().err
