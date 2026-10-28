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


SPEC_CELLS = """  - model: qwen3-0.6b-mdlm
    block_size: 32
    rate: {kind: steps_fraction, values: [1, 2]}
    limit: 10
  - model: qwen3-0.6b-ar
    pairs_with: qwen3-0.6b-mdlm
    rate: {kind: autoregressive}
    limit: 4
"""


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """The script's `main` on CPU: tiny model, stub loader and prompt encoder, no-op sync."""
    from types import SimpleNamespace

    script = _load_script()
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(
        "name: cli-test\n"
        f"dataset: {(ROOT / 'datasets' / 'es-handwritten-v1.jsonl').as_posix()}\n"
        f"max_new_tokens: 6\nseeds: [0]\ncells:\n{SPEC_CELLS}",
        encoding="utf-8",
    )
    model = tiny_ar_model("qwen2")
    adapter = SimpleNamespace(model=model, pad_id=0, attn_implementation="sdpa")
    profile = SimpleNamespace(loader=lambda *a, **k: (adapter, None), loader_kwargs=lambda c: {})
    texts: list[str] = []

    def encoder(cfg, tokenizer, device):
        def encode(text, chat):
            texts.append(text)
            return prompt_ids(5, seed=len(texts))

        return encode

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(script, "PROFILES", {"qwen3-0.6b-ar": profile})
    monkeypatch.setattr(script, "prompt_encoder", encoder)

    def run(*extra):
        out = tmp_path / "out"
        argv = ["--model", "qwen3-0.6b-ar", "--spec", str(spec_path), "--out-dir", str(out)]
        script.main([*argv, "--warmup", "0", "--repeats", "1", *extra])
        files = sorted(out.glob("*-b1.json"))
        return json.loads(files[-1].read_text(encoding="utf-8")), spec_path

    return run, texts


def test_cli_times_exactly_the_bench_cell_prompts(cli, capsys):
    from dllm_planners.bench.spec import load_spec, select_items

    run, texts = cli
    result, spec_path = run("--pairs-with", "qwen3-0.6b-mdlm")
    expected = [i.text for i in select_items(load_spec(spec_path).items, 4)]  # the AR cell limit
    assert texts == expected and result["n_prompts"] == 4
    align = result["bench_alignment"]
    assert align["matches_bench"] is True and align["overrides"] == []
    assert align["bench_cell"]["source"] == "ar-cell"
    assert "warning" not in capsys.readouterr().err
    assert result["attn_implementation"] == "sdpa"


def test_cli_override_is_recorded_and_warned(cli, capsys):
    run, texts = cli
    result, _ = run("--pairs-with", "qwen3-0.6b-mdlm", "--limit", "6", "--max-new-tokens", "5")
    assert len(texts) == 6 and result["n_prompts"] == 6 and result["max_new_tokens"] == 5
    align = result["bench_alignment"]
    assert align["matches_bench"] is False
    assert {o["field"] for o in align["overrides"]} == {"limit", "max_new_tokens"}
    err = capsys.readouterr().err
    assert err.count("differs from bench cell") == 2


def test_cli_multi_pair_model_without_pairs_with_is_a_usage_error(monkeypatch, capsys):
    script = _load_script()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(SystemExit) as exc:
        script.main(["--model", "qwen2.5-7b-instruct-ar"])
    assert exc.value.code == 2
    assert "--pairs-with" in capsys.readouterr().err
