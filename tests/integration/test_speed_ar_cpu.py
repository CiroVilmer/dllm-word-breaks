"""`run_speed` on a tiny random AR model on CPU (no weights, no GPU): scope, schema, sync
discipline, OOM handling, padding and the script's refusal of dLLM keys."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from dllm_planners.models.ar import PairSpec, generate_greedy
from dllm_planners.speed.ar import (
    default_generate,
    memory_check_alignment,
    memory_check_ar,
    run_ladder,
    run_speed,
)
from dllm_planners.speed.batching import canonical_batches
from tests.support.tiny_ar import prompt_ids, tiny_ar_model

ROOT = Path(__file__).resolve().parents[2]
PAIR = PairSpec(stop_ids=(5,), prompt="dllm-ids", dllm="qwen3-0.6b-mdlm")
KEY = "qwen3-0.6b-ar"
SCHEMA_KEYS = {
    "scope", "model", "revision", "pairs_with", "batch", "max_new_tokens", "fixed_length",
    "warmup", "repeats", "tokens_per_s", "latency_s", "peak_vram_gib", "oom_at_batch", "env",
}  # fmt: skip


def _prompts():
    """Item id -> prompt ids (as the script passes the bench items)."""
    return {"a": prompt_ids(5, seed=1), "b": prompt_ids(8, seed=2), "c": prompt_ids(3, seed=3)}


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
    # canonical batches never cycle: batch 4 over 3 prompts is one batch of 3 rows
    def gen(m, ids, mask, cfg):
        if ids.shape[0] >= 3:
            raise torch.cuda.OutOfMemoryError("fake")
        return default_generate(m, ids, mask, cfg)

    model = tiny_ar_model("qwen2")
    out = _run(model, batch=4, generate=gen)
    # `batch` and `oom_at_batch` are the realized size (3 rows), `batch_requested` the asked one
    assert out["oom_at_batch"] == 3 and out["tokens_per_s"] is None and out["latency_s"] is None
    assert out["batch"] == 3 and out["batch_requested"] == 4
    ladder = run_ladder(
        16, model=model, tokenizer=None, prompts=_prompts(), model_key=KEY, pair=PAIR,
        max_new_tokens=4, fixed_length=False, warmup=0, repeats=1, sync=lambda: None, generate=gen,
    )  # fmt: skip
    assert [r["batch_requested"] for r in ladder] == [1, 2, 4]
    assert [r["batch"] for r in ladder] == [1, 2, 3]
    assert [r["oom_at_batch"] for r in ladder] == [None, None, 3]


def test_ladder_stops_after_the_first_rung_covering_all_prompts():
    ladder = run_ladder(
        16, model=tiny_ar_model("qwen2"), tokenizer=None, prompts=_prompts(), model_key=KEY,
        pair=PAIR, max_new_tokens=3, fixed_length=False, warmup=0, repeats=1, sync=lambda: None,
    )  # fmt: skip
    # 3 prompts: rung 4 already runs all 3 in one batch; 8 and 16 would duplicate it
    assert [r["batch_requested"] for r in ladder] == [1, 2, 4]
    assert [r["batch"] for r in ladder] == [1, 2, 3]
    assert all(r["oom_at_batch"] is None for r in ladder)
    assert "batch" in ladder[0]["definitions"] and "batch_requested" in ladder[0]["definitions"]


@pytest.mark.parametrize("where", ["run", "memory"])
def test_cublas_alloc_failure_is_an_oom(where):
    def gen(m, ids, mask, cfg):
        raise RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate`")

    model = tiny_ar_model("qwen2")
    if where == "run":
        out = _run(model, batch=2, generate=gen)
        assert out["oom_at_batch"] == 2 and out["tokens_per_s"] is None
        assert "CUBLAS_STATUS_ALLOC_FAILED" in out["error"]
    else:
        out = memory_check_ar(
            model, _prompts(), model_key=KEY, pair=PAIR, batch=2, max_new_tokens=4, generate=gen
        )
        assert out["oom"] is True and "CUBLAS_STATUS_ALLOC_FAILED" in out["error"]


@pytest.mark.parametrize("where", ["run", "memory"])
def test_other_errors_reraise(where):
    def gen(m, ids, mask, cfg):
        raise RuntimeError("not memory")

    model = tiny_ar_model("qwen2")
    with pytest.raises(RuntimeError, match="not memory"):
        if where == "run":
            _run(model, generate=gen)
        else:
            memory_check_ar(model, _prompts(), model_key=KEY, pair=PAIR, batch=2, generate=gen)


def test_memory_check_alignment_records_the_tokens_used():
    align = {
        "limit": 4, "max_new_tokens": 6, "dtype": "bf16", "warnings": [], "overrides": [],
        "bench_cell": {"source": "ar-cell", "max_new_tokens": 6}, "matches_bench": True,
    }  # fmt: skip
    out = memory_check_alignment(align, 1280)
    assert out["max_new_tokens"] == 1280 and out["warnings"] == [] and out["overrides"] == []
    assert out["matches_bench"] is True
    assert out["intended_overrides"] == [
        {"field": "max_new_tokens", "bench": 6, "used": 1280, "reason": "memory check"}
    ]
    assert align["max_new_tokens"] == 6  # input not mutated


def test_fixed_length_counts_exactly_n_tokens():
    out = _run(tiny_ar_model("llama"), fixed_length=True, max_new_tokens=7)
    assert {r["new_tokens"] for r in out["per_request"]} == {7}


def test_batched_left_padding_matches_single_prompt_greedy():
    model = tiny_ar_model("qwen3")
    prompts = _prompts()
    out = _run(model, batch=3, warmup=0, repeats=1, max_new_tokens=8)
    singles = {}
    for item_id, p in prompts.items():
        full = generate_greedy(model, p, PAIR.stop_ids, PAIR.stop_ids[0], 8)[len(p) :]
        n = next((i + 1 for i, t in enumerate(full) if t in PAIR.stop_ids), len(full))
        singles[item_id] = n
    assert {r["id"]: r["new_tokens"] for r in out["per_request"]} == singles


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

    def run(*extra, glob="*-b1.json"):
        out = tmp_path / "out"
        argv = ["--model", "qwen3-0.6b-ar", "--spec", str(spec_path), "--out-dir", str(out)]
        script.main([*argv, "--warmup", "0", "--repeats", "1", *extra])
        files = sorted(out.glob(glob))
        return json.loads(files[-1].read_text(encoding="utf-8")), spec_path

    run.script = script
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
    from types import SimpleNamespace

    script = _load_script()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def no_load(*args, **kwargs):  # a guard regression must fail here, never load real weights
        raise AssertionError("the usage error must come before any model load")

    profile = SimpleNamespace(loader=no_load, loader_kwargs=lambda cfg: {})
    monkeypatch.setattr(script, "PROFILES", {"qwen2.5-7b-instruct-ar": profile})
    with pytest.raises(SystemExit) as exc:
        script.main(["--model", "qwen2.5-7b-instruct-ar"])
    assert exc.value.code == 2
    assert "--pairs-with" in capsys.readouterr().err


# --- comparability contract with speed/dllm.py (canonical batches, outputs, words, memory) ---

STOP_EARLY = 61  # the tiny qwen2 (seed 0) emits it within 5 greedy tokens for prompts a, b, d
PAIR_EARLY = PairSpec(stop_ids=(STOP_EARLY,), prompt="dllm-ids", dllm="qwen3-0.6b-mdlm")
FIVE = {
    "a": prompt_ids(5, seed=1),
    "b": prompt_ids(8, seed=2),
    "c": prompt_ids(3, seed=3),
    "d": prompt_ids(6, seed=4),
    "e": prompt_ids(4, seed=5),
}
LENS = {k: int(v.numel()) for k, v in FIVE.items()}


class Recorder:
    """`generate` that records each call's ids, config and new ids."""

    def __init__(self):
        self.calls = []

    def __call__(self, m, ids, mask, cfg):
        new = default_generate(m, ids, mask, cfg)
        self.calls.append((ids, cfg, new))
        return new


class FakeMemory:
    def __init__(self):
        self.events = []

    def reset(self):
        self.events.append("reset")

    def allocated(self):
        return 3 * 1024**3

    def reserved(self):
        return 5 * 1024**3


def _decode_text(ids):
    return " ".join(f"w{t}" for t in ids)


def _run5(**kw):
    base = dict(
        model_key=KEY, pair=PAIR_EARLY, batch=2, max_new_tokens=10, fixed_length=False,
        warmup=0, repeats=1, sync=lambda: None,
    )  # fmt: skip
    base.update(kw)
    return run_speed(tiny_ar_model("qwen2"), None, FIVE, **base)


def test_batches_are_canonical_and_never_cycled():
    rec = Recorder()
    out = _run5(generate=rec, repeats=2)
    expected = canonical_batches(LENS, 2)
    assert expected == [["b", "d"], ["a", "e"], ["c"]]
    assert out["batches"] == expected
    assert [ids.shape[0] for ids, _, _ in rec.calls] == [2, 2, 1] * 2  # last batch keeps 1 row
    assert [b["ids"] for b in out["per_batch"]] == expected * 2
    assert [b["repeat"] for b in out["per_batch"]] == [0, 0, 0, 1, 1, 1]
    for rep in (0, 1):
        ids = [i for b in out["per_batch"] if b["repeat"] == rep for i in b["ids"]]
        assert sorted(ids) == sorted(FIVE)  # every prompt exactly once per repeat
    assert out["n_requests_per_repeat"] == 5 and len(out["per_request"]) == 10
    assert "duplicated_prompts_in_batch" not in out
    assert out["bucket_rule"].startswith("prompt length descending")


def test_output_ids_returned_per_request():
    rec = Recorder()
    out = _run5(generate=rec, decode_text=_decode_text)
    stopped = 0
    for entry, (_, _, new) in zip(out["per_batch"], rec.calls, strict=True):
        assert len(entry["output_ids"]) == len(entry["ids"]) == len(entry["tokens"])
        for row, ids, n, w in zip(
            new.tolist(), entry["output_ids"], entry["tokens"], entry["words"], strict=True
        ):
            assert n == len(ids) <= 10
            assert ids == row[:n]  # generated ids only, cut after the first stop
            if STOP_EARLY in ids:
                stopped += 1
                assert ids.index(STOP_EARLY) == n - 1  # first stop, inclusive
                assert w == n - 1  # the stop id is special: not a word
            else:
                assert n == 10 and w == n
    assert stopped >= 2, "the tiny model must stop some rows early"
    tokens = sum(n for b in out["per_batch"] for n in b["tokens"])
    words = sum(n for b in out["per_batch"] for n in b["words"])
    walls = sum(b["wall_s"] for b in out["per_batch"])
    assert out["tokens_per_s"] == pytest.approx(tokens / walls)
    assert out["words_per_s"] == pytest.approx(words / walls)
    assert out["tokens_total"] == tokens and out["words_total"] == words
    by_id = {r["id"]: r["new_tokens"] for r in out["per_request"]}
    assert by_id == {
        i: n for b in out["per_batch"] for i, n in zip(b["ids"], b["tokens"], strict=True)
    }
    assert out["scope"] == "ar-only"
    json.loads(json.dumps(out))


def test_words_null_without_decoder():
    out = _run5()
    assert out["words_per_s"] is None and out["words_total"] is None
    assert all(b["words"] is None for b in out["per_batch"])


def test_reserved_memory_reported(monkeypatch):
    mem = FakeMemory()
    out = _run5(memory=mem, warmup=1)
    assert out["peak_allocated_gib"] == 3.0 and out["peak_reserved_gib"] == 5.0
    assert out["peak_vram_gib"] == 3.0  # the allocated peak, kept for older readers
    assert mem.events == ["reset"]  # after warmup, before the timed calls
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cpu = _run5()
    assert cpu["peak_reserved_gib"] is None and cpu["peak_allocated_gib"] is None
    assert cpu["peak_vram_gib"] is None


def test_oom_record_keeps_the_schema():
    def gen(m, ids, mask, cfg):
        raise torch.cuda.OutOfMemoryError("fake")

    out = _run5(generate=gen)
    assert out["oom_at_batch"] == 2 and out["per_batch"] == []
    assert out["words_per_s"] is None and out["peak_reserved_gib"] is None
    assert out["batches"] == canonical_batches(LENS, 2)


def test_memory_check_forces_length():
    model = tiny_ar_model("qwen2")
    natural = _run5()
    first = natural["per_batch"][0]
    assert first["ids"] == ["b", "d"] and min(first["tokens"]) < 10  # unforced: rows stop early
    rec, mem = Recorder(), FakeMemory()
    out = memory_check_ar(
        model, FIVE, model_key=KEY, pair=PAIR_EARLY, batch=2, max_new_tokens=10,
        generate=rec, memory=mem,
    )  # fmt: skip
    assert out["oom"] is False and out["scope"] == "ar-only" and out["kind"] == "memory_check"
    assert out["ids"] == ["b", "d"]  # the longest prompts (first canonical batch)
    assert out["prompt_lens"] == [8, 6] and out["batch"] == 2
    assert out["new_tokens"] == [10, 10]  # every row has exactly max_new_tokens new tokens
    ((_, cfg, new),) = rec.calls
    assert cfg.min_new_tokens == cfg.max_new_tokens == 10 and tuple(new.shape) == (2, 10)
    assert out["min_new_tokens"] == 10
    assert out["peak_allocated_gib"] == 3.0 and out["peak_reserved_gib"] == 5.0
    assert mem.events == ["reset"]
    assert set(out["env"]) >= {"gpu", "torch", "transformers"}
    json.loads(json.dumps(out))


def test_memory_check_defaults_and_cpu_null(monkeypatch):
    import inspect

    params = inspect.signature(memory_check_ar).parameters
    assert params["batch"].default == 16 and params["max_new_tokens"].default == 1280
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out = memory_check_ar(
        tiny_ar_model("qwen2"), FIVE, model_key=KEY, pair=PAIR_EARLY, max_new_tokens=4
    )
    assert out["batch"] == 5 and out["batch_requested"] == 16
    assert out["new_tokens"] == [4] * 5
    assert out["peak_allocated_gib"] is None and out["peak_reserved_gib"] is None


def test_memory_check_oom():
    def gen(m, ids, mask, cfg):
        raise torch.cuda.OutOfMemoryError("fake")

    out = memory_check_ar(
        tiny_ar_model("qwen2"), FIVE, model_key=KEY, pair=PAIR_EARLY, batch=2, max_new_tokens=4,
        generate=gen,
    )  # fmt: skip
    assert out["oom"] is True and out["new_tokens"] is None and out["peak_reserved_gib"] is None
    assert "fake" in out["error"]


def test_cli_memory_check(cli, capsys):
    run, _ = cli
    result, _ = run(
        "--pairs-with", "qwen3-0.6b-mdlm", "--memory-check", "--max-new-tokens", "5",
        glob="*-b4-memory.json",  # the file name carries the realized batch, not 16
    )  # fmt: skip
    assert result["kind"] == "memory_check" and result["oom"] is False
    assert result["batch_requested"] == 16 and result["batch"] == 4  # the 4 bench-cell items
    assert result["new_tokens"] == [5, 5, 5, 5]
    assert result["reached_cap"] is True and result["lang"] is None
    assert result["item_ids"] == sorted(i for i in result["ids"]) and result["started_at_utc"]
    assert result["model"] == "qwen3-0.6b-ar" and result["git"]
    align = result["bench_alignment"]
    assert align["limit"] == 4 and align["max_new_tokens"] == 5  # the value actually used
    assert align["intended_overrides"][0]["field"] == "max_new_tokens"
    assert align["matches_bench"] is True and "warning" not in capsys.readouterr().err


def test_cli_ladder_files_carry_realized_batches(cli, tmp_path):
    run, _ = cli
    run("--pairs-with", "qwen3-0.6b-mdlm", "--max-batch", "8")
    names = sorted(p.name.rsplit("-", 1)[1] for p in (tmp_path / "out").glob("*.json"))
    assert names == ["b1.json", "b2.json", "b4.json"]  # 4 prompts: rung 4 covers them, stop


@pytest.mark.parametrize("flag", [["--max-batch", "0"], ["--memory-check", "--max-batch", "0"],
                                  ["--memory-check", "--max-new-tokens", "0"]])  # fmt: skip
def test_cli_zero_is_a_usage_error(cli, flag):
    run, _ = cli
    with pytest.raises(SystemExit) as exc:
        run("--pairs-with", "qwen3-0.6b-mdlm", *flag)
    assert exc.value.code == 2


def test_cli_batches_use_bench_item_ids(cli):
    from dllm_planners.bench.spec import load_spec, select_items

    run, _ = cli
    result, spec_path = run("--pairs-with", "qwen3-0.6b-mdlm")
    ids = {i.id for i in select_items(load_spec(spec_path).items, 4)}
    assert {i for b in result["batches"] for i in b} == ids
    assert [b["ids"] for b in result["per_batch"]] == result["batches"]
    assert "peak_reserved_gib" in result


def test_ar_words_are_letter_words_as_the_dllm_side():
    """The AR side's words are the dLLM side's `count_words` (`\\p{L}+` letter runs, stop ids
    special): with a decoder whose pieces glue letters to digits ("a12a13"), each row's words
    equal `dllm.count_words` on its output ids, not the `\\S+` count (one chunk)."""
    from dllm_planners.speed.dllm import count_words
    from dllm_planners.tokenization.words import WordMap

    def decode(ids):
        return "".join(f"a{t}" for t in ids)

    out = _run5(generate=Recorder(), decode_text=decode)
    special = frozenset(PAIR_EARLY.stop_ids)
    checked = 0
    for entry in out["per_batch"]:
        for ids, words in zip(entry["output_ids"], entry["words"], strict=True):
            assert words == count_words(decode, ids, special)
            body = [t for t in ids if t not in special]
            assert words == len(body)  # one letter run per piece
            if len(body) > 1:
                assert len(WordMap.from_token_ids(decode, ids, special).words) == 1  # \S+
                checked += 1
    assert checked > 0


def test_memory_check_reached_cap_false_when_the_output_is_short():
    def short(model, ids, mask, cfg):
        return torch.zeros((ids.shape[0], cfg.max_new_tokens - 1), dtype=torch.long)

    out = memory_check_ar(
        tiny_ar_model("qwen2"), _prompts(), model_key=KEY, pair=PAIR, batch=3,
        max_new_tokens=6, generate=short, lang="en",
    )  # fmt: skip
    assert out["new_tokens"] == [5, 5, 5] and out["reached_cap"] is False
    assert out["lang"] == "en" and out["item_ids"] == ["a", "b", "c"]


def test_run_speed_header_fields_and_prompt_lens():
    prompts = _prompts()
    ds = {"path": "x.jsonl", "sha256": "abc", "overrides_spec": True}
    out = _run(tiny_ar_model("qwen2"), batch=2, lang="es", dataset=ds)
    assert out["lang"] == "es" and out["dataset"] == ds and out["started_at_utc"]
    assert out["item_ids"] == sorted(prompts)
    for b in out["per_batch"]:
        assert b["prompt_lens"] == [int(prompts[i].numel()) for i in b["ids"]]


# --- exact batch, per-language items, dataset override (checkpoint 0 smoke) ---


@pytest.fixture
def smoke_cli(cli, monkeypatch, tmp_path):
    """`cli` plus a 50 es + 50 en dataset (`--dataset`) and a spy on the script's `run_speed`."""
    from tests.support.speed_items import synthetic_items, write_dataset

    run, _ = cli
    script = run.script
    data = write_dataset(tmp_path / "pilot.jsonl", synthetic_items(50))
    batches = []
    real = script.run_speed

    def spy(*args, **kwargs):
        batches.append(kwargs["batch"])
        return real(*args, **kwargs)

    monkeypatch.setattr(script, "run_speed", spy)

    def go(*extra, glob="*.json"):
        argv = ["--pairs-with", "qwen3-0.6b-mdlm", "--dataset", str(data), *extra]
        result, _ = run(*argv, glob=glob)
        return result

    return go, batches, data


def test_cli_batch_runs_exactly_that_batch(smoke_cli, tmp_path):
    go, batches, data = smoke_cli
    result = go("--lang", "es", "--limit", "48", "--batch", "8", "--require-full-batches")
    assert batches == [8]  # never 1, 2, 4
    assert [p.name.rsplit("-", 1)[1] for p in (tmp_path / "out").glob("*.json")] == ["b8.json"]
    assert result["n_prompts"] == 48 and result["batch"] == 8 and result["lang"] == "es"
    assert [len(b) for b in result["batches"]] == [8] * 6
    assert all(i.startswith("mgsm-es-") for b in result["batches"] for i in b)
    assert result["item_ids"] == [f"mgsm-es-{n:04d}" for n in range(1, 49)]
    assert result["dataset"]["path"] == str(data) and result["dataset"]["overrides_spec"] is True
    assert result["dataset"]["sha256"] and result["started_at_utc"]
    assert all(len(b["prompt_lens"]) == 8 for b in result["per_batch"])


def test_cli_batch_one_on_all_50_items(smoke_cli):
    go, batches, _ = smoke_cli
    result = go("--lang", "en", "--limit", "50", "--batch", "1", "--require-full-batches")
    assert batches == [1] and result["n_prompts"] == 50 and result["lang"] == "en"


def test_cli_batch_and_max_batch_are_exclusive(smoke_cli):
    go, batches, _ = smoke_cli
    with pytest.raises(SystemExit) as exc:
        go("--batch", "8", "--max-batch", "16")
    assert exc.value.code == 2 and batches == []


def test_cli_require_full_batches_refuses_50_items(smoke_cli, capsys):
    go, batches, _ = smoke_cli
    with pytest.raises(SystemExit) as exc:
        go("--lang", "es", "--limit", "50", "--batch", "16", "--require-full-batches")
    assert exc.value.code == 2 and batches == []
    assert "multiple of batch 16" in capsys.readouterr().err


def test_cli_lang_filter_needs_items_of_that_language(cli, tmp_path):
    from tests.support.speed_items import synthetic_items, write_dataset

    run, _ = cli
    data = write_dataset(tmp_path / "es-only.jsonl", synthetic_items(5, langs=("es",)))
    with pytest.raises(SystemExit) as exc:
        run("--pairs-with", "qwen3-0.6b-mdlm", "--dataset", str(data), "--lang", "en")
    assert exc.value.code == 2
