"""`run_speed_dllm` and `memory_check` (speed/dllm.py) on the CPU batch stub: timing discipline,
no trace records in the timed call, per-row outputs for check d, token counting up to the first
stop, and the forced-length memory check. No weights, no GPU."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from dllm_planners.decoding import batch_loop
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter
from dllm_planners.speed import dllm as speed_dllm
from dllm_planners.speed.batching import canonical_batches
from dllm_planners.speed.dllm import memory_check, run_speed_dllm
from tests.support.stub_v2_batch import StubV2BatchModel

ROOT = Path(__file__).resolve().parents[2]
MASK, STOP, PAD = 63, 62, 61
TAU = 0.9
MNT = 64
LENS = {"a": 5, "b": 40, "c": 33, "d": 70, "e": 12}


def make_prompts(lens=LENS, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return {k: torch.randint(0, 50, (n,), generator=gen) for k, n in lens.items()}


def make_adapter(stop_rate=0.0, seed=1):
    model = StubV2BatchModel(seed=seed, stop_rate=stop_rate)
    return FastDLLMv2BatchAdapter(model, mask_id=MASK, stop_id=STOP, pad_id=PAD)


def decode_text(ids):
    return " ".join(f"w{i}" for i in ids)


def _run(adapter, prompts, **kw):
    base = dict(
        batch=2, max_new_tokens=MNT, tau=TAU, finished_rows="keep", warmup=1, repeats=2,
        sync=lambda: None, clock=iter(range(10_000)).__next__, decode_text=decode_text,
    )  # fmt: skip
    base.update(kw)
    return run_speed_dllm(adapter, prompts, **base)


class Spy:
    """Wraps `decode_batch`, logging each call and keeping its kwargs and result."""

    def __init__(self, events):
        self.events = events
        self.calls = []

    def __call__(self, adapter, prompts, max_new_tokens, **kwargs):
        self.events.append("decode")
        res = batch_loop.decode_batch(adapter, prompts, max_new_tokens, **kwargs)
        self.calls.append((kwargs, res))
        return res


def test_one_sync_pair_per_batch(monkeypatch):
    events = []
    spy = Spy(events)
    monkeypatch.setattr(speed_dllm, "decode_batch", spy)
    out = _run(make_adapter(), make_prompts(), sync=lambda: events.append("sync"), warmup=2)
    n_batches = len(canonical_batches(LENS, 2))  # 3: [d, b], [c, e], [a]
    n_timed = 2 * n_batches
    assert events[:2] == ["decode", "decode"]  # warmup: never synced, never timed
    assert events[2:] == ["sync", "decode", "sync"] * n_timed
    assert out["latency_s"]["n"] == n_timed
    assert len(out["per_batch"]) == n_timed
    # wall clock is the injected clock around the call, never the loop's own wall_s
    assert {b["wall_s"] for b in out["per_batch"]} == {1}


def test_no_trace_records_in_timed_path(monkeypatch):
    spy = Spy([])
    monkeypatch.setattr(speed_dllm, "decode_batch", spy)
    adapter = make_adapter(stop_rate=0.02)
    _run(adapter, make_prompts(), warmup=0, repeats=1)
    assert spy.calls
    for kwargs, res in spy.calls:
        assert kwargs["selection"] == "threshold" and kwargs["tau"] == TAU
        assert kwargs["record_steps"] is False and kwargs["finished_rows"] == "keep"
        assert all(row.steps == () for row in res.rows)
    assert adapter.last_logits is None


def test_no_loop_sync_inside_the_timed_call(monkeypatch):
    """`batch_loop._now` is the loop's synchronizing clock (it calls torch.cuda.synchronize on a
    CUDA device). The spy counts every call, whatever the device, so the test fails if the timed
    path (threshold, record_steps=False) ever reaches it; the planner path with records is the
    positive control that the spy sees the calls."""
    calls = []

    def spy(device):
        calls.append(device)
        return 0.0

    monkeypatch.setattr(batch_loop, "_now", spy)
    syncs = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: syncs.append(1))
    _run(make_adapter(stop_rate=0.02), make_prompts())
    assert calls == [] and syncs == []
    batch_loop.decode_batch(
        make_adapter(),
        [make_prompts()["b"]],
        MNT,
        selection="planner",
        planner=build_planner("threshold", tau=TAU),
    )
    assert calls  # control: the recording path does use the synchronizing clock


def test_output_ids_saved_per_row(monkeypatch):
    spy = Spy([])
    monkeypatch.setattr(speed_dllm, "decode_batch", spy)
    prompts = make_prompts()
    out = _run(make_adapter(stop_rate=0.02), prompts, warmup=0, repeats=2)
    assert out["batches"] == canonical_batches(LENS, 2)
    assert [b["ids"] for b in out["per_batch"]] == out["batches"] * 2
    assert [b["repeat"] for b in out["per_batch"]] == [0, 0, 0, 1, 1, 1]
    for entry, (_, res) in zip(out["per_batch"], spy.calls, strict=True):
        assert len(entry["output_ids"]) == len(entry["ids"]) == len(entry["tokens"])
        for item_id, ids, row in zip(entry["ids"], entry["output_ids"], res.rows, strict=True):
            n = prompts[item_id].numel()
            assert row.prompt_len == n
            assert ids == list(row.output_ids[n:])  # generated only, like result.json
    json.loads(json.dumps(out))  # serialisable


def test_tokens_counted_to_first_stop_inclusive():
    out = _run(make_adapter(stop_rate=0.05), make_prompts(), warmup=0, repeats=1)
    rows = [
        (ids, n, w)
        for b in out["per_batch"]
        for ids, n, w in zip(b["output_ids"], b["tokens"], b["words"], strict=True)
    ]
    stopped = [r for r in rows if STOP in r[0]]
    assert stopped, "the stub must stop some rows at this stop rate"
    for ids, n, words in rows:
        assert n == len(ids) <= MNT
        if STOP in ids:
            assert ids.index(STOP) == len(ids) - 1  # cut after the first stop, which counts
            assert words == len(ids) - 1  # the stop id is special: not a word
        else:
            assert n == MNT and words == n  # every row reaches its cap (DIFF 7)
    total = sum(r[1] for r in rows)
    assert out["tokens_per_s"] == pytest.approx(total / len(out["per_batch"]))


def test_ratios_from_row_counters(monkeypatch):
    spy = Spy([])
    monkeypatch.setattr(speed_dllm, "decode_batch", spy)
    # 100 new tokens cross block boundaries, so the commit forwards are non-zero
    out = _run(make_adapter(), make_prompts(), warmup=0, repeats=1, max_new_tokens=100)
    stats = [s for _, res in spy.calls for s in res.stats]
    tokens = sum(n for b in out["per_batch"] for n in b["tokens"])
    words = sum(n for b in out["per_batch"] for n in b["words"])
    active = sum(s.row_active_fwd for s in stats)
    nfe = sum(sum(s.nfe_by_role.values()) for s in stats)
    gen = sum(s.nfe_by_role["decode"] + s.nfe_by_role["commit"] for s in stats)
    decode = sum(s.nfe_by_role["decode"] for s in stats)
    assert gen > active  # non-vacuous: the commit forwards make the two denominators differ
    assert out["tokens_per_forward"] == pytest.approx(tokens / gen)  # (decode + commit)
    assert out["decode_forwards_per_word"] == pytest.approx(decode / words)
    assert out["gen_forwards_per_word"] == pytest.approx(gen / words)
    assert out["tokens_per_forward"] * out["gen_forwards_per_word"] == pytest.approx(tokens / words)
    assert out["forwards_per_word"] == pytest.approx(nfe / words)
    assert out["words_per_s"] == pytest.approx(words / len(out["per_batch"]))
    assert out["counters"]["row_active_fwd"] == active
    assert out["counters"]["nfe_total"] == nfe
    assert "decode + commit" in out["definitions"]["tokens_per_forward"]
    assert "decode_forwards_per_word" in out["definitions"]
    assert "nfe_total" in out["definitions"]["forwards_per_word"]


def test_generation_forwards_per_word_leaves_prefill_out(monkeypatch):
    """`gen_forwards_per_word` = sum of (decode + commit) / sum of words over all rows and
    repeats; `prefill_forwards` = the prefill-role forwards summed the same way; with
    `forwards_per_word` (nfe_total) the three agree: nfe_total = prefill + decode + commit."""
    spy = Spy([])
    monkeypatch.setattr(speed_dllm, "decode_batch", spy)
    out = _run(make_adapter(stop_rate=0.02), make_prompts(), warmup=0, repeats=2)
    stats = [s for _, res in spy.calls for s in res.stats]
    words = sum(n for b in out["per_batch"] for n in b["words"])
    prefill = sum(s.nfe_by_role["prefill"] for s in stats)
    gen = sum(s.nfe_by_role["decode"] + s.nfe_by_role["commit"] for s in stats)
    assert prefill > 0 and gen > 0  # non-vacuous: the stub has prompts above one block
    assert out["prefill_forwards"] == prefill
    assert out["gen_forwards_per_word"] == pytest.approx(gen / words)
    assert out["counters"]["nfe_prefill"] == prefill and out["counters"]["nfe_gen"] == gen
    assert out["counters"]["nfe_total"] == prefill + gen
    assert out["forwards_per_word"] == pytest.approx((prefill + gen) / words)  # unchanged
    for key in ("gen_forwards_per_word", "prefill_forwards", "forwards_per_word"):
        assert key in out["definitions"]
    assert "decode + commit" in out["definitions"]["gen_forwards_per_word"]
    assert "prefill" in out["definitions"]["prefill_forwards"]
    # forwards_per_word names the counters it uses: all three roles
    assert "prefill + decode + commit" in out["definitions"]["forwards_per_word"]


def test_schema_scope_and_cpu_memory_null(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out = _run(make_adapter(), make_prompts(), finished_rows="drop")
    assert out["scope"] == "dllm-batched"
    assert out["finished_rows"] == "drop" and out["block_cache"] is True
    assert out["peak_allocated_gib"] is None and out["peak_reserved_gib"] is None
    assert not any(k.startswith("ar") or "generate" in k for k in out)


def test_refuses_without_block_cache():
    adapter = make_adapter()
    adapter.block_cache = False
    with pytest.raises(ValueError, match="block_cache"):
        _run(adapter, make_prompts())


def test_words_null_without_decoder():
    out = _run(make_adapter(), make_prompts(), decode_text=None)
    assert out["words_per_s"] is None and out["forwards_per_word"] is None
    assert out["gen_forwards_per_word"] is None
    assert out["prefill_forwards"] > 0  # a forward count needs no decoder
    assert all(b["words"] is None for b in out["per_batch"])


class FakeMemory:
    def __init__(self):
        self.events = []

    def reset(self):
        self.events.append("reset")

    def allocated(self):
        return 3 * 1024**3

    def reserved(self):
        return 5 * 1024**3


def test_memory_check_reports_reserved_and_suppresses_stop():
    prompts = make_prompts()
    adapter = make_adapter(stop_rate=0.3)
    plain = batch_loop.decode_batch(
        adapter, [prompts["d"], prompts["b"]], MNT, selection="threshold", tau=TAU
    )
    assert any(r.stopped_by == "stop_token" for r in plain.rows)  # the stub does stop
    mem = FakeMemory()
    out = memory_check(adapter, prompts, batch=2, max_new_tokens=MNT, tau=TAU, memory=mem)
    assert out["oom"] is False
    assert out["ids"] == ["d", "b"]  # the longest prompts
    assert out["batch"] == 2 and out["suppress_stop"] is True
    assert out["stopped_by"] == ["length", "length"]  # forced length: no row stops
    # every row has exactly max_new_tokens, including row d (70 tokens), which gf:33's budget
    # (64 // 32 + 70 // 32 = 4 blocks) cut at 59 before DIFF 7 of batch_loop.py
    assert out["new_tokens"] == [MNT, MNT]
    assert set(out["env"]) >= {"gpu", "torch", "transformers"}
    assert out["peak_allocated_gib"] == 3.0 and out["peak_reserved_gib"] == 5.0
    assert mem.events == ["reset"]
    assert adapter.suppress_stop is False  # restored


def test_memory_check_cpu_without_probe_reports_null(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out = memory_check(make_adapter(), make_prompts(), batch=2, max_new_tokens=MNT, tau=TAU)
    assert out["peak_allocated_gib"] is None and out["peak_reserved_gib"] is None


def test_memory_check_oom(monkeypatch):
    def boom(*a, **k):
        raise torch.cuda.OutOfMemoryError("fake")

    monkeypatch.setattr(speed_dllm, "decode_batch", boom)
    adapter = make_adapter()
    out = memory_check(adapter, make_prompts(), batch=2, max_new_tokens=MNT, tau=TAU)
    assert out["oom"] is True and out["batch"] == 2
    assert out["peak_allocated_gib"] is None
    assert adapter.suppress_stop is False


def test_run_records_oom_instead_of_raising(monkeypatch):
    def boom(adapter, prompts, max_new_tokens, **kwargs):
        if len(prompts) >= 2:
            raise torch.cuda.OutOfMemoryError("fake")
        return batch_loop.decode_batch(adapter, prompts, max_new_tokens, **kwargs)

    monkeypatch.setattr(speed_dllm, "decode_batch", boom)
    out = _run(make_adapter(), make_prompts(), batch=2, warmup=0)
    assert out["oom_at_batch"] == 2 and out["scope"] == "dllm-batched"
    assert out["gen_forwards_per_word"] is None and out["prefill_forwards"] is None
    assert out["tokens_per_s"] is None and out["latency_s"] is None and out["per_batch"] == []
    assert "fake" in out["error"]
    json.dumps(out)
    ok = _run(make_adapter(), make_prompts(), batch=1, warmup=0, repeats=1)
    assert ok["oom_at_batch"] is None and ok["tokens_per_s"] > 0


def test_run_reraises_other_errors(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("not memory")

    monkeypatch.setattr(speed_dllm, "decode_batch", boom)
    with pytest.raises(RuntimeError, match="not memory"):
        _run(make_adapter(), make_prompts())


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "speed_dllm_script", ROOT / "scripts" / "speed_dllm.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_offers_only_batched_models():
    script = _load_script()
    parser = script.build_parser()
    choices = next(a.choices for a in parser._actions if a.dest == "model")
    assert choices and all("fast-dllm-v2" in k for k in choices)
    args = parser.parse_args(["--model", choices[0]])
    assert args.tau == 0.9 and args.finished_rows == "keep"
    with pytest.raises(SystemExit):
        parser.parse_args(["--model", "qwen3-0.6b-ar"])


def test_batch_records_the_realized_size():
    out = _run(make_adapter(), make_prompts(), batch=8, warmup=0, repeats=1)
    assert out["batch"] == 5 and out["batch_requested"] == 8  # 5 prompts: one batch of 5
    assert "batch" in out["definitions"] and "batch_requested" in out["definitions"]
    # DIFF 7: the canvas differs from gf's, so the header says so
    assert out["block_budget"] == "cap" and "block_budget" in out["definitions"]


def test_oom_at_batch_is_the_realized_size(monkeypatch):
    def boom(*a, **k):
        raise torch.cuda.OutOfMemoryError("fake")

    monkeypatch.setattr(speed_dllm, "decode_batch", boom)
    out = _run(make_adapter(), make_prompts(), batch=8, warmup=0)
    assert out["oom_at_batch"] == 5 and out["batch"] == 5 and out["batch_requested"] == 8


@pytest.mark.parametrize("where", ["run", "memory"])
def test_cublas_alloc_failure_is_an_oom(monkeypatch, where):
    def boom(*a, **k):
        raise RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate`")

    monkeypatch.setattr(speed_dllm, "decode_batch", boom)
    if where == "run":
        out = _run(make_adapter(), make_prompts(), warmup=0)
        assert out["oom_at_batch"] == 2 and "CUBLAS_STATUS_ALLOC_FAILED" in out["error"]
    else:
        out = memory_check(make_adapter(), make_prompts(), batch=2, max_new_tokens=MNT, tau=TAU)
        assert out["oom"] is True and "CUBLAS_STATUS_ALLOC_FAILED" in out["error"]


@pytest.mark.parametrize(
    "flags", [["--batch", "0"], ["--memory-check", "--batch", "0"],
              ["--memory-check", "--max-new-tokens", "0"]],
)  # fmt: skip
def test_cli_zero_is_a_usage_error(monkeypatch, flags):
    from types import SimpleNamespace

    script = _load_script()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    model = next(a.choices for a in script.build_parser()._actions if a.dest == "model")[0]

    def no_load(*args, **kwargs):  # a guard regression must fail here, never load real weights
        raise AssertionError("the usage error must come before any model load")

    monkeypatch.setattr(script, "PROFILES", {model: SimpleNamespace(batch_loader=no_load)})
    with pytest.raises(SystemExit) as exc:
        script.main(["--model", model, *flags])
    assert exc.value.code == 2


def test_cli_memory_file_and_alignment_use_realized_values(monkeypatch, tmp_path, capsys):
    """`--memory-check` on the stub: the file name carries the realized batch (10 bench items,
    not 16) and `bench_alignment` records the token count used, as an intended override."""
    from types import SimpleNamespace

    script = _load_script()
    key = "fast-dllm-v2-1.5b"  # its h001-smoke cells have limit 10
    adapter = make_adapter()
    profile = SimpleNamespace(batch_loader=lambda *a, **k: (adapter, None))
    gen = torch.Generator().manual_seed(0)

    def encoder(cfg, tokenizer, device):
        return lambda text, chat: torch.randint(
            0, 50, (int(torch.randint(3, 20, (1,), generator=gen)),), generator=gen
        )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(script, "PROFILES", {key: profile})
    monkeypatch.setattr(script, "prompt_encoder", encoder)
    out = tmp_path / "out"
    script.main(["--model", key, "--memory-check", "--max-new-tokens", "32", "--out-dir", str(out)])
    (path,) = out.glob("*.json")
    assert path.name.endswith(f"{key}-dllm-b10-memory.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["batch"] == 10 and result["batch_requested"] == 16
    assert result["attn_implementation"] == "sdpa"  # never null (the eval path hard-codes SDPA)
    assert result["block_budget"] == "cap"
    align = result["bench_alignment"]
    assert align["max_new_tokens"] == 32 and align["matches_bench"] is True
    assert align["intended_overrides"][0]["used"] == 32
    assert "warning" not in capsys.readouterr().err


def test_header_fields_and_prompt_lens():
    prompts = make_prompts()
    ds = {"path": "x.jsonl", "sha256": "abc", "overrides_spec": True}
    out = _run(make_adapter(), prompts, lang="es", dataset=ds, warmup=0, repeats=1)
    assert out["lang"] == "es" and out["dataset"] == ds
    assert out["item_ids"] == sorted(prompts)
    assert out["started_at_utc"].endswith("+00:00")
    for b in out["per_batch"]:
        assert b["prompt_lens"] == [int(prompts[i].numel()) for i in b["ids"]]
    unset = _run(make_adapter(), prompts, warmup=0, repeats=1)
    assert unset["lang"] is None and unset["dataset"] is None


def test_memory_check_header_and_reached_cap():
    prompts = make_prompts()
    out = memory_check(
        make_adapter(stop_rate=0.3), prompts, batch=2, max_new_tokens=MNT, tau=TAU, lang="en"
    )
    assert out["lang"] == "en" and out["item_ids"] == sorted(prompts)
    assert out["started_at_utc"] and "dataset" in out
    assert out["new_tokens"] == [MNT, MNT] and out["reached_cap"] is True


def test_memory_check_reached_cap_false_when_a_row_stops_early(monkeypatch):
    def short_row(adapter, prompts, max_new_tokens, **kwargs):
        res = batch_loop.decode_batch(adapter, prompts, max_new_tokens, **kwargs)
        short = replace(res.rows[0], output_ids=res.rows[0].output_ids[:-1])  # one token short
        return replace(res, rows=(short, *res.rows[1:]))

    monkeypatch.setattr(speed_dllm, "decode_batch", short_row)
    out = memory_check(make_adapter(), make_prompts(), batch=2, max_new_tokens=MNT, tau=TAU)
    assert sorted(out["new_tokens"]) == [MNT - 1, MNT] and out["reached_cap"] is False


def test_memory_check_refuses_without_block_cache():
    adapter = make_adapter()
    adapter.block_cache = False
    with pytest.raises(ValueError, match="sub-block cache"):
        memory_check(adapter, make_prompts(), batch=2, max_new_tokens=MNT, tau=TAU)


def _stub_cli(monkeypatch, script):
    from types import SimpleNamespace

    adapter = make_adapter()
    tokenizer = SimpleNamespace(
        decode=lambda ids, clean_up_tokenization_spaces=False: decode_text(ids)
    )
    profile = SimpleNamespace(batch_loader=lambda *a, **k: (adapter, tokenizer))
    gen = torch.Generator().manual_seed(0)

    def encoder(cfg, tokenizer, device):
        return lambda text, chat: torch.randint(
            0, 50, (int(torch.randint(3, 20, (1,), generator=gen)),), generator=gen
        )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(script, "PROFILES", {"fast-dllm-v2-1.5b": profile})
    monkeypatch.setattr(script, "prompt_encoder", encoder)


def _cli_argv(tmp_path, dataset, *extra):
    return [
        "--model", "fast-dllm-v2-1.5b", "--dataset", str(dataset),
        "--out-dir", str(tmp_path / "out"),
        "--max-new-tokens", "32", "--warmup", "0", "--repeats", "1", *extra,
    ]  # fmt: skip


def test_cli_lang_limit_batch_writes_three_full_batches(monkeypatch, tmp_path):
    from tests.support.speed_items import synthetic_items, write_dataset

    script = _load_script()
    _stub_cli(monkeypatch, script)
    data = write_dataset(tmp_path / "pilot.jsonl", synthetic_items(50))
    script.main(
        _cli_argv(tmp_path, data, "--lang", "es", "--limit", "48", "--batch", "16",
                  "--require-full-batches")
    )  # fmt: skip
    (path,) = (tmp_path / "out").glob("*.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["n_prompts"] == 48 and result["lang"] == "es" and result["batch"] == 16
    assert [len(b) for b in result["batches"]] == [16, 16, 16]
    assert all(i.startswith("mgsm-es-") for b in result["batches"] for i in b)
    assert result["item_ids"] == [f"mgsm-es-{n:04d}" for n in range(1, 49)]
    assert result["dataset"]["path"] == str(data) and result["dataset"]["overrides_spec"] is True
    assert result["dataset"]["sha256"] and result["started_at_utc"]
    assert all(len(b["prompt_lens"]) == 16 for b in result["per_batch"])


def test_cli_require_full_batches_refuses_50_items(monkeypatch, tmp_path, capsys):
    from tests.support.speed_items import synthetic_items, write_dataset

    script = _load_script()
    _stub_cli(monkeypatch, script)
    data = write_dataset(tmp_path / "pilot.jsonl", synthetic_items(50))
    argv = _cli_argv(tmp_path, data, "--lang", "es", "--limit", "50", "--batch", "16")
    with pytest.raises(SystemExit) as exc:
        script.main([*argv, "--require-full-batches"])
    assert exc.value.code == 2 and "multiple of batch 16" in capsys.readouterr().err
    assert not list((tmp_path / "out").glob("*.json"))


def test_cli_unknown_language_in_the_dataset_is_a_usage_error(monkeypatch, tmp_path):
    from tests.support.speed_items import synthetic_items, write_dataset

    script = _load_script()
    _stub_cli(monkeypatch, script)
    data = write_dataset(tmp_path / "es-only.jsonl", synthetic_items(5, langs=("es",)))
    with pytest.raises(SystemExit) as exc:
        script.main(_cli_argv(tmp_path, data, "--lang", "en"))
    assert exc.value.code == 2


def test_cli_dataset_replaces_the_spec_items(monkeypatch, tmp_path):
    from tests.support.speed_items import synthetic_items, write_dataset

    script = _load_script()
    _stub_cli(monkeypatch, script)
    data = write_dataset(tmp_path / "small.jsonl", synthetic_items(3, langs=("es",)))
    script.main(_cli_argv(tmp_path, data, "--limit", "3", "--batch", "3"))
    (path,) = (tmp_path / "out").glob("*.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["item_ids"] == ["mgsm-es-0001", "mgsm-es-0002", "mgsm-es-0003"]
    assert result["lang"] is None and result["spec"]["name"] == "h001-smoke"


def _no_cache_adapter():
    model = StubV2BatchModel(seed=1, stop_rate=0.0)
    return FastDLLMv2BatchAdapter(model, mask_id=MASK, stop_id=STOP, pad_id=PAD, block_cache=False)


def test_no_block_cache_needs_the_explicit_parameter():
    with pytest.raises(ValueError, match="needs the sub-block cache"):
        _run(_no_cache_adapter(), make_prompts(), warmup=0, repeats=1)
    out = _run(_no_cache_adapter(), make_prompts(), warmup=0, repeats=1, allow_no_block_cache=True)
    assert out["block_cache"] is False
    assert out["diagnostic"] == "no-block-cache (check d), not a speed measure"
    cached = _run(make_adapter(), make_prompts(), warmup=0, repeats=1, allow_no_block_cache=True)
    assert cached["block_cache"] is True and "diagnostic" not in cached


def _no_cache_cli(monkeypatch, script):
    from types import SimpleNamespace

    seen = {}

    def loader(entry, dtype, **kwargs):
        seen.update(kwargs)
        model = StubV2BatchModel(seed=1, stop_rate=0.0)
        adapter = FastDLLMv2BatchAdapter(
            model, mask_id=MASK, stop_id=STOP, pad_id=PAD, block_cache=kwargs["block_cache"]
        )
        tokenizer = SimpleNamespace(
            decode=lambda ids, clean_up_tokenization_spaces=False: decode_text(ids)
        )
        return adapter, tokenizer

    gen = torch.Generator().manual_seed(0)

    def encoder(cfg, tokenizer, device):
        return lambda text, chat: torch.randint(0, 50, (6,), generator=gen)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(
        script, "PROFILES", {"fast-dllm-v2-1.5b": SimpleNamespace(batch_loader=loader)}
    )
    monkeypatch.setattr(script, "prompt_encoder", encoder)
    return seen


def test_cli_no_block_cache_loads_without_cache_and_marks_the_file(monkeypatch, tmp_path):
    from tests.support.speed_items import synthetic_items, write_dataset

    script = _load_script()
    seen = _no_cache_cli(monkeypatch, script)
    data = write_dataset(tmp_path / "d.jsonl", synthetic_items(4, langs=("es",)))
    script.main(_cli_argv(tmp_path, data, "--lang", "es", "--batch", "2", "--no-block-cache"))
    assert seen["block_cache"] is False
    (path,) = (tmp_path / "out").glob("*.json")
    assert path.name.endswith("-keep-nocache.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["block_cache"] is False and result["loader_kwargs"]["block_cache"] is False
    assert result["diagnostic"] == "no-block-cache (check d), not a speed measure"
    assert result["scope"] == "dllm-batched" and result["finished_rows"] == "keep"


def test_cli_default_still_loads_with_the_cache(monkeypatch, tmp_path):
    from tests.support.speed_items import synthetic_items, write_dataset

    script = _load_script()
    seen = _no_cache_cli(monkeypatch, script)
    data = write_dataset(tmp_path / "d.jsonl", synthetic_items(2, langs=("es",)))
    script.main(_cli_argv(tmp_path, data, "--batch", "2"))
    assert seen["block_cache"] is True
    (path,) = (tmp_path / "out").glob("*.json")
    assert "diagnostic" not in json.loads(path.read_text(encoding="utf-8"))


def test_cli_no_block_cache_is_refused_with_memory_check(monkeypatch, tmp_path, capsys):
    from tests.support.speed_items import synthetic_items, write_dataset

    script = _load_script()
    seen = _no_cache_cli(monkeypatch, script)
    data = write_dataset(tmp_path / "d.jsonl", synthetic_items(2, langs=("es",)))
    with pytest.raises(SystemExit) as exc:
        script.main(_cli_argv(tmp_path, data, "--memory-check", "--no-block-cache"))
    assert exc.value.code == 2 and "--memory-check" in capsys.readouterr().err
    assert seen == {}  # refused before any model load


def test_real_speed_output_feeds_check_d_with_the_block_of_the_first_difference(tmp_path):
    """A `run_speed_dllm` output on the CPU stub, written as the script writes it, goes through
    `load_source` and `compare`: the first differing token has a block and a sub-block."""
    from dllm_planners.analysis.batch_agreement import (
        BLOCK_SIZE,
        SUB_BLOCK_SIZE,
        compare,
        load_source,
    )

    prompts = make_prompts()
    sides = {}
    for name, seed, batch in (("ref", 1, 1), ("other", 2, 2)):
        out = _run(make_adapter(seed=seed), prompts, batch=batch, warmup=0, repeats=1)
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({**out, "model": "fast-dllm-v2-7b"}), encoding="utf-8")
        sides[name] = path
    report = compare(load_source(sides["ref"]), load_source(sides["other"]))
    differing = {i: j for i, j in report["first_diff_token"].items() if j is not None}
    assert differing, "the two stub seeds produced identical tokens; the test needs a difference"
    for item, j in differing.items():
        p = LENS[item] + j
        assert report["first_diff_block"][item] == p // BLOCK_SIZE
        assert report["first_diff_sub_block"][item] == (p % BLOCK_SIZE) // SUB_BLOCK_SIZE
    for item, j in report["first_diff_token"].items():
        if j is None:
            assert report["first_diff_block"][item] is None
