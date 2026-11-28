"""Bench with engine `batched` Fast-dLLM v2 cells (`decode_batch` over the CPU batch stub, fake
tokenizers): spec slugs and cells, plan checks, the real size of a short last batch (Review Focus
4), crash and resume by whole batches with `regen_mismatch.jsonl` (Review Focus 5), out of memory,
one load per engine, and score / aggregate / rows on the new cells. No weights, no network."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from dllm_planners.bench import execute
from dllm_planners.bench.execute import OOM_NAME, REGEN_MISMATCH_NAME, run
from dllm_planners.bench.plan import plan, plan_lines
from dllm_planners.bench.spec import SpecError, expand, load_spec
from dllm_planners.metrics.broken_words import cell_tag
from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter
from dllm_planners.trace.io import read_manifest, read_result, read_steps
from dllm_planners.trace.schema import Manifest, SampleResult, StepRow
from tests.support.bench_fakes import BenchTokenizer, CountingLoader, RngAdapter, write_dataset
from tests.support.stub_v2_batch import StubV2BatchModel

ROOT = Path(__file__).resolve().parents[2]
V2 = "fast-dllm-v2-1.5b"
LLADA = "llada-8b-instruct"
MASK, STOP, PAD = 63, 62, 0  # BenchTokenizer prompt ids are 1..29: never mask, stop or pad
MAX_NEW = 64
IDS = [f"it-{c}" for c in "abcde"]


class Tok64(BenchTokenizer):
    """BenchTokenizer with the stub's 64 pieces (the manifest looks up the mask piece)."""

    def __init__(self) -> None:
        super().__init__(vocab_size=64)


class Model(StubV2BatchModel):
    """The batch stub plus what `make_manifest` reads from a real model. `crash_after` raises
    inside the forward after that many forwards; `oom` raises a CUDA out-of-memory error."""

    def __init__(self, *, crash_after=None, oom=False, **kwargs):
        super().__init__(mask_id=MASK, stop_id=STOP, pad_id=PAD, stop_rate=0.05, **kwargs)
        self.config = SimpleNamespace(vocab_size=self.vocab, _attn_implementation="sdpa")
        self.crash_after = crash_after
        self.oom = oom

    def parameters(self):
        return iter([torch.zeros(1, dtype=torch.float32)])

    def forward(self, *args, **kwargs):
        if self.oom:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")
        if self.crash_after is not None and sum(self.calls.values()) >= self.crash_after:
            raise RuntimeError("simulated crash")
        return super().forward(*args, **kwargs)


class BatchLoader(CountingLoader):
    """Engine `batched` cells get the batch adapter over the stub (sub-block cache on, sub-block
    8); loop cells the usual fake."""

    def __init__(self, **model_kwargs):
        super().__init__()
        self.model_kwargs = model_kwargs

    def __call__(self, model_key, entry, cfg):
        if cfg.engine != "batched":
            return super().__call__(model_key, entry, cfg)
        self.calls.append(model_key)
        adapter = FastDLLMv2BatchAdapter(
            Model(**self.model_kwargs),
            mask_id=MASK,
            stop_id=STOP,
            pad_id=PAD,
            small_block=8,
            block_cache=True,
        )
        self.adapters.append(adapter)
        return adapter, Tok64()


@pytest.fixture(autouse=True)
def tokenizer_loads(monkeypatch):
    monkeypatch.setattr(
        "dllm_planners.bench.plan.default_tokenizer_loader", lambda _key, _entry: Tok64()
    )


def batched(rate="threshold", values=(0.9,), batch=(2,), model=V2, **extra):
    key = "tau" if rate == "threshold" else "k"
    body = {"kind": rate, key: list(values), "engine": "batched", "batch": list(batch)}
    return {"model": model, "rate": body, **extra}


def make(tmp_path, cells, *, name="b", ids=IDS, dataset=None):
    if dataset is None:
        dataset = tmp_path / f"{name}.jsonl"
        write_dataset(dataset, ids)
        lines = [json.loads(line) for line in dataset.read_text("utf-8").splitlines()]
        # prompt lengths differ, some above one block of 32 (the prefill path)
        texts = {i: "x" * (4 + 9 * n) for n, i in enumerate(ids)}
        dataset.write_text(
            "".join(json.dumps({**o, "text": texts[o["id"]]}) + "\n" for o in lines), "utf-8"
        )
    path = tmp_path / f"{name}.yaml"
    body = {
        "name": name,
        "dataset": str(dataset),
        "max_new_tokens": MAX_NEW,
        "seeds": [0],
        "cells": cells,
    }
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return load_spec(path)


def outputs(run_dir):
    return {p.name: read_result(p)["output_ids"] for p in sorted((run_dir / "samples").iterdir())}


# --- cell ids of the committed specs -------------------------------------------------------------

# Every cell of every committed spec whose dataset is in the repo, computed before engine
# `batched` existed (HEAD 8719d7a). A regression guard: it passes before and after the change.
COMMITTED_CELL_IDS = {
    "ar-gate-ifeval-rep.yaml": {
        "ar-gate-ifeval-rep-qwen2.5-7b-instruct-ar-ar-gen-b1-s0": "86a5d2c787ca",
        "ar-gate-ifeval-rep-llama-3-8b-instruct-ar-ar-gen-b1-s0": "3ee5f4a59977",
    },
    "ar-gate-ifeval.yaml": {
        "ar-gate-ifeval-qwen2.5-7b-instruct-ar-ar-s0": "a20fd89cd25b",
        "ar-gate-ifeval-llama-3-8b-instruct-ar-ar-s0": "9a92df07b239",
        "ar-gate-ifeval-qwen2.5-7b-instruct-ar-ar-gen-b1-s0": "86a5d2c787ca",
        "ar-gate-ifeval-qwen2.5-7b-instruct-ar-ar-gen-b2-s0": "af0949176c9f",
        "ar-gate-ifeval-qwen2.5-7b-instruct-ar-ar-gen-b4-s0": "880dd5430815",
        "ar-gate-ifeval-qwen2.5-7b-instruct-ar-ar-gen-b8-s0": "d8ccdb3eb0fc",
        "ar-gate-ifeval-qwen2.5-7b-instruct-ar-ar-gen-b16-s0": "5d193ecaa2f4",
        "ar-gate-ifeval-llama-3-8b-instruct-ar-ar-gen-b1-s0": "3ee5f4a59977",
        "ar-gate-ifeval-llama-3-8b-instruct-ar-ar-gen-b2-s0": "45f08a48a663",
        "ar-gate-ifeval-llama-3-8b-instruct-ar-ar-gen-b4-s0": "1b10fcb6f268",
        "ar-gate-ifeval-llama-3-8b-instruct-ar-ar-gen-b8-s0": "545345409340",
        "ar-gate-ifeval-llama-3-8b-instruct-ar-ar-gen-b16-s0": "1bce92b9c208",
    },
    "ar-gate-mgsm-rep.yaml": {
        "ar-gate-mgsm-rep-qwen2.5-7b-instruct-ar-ar-gen-b1-s0": "e03726a1f57f",
        "ar-gate-mgsm-rep-llama-3-8b-instruct-ar-ar-gen-b1-s0": "b4222db9891d",
    },
    "ar-gate-mgsm.yaml": {
        "ar-gate-mgsm-qwen2.5-7b-instruct-ar-ar-s0": "8a51a0cebd96",
        "ar-gate-mgsm-llama-3-8b-instruct-ar-ar-s0": "e40af27555aa",
        "ar-gate-mgsm-qwen2.5-7b-instruct-ar-ar-gen-b1-s0": "e03726a1f57f",
        "ar-gate-mgsm-qwen2.5-7b-instruct-ar-ar-gen-b2-s0": "1115b954d651",
        "ar-gate-mgsm-qwen2.5-7b-instruct-ar-ar-gen-b4-s0": "8c04245b3909",
        "ar-gate-mgsm-qwen2.5-7b-instruct-ar-ar-gen-b8-s0": "6643eb035f55",
        "ar-gate-mgsm-qwen2.5-7b-instruct-ar-ar-gen-b16-s0": "39fba7f23b9f",
        "ar-gate-mgsm-llama-3-8b-instruct-ar-ar-gen-b1-s0": "b4222db9891d",
        "ar-gate-mgsm-llama-3-8b-instruct-ar-ar-gen-b2-s0": "28b383b99c39",
        "ar-gate-mgsm-llama-3-8b-instruct-ar-ar-gen-b4-s0": "ebd3ab4a0207",
        "ar-gate-mgsm-llama-3-8b-instruct-ar-ar-gen-b8-s0": "9dde2a1287fd",
        "ar-gate-mgsm-llama-3-8b-instruct-ar-ar-gen-b16-s0": "b34a9135f219",
        "ar-gate-mgsm-qwen2.5-7b-instruct-ar-ar-gen-b1-dream-s0": "f653d988aa6c",
        "ar-gate-mgsm-qwen2.5-7b-instruct-ar-ar-gen-b16-dream-s0": "667aea46e3aa",
        "ar-gate-mgsm-qwen2.5-7b-instruct-ar-ar-gen-b1-direct-s0": "949b5650e134",
        "ar-gate-mgsm-qwen2.5-7b-instruct-ar-ar-gen-b16-direct-s0": "1884953ae1fc",
    },
    "ar-gate-mmlu-rep.yaml": {
        "ar-gate-mmlu-rep-qwen2.5-7b-instruct-ar-ar-gen-b1-s0": "36dc9f827c70",
        "ar-gate-mmlu-rep-llama-3-8b-instruct-ar-ar-gen-b1-s0": "7bd37242b6bd",
    },
    "ar-gate-mmlu.yaml": {
        "ar-gate-mmlu-qwen2.5-7b-instruct-ar-ar-s0": "4804ec429d3e",
        "ar-gate-mmlu-llama-3-8b-instruct-ar-ar-s0": "4cb5391a2ec1",
        "ar-gate-mmlu-qwen2.5-7b-instruct-ar-ar-gen-b1-s0": "36dc9f827c70",
        "ar-gate-mmlu-qwen2.5-7b-instruct-ar-ar-gen-b2-s0": "2c27c5a56b9c",
        "ar-gate-mmlu-qwen2.5-7b-instruct-ar-ar-gen-b4-s0": "cf6388f73c49",
        "ar-gate-mmlu-qwen2.5-7b-instruct-ar-ar-gen-b8-s0": "4c10988b6dc1",
        "ar-gate-mmlu-qwen2.5-7b-instruct-ar-ar-gen-b16-s0": "477da9ed693e",
        "ar-gate-mmlu-llama-3-8b-instruct-ar-ar-gen-b1-s0": "7bd37242b6bd",
        "ar-gate-mmlu-llama-3-8b-instruct-ar-ar-gen-b2-s0": "8e92ccca3871",
        "ar-gate-mmlu-llama-3-8b-instruct-ar-ar-gen-b4-s0": "7ba90a5cf47b",
        "ar-gate-mmlu-llama-3-8b-instruct-ar-ar-gen-b8-s0": "1375141bf31e",
        "ar-gate-mmlu-llama-3-8b-instruct-ar-ar-gen-b16-s0": "99da80363cbd",
        "ar-gate-mmlu-qwen2.5-7b-instruct-ar-ar-gen-b1-dream-s0": "9969115fef2a",
        "ar-gate-mmlu-qwen2.5-7b-instruct-ar-ar-gen-b16-dream-s0": "6252f8023d7e",
        "ar-gate-mmlu-qwen2.5-7b-instruct-ar-ar-gen-b1-direct-s0": "b56ce40bb4b7",
        "ar-gate-mmlu-qwen2.5-7b-instruct-ar-ar-gen-b16-direct-s0": "7584fee8860a",
    },
    "h001-pilot.yaml": {
        "h001-pilot-fast-dllm-v2-1.5b-tau1.0-s0": "30cb89c6c2a7",
        "h001-pilot-fast-dllm-v2-1.5b-tau0.9-s0": "92e2e90f0b33",
        "h001-pilot-fast-dllm-v2-1.5b-tau0.7-s0": "74865f10dec2",
        "h001-pilot-fast-dllm-v2-7b-tau1.0-s0": "2daf0e1ab617",
        "h001-pilot-fast-dllm-v2-7b-tau0.9-s0": "b04cf03e25b2",
        "h001-pilot-fast-dllm-v2-7b-tau0.7-s0": "0847f6aa5af9",
        "h001-pilot-qwen3-0.6b-mdlm-steps256-s0": "3b70b3b90619",
        "h001-pilot-qwen3-0.6b-mdlm-steps128-s0": "a3ea38138929",
        "h001-pilot-qwen3-0.6b-mdlm-steps64-s0": "6edf506368bc",
        "h001-pilot-llada-8b-instruct-steps256-s0": "4059e175958e",
        "h001-pilot-llada-8b-instruct-steps128-s0": "49fab1fc6d19",
        "h001-pilot-llada-8b-instruct-steps64-s0": "8eda0781c160",
        "h001-pilot-dream-7b-instruct-steps256-s0": "433ebe7bfb74",
        "h001-pilot-dream-7b-instruct-steps256-s1": "7890284542b4",
        "h001-pilot-dream-7b-instruct-steps128-s0": "1f15b88638d1",
        "h001-pilot-dream-7b-instruct-steps128-s1": "9b04a3e925f3",
        "h001-pilot-dream-7b-instruct-steps64-s0": "b322fe58b42a",
        "h001-pilot-dream-7b-instruct-steps64-s1": "8ceca2d721bd",
        "h001-pilot-dream-7b-instruct-steps256-greedy-s0": "45dd5de543cc",
        "h001-pilot-dream-7b-instruct-steps128-greedy-s0": "3e60a40ec13f",
        "h001-pilot-dream-7b-instruct-steps64-greedy-s0": "0d7a1b26b75a",
    },
    "h001-smoke.yaml": {
        "h001-smoke-qwen3-0.6b-mdlm-steps256-s0": "3b70b3b90619",
        "h001-smoke-qwen3-0.6b-mdlm-steps128-s0": "a3ea38138929",
        "h001-smoke-qwen3-0.6b-mdlm-steps64-s0": "6edf506368bc",
        "h001-smoke-fast-dllm-v2-1.5b-tau1.0-s0": "30cb89c6c2a7",
        "h001-smoke-fast-dllm-v2-1.5b-tau0.9-s0": "92e2e90f0b33",
        "h001-smoke-fast-dllm-v2-1.5b-tau0.7-s0": "74865f10dec2",
    },
}


@pytest.mark.parametrize("name", sorted(COMMITTED_CELL_IDS))
def test_cell_ids_unchanged_without_engine(name):
    spec = load_spec(ROOT / "configs" / "experiments" / name)
    assert {c.run_id: c.cell_id for c in expand(spec)} == COMMITTED_CELL_IDS[name]


def test_committed_report_cell_ids_unchanged():
    report = json.loads((ROOT / "results" / "h001-smoke" / "report.json").read_text("utf-8"))
    pinned = COMMITTED_CELL_IDS["h001-smoke.yaml"]
    assert {c["cell_id"] for c in report["cells"]} == set(pinned.values())


# --- spec ---------------------------------------------------------------------------------------


def test_batched_slug_and_cell_per_batch(tmp_path):
    loop = {"model": V2, "rate": {"kind": "threshold", "tau": [0.9]}}
    cells = [
        loop,
        batched(values=(1.0, 0.9), batch=(2, 4)),
        batched(rate="topk", values=(2,), batch=(4,)),
    ]
    loop_cell, *bat = expand(make(tmp_path, cells))
    assert [c.slug for c in bat] == ["tau1.0-b2", "tau1.0-b4", "tau0.9-b2", "tau0.9-b4", "k2-b4"]
    assert [c.run_id for c in bat][-1] == f"b-{V2}-k2-b4-s0"
    for cell, size in zip(bat, (2, 4, 2, 4, 4), strict=True):
        assert (cell.config.engine, cell.config.batch_size) == ("batched", size)
    assert (bat[2].config.planner, bat[2].config.tau) == ("threshold", 0.9)
    assert (bat[4].config.planner, bat[4].config.k) == ("topk", 2)
    assert loop_cell.slug == "tau0.9" and loop_cell.config.engine == "loop"
    ids = {c.cell_id for c in [loop_cell, *bat]}
    assert len(ids) == 6
    # the batch marker is a pairing field: a batched cell never pairs with a loop cell
    assert cell_tag("tau0.9-b2") == "b2" and cell_tag("k2-b4-x") == "b4-x"
    assert cell_tag("tau0.9") is None


@pytest.mark.parametrize(
    "rate",
    [
        {"kind": "threshold", "tau": [0.9], "engine": "batched"},  # no batch
        {"kind": "threshold", "tau": [0.9], "engine": "batched", "batch": [0]},
        {"kind": "threshold", "tau": [0.9], "engine": "batched", "batch": [2, 2]},
        {"kind": "threshold", "tau": [0.9], "batch": [2]},  # batch without engine batched
        {"kind": "threshold", "tau": [0.9], "engine": "hf-generate", "batch": [2]},
        {"kind": "topk", "k": [2], "engine": "vllm", "batch": [2]},
        {"kind": "steps_fraction", "values": [1], "engine": "batched", "batch": [2]},
    ],
)
def test_bad_batched_rate_is_rejected(tmp_path, rate):
    with pytest.raises(SpecError):
        make(tmp_path, [{"model": V2, "rate": rate}])


@pytest.mark.parametrize("value", ["drop", "keep"])
def test_finished_rows_key_is_rejected_with_a_clear_error(tmp_path, value):
    cell = batched()
    cell["rate"]["finished_rows"] = value
    with pytest.raises(SpecError, match="finished_rows.*keep"):
        make(tmp_path, [cell])


def test_engine_batched_is_not_an_ar_engine(tmp_path):
    ar = {
        "model": "qwen3-0.6b-ar",
        "rate": {"kind": "autoregressive", "engine": "batched", "batch": [2]},
    }
    with pytest.raises(SpecError):
        make(tmp_path, [ar])


def test_tag_cannot_fake_the_batch_marker(tmp_path):
    with pytest.raises(SpecError, match="b<digits>"):
        make(tmp_path, [{"model": V2, "rate": {"kind": "threshold", "tau": [0.9]}, "tag": "b16"}])
    (cell,) = expand(make(tmp_path, [{**batched(), "tag": "bx"}], name="ok"))
    assert cell.slug == "tau0.9-b2-bx"


# --- plan ---------------------------------------------------------------------------------------


def test_plan_rejects_batched_on_llada(tmp_path):
    spec = make(tmp_path, [batched(rate="topk", values=(2,), model=LLADA, block_size=32)])
    problems = plan(spec, runs_dir=tmp_path / "runs").problems
    assert any("batched" in p and "Fast-dLLM v2" in p for p in problems), problems
    loader = BatchLoader()
    with pytest.raises(execute.BenchError):
        run(spec, runs_dir=tmp_path / "runs", loader=loader)
    assert loader.calls == []


def test_plan_prints_the_batch_and_the_session_limit_note(tmp_path):
    from dllm_planners.bench.plan import SESSION_LIMIT_NOTE

    p = plan(make(tmp_path, [batched(batch=(2,))]), runs_dir=tmp_path / "runs")
    assert p.problems == []
    (row,) = [line for line in plan_lines(p) if line.startswith(p.cells[0].cell.cell_id)]
    assert "batch=2" in row
    assert SESSION_LIMIT_NOTE in plan_lines(p)


def test_batched_cells_do_not_pool_with_loop_cells(tmp_path):
    from dllm_planners.bench.plan import cell_setting_key

    loop, b2, b4 = expand(
        make(
            tmp_path,
            [{"model": V2, "rate": {"kind": "threshold", "tau": [0.9]}}, batched(batch=(2, 4))],
        )
    )
    keys = {cell_setting_key(c) for c in (loop, b2, b4)}
    assert None not in keys and len(keys) == 3


# --- run ----------------------------------------------------------------------------------------


@pytest.fixture
def spy(monkeypatch):
    """Records the size and wall clock of every `decode_batch` call the bench makes."""
    calls = []
    real = execute.decode_batch

    def wrapped(adapter, prompts, max_new_tokens, **kwargs):
        out = real(adapter, prompts, max_new_tokens, **kwargs)
        calls.append({"size": len(prompts), "wall": out.wall_s, "kwargs": kwargs})
        return out

    monkeypatch.setattr(execute, "decode_batch", wrapped)
    return calls


def test_last_short_batch_runs_real_size(tmp_path, spy):
    """Review Focus 4: 5 items at batch 2 run as [2, 2, 1]; the last batch is never padded with
    duplicated items, and it is recorded at its real size in the manifest and the samples."""
    spec = make(tmp_path, [batched(batch=(2,))])
    runs = tmp_path / "runs"
    report = run(spec, runs_dir=runs, loader=BatchLoader())
    assert report.decoded == 5 and report.oom == ()
    assert [c["size"] for c in spy] == [2, 2, 1]
    for call in spy:
        assert call["kwargs"]["selection"] == "planner"
        assert call["kwargs"]["finished_rows"] == "keep"
        assert call["kwargs"]["record_steps"] is True
        assert call["kwargs"]["planner"].describe()["count"]["rule"] == "threshold"
    (cell,) = expand(spec)
    run_dir = runs / cell.run_id
    manifest = read_manifest(run_dir)
    Manifest.model_validate(manifest)
    assert manifest["dtype"]["attn_impl"] == "sdpa"  # the model config's: Fast-dLLM v2 unchanged
    engine = manifest["regime"]["engine"]
    assert {k: engine[k] for k in ("name", "batch_size", "finished_rows")} == {
        "name": "batched",
        "batch_size": 2,
        "finished_rows": "keep",
    }
    assert (engine["block_cache"], engine["small_block"]) == (True, 8)
    assert engine["block_budget"] == "cap" and "DIFF 7" in engine["block_budget_note"]
    batches = engine["batches"]
    assert [len(b) for b in batches] == [2, 2, 1]
    assert sorted(i for b in batches for i in b) == sorted(IDS)  # each item exactly once
    for index, batch in enumerate(batches):
        for slot, item_id in enumerate(batch):
            sample_dir = run_dir / "samples" / item_id
            result = read_result(sample_dir)
            SampleResult.model_validate(result)
            for row in read_steps(sample_dir):
                StepRow.model_validate(row)
            block = result["totals"]["batch"]
            assert (block["batch_size"], block["batch_index"], block["slot"]) == (
                len(batch),
                index,
                slot,
            )
            assert block["finished_rows"] == "keep"
            assert result["totals"]["wall_s"] == pytest.approx(spy[index]["wall"] / len(batch))


def test_topk_cell_uses_the_top_k_planner(tmp_path, spy):
    spec = make(tmp_path, [batched(rate="topk", values=(2,), batch=(4,))])
    run(spec, runs_dir=tmp_path / "runs", loader=BatchLoader())
    count = spy[0]["kwargs"]["planner"].describe()["count"]
    assert count["rule"] == "top-k" and count["params"]["k"] == 2


def test_loop_and_batched_v2_cells_load_separately(tmp_path):
    loop = {"model": V2, "rate": {"kind": "threshold", "tau": [0.9]}}
    spec = make(tmp_path, [loop, batched(batch=(2,))])
    runs = tmp_path / "runs"
    loader = BatchLoader()
    report = run(spec, runs_dir=runs, loader=loader)
    assert loader.calls == [V2, V2] and report.decoded == 10
    assert isinstance(loader.adapters[0], RngAdapter)
    assert isinstance(loader.adapters[1], FastDLLMv2BatchAdapter)
    loop_cell, _ = expand(spec)
    assert "engine" not in read_manifest(runs / loop_cell.run_id)["regime"]


def test_resume_regenerates_whole_batch_and_records_mismatch(tmp_path, spy):
    """Review Focus 5: a crash inside batch 1 writes nothing of it; the resume regenerates it
    whole; a stored row that differs from its regenerated output is recorded, not overwritten."""
    spec = make(tmp_path, [batched(batch=(2,))])
    (cell,) = expand(spec)
    clean = tmp_path / "clean"
    run(spec, runs_dir=clean, loader=BatchLoader())
    reference = outputs(clean / cell.run_id)
    batches = read_manifest(clean / cell.run_id)["regime"]["engine"]["batches"]
    first_fwd = read_result(clean / cell.run_id / "samples" / batches[0][0])["totals"]["batch"][
        "batch_fwd"
    ]

    runs = tmp_path / "runs"
    with pytest.raises(RuntimeError, match="simulated crash"):
        run(spec, runs_dir=runs, loader=BatchLoader(crash_after=first_fwd + 2))
    run_dir = runs / cell.run_id
    assert set(outputs(run_dir)) == set(batches[0])  # nothing of the crashed batch
    assert not (run_dir / REGEN_MISMATCH_NAME).exists()

    spy.clear()
    report = run(spec, runs_dir=runs, loader=BatchLoader())
    assert report.decoded == 3 and [c["size"] for c in spy] == [2, 1]
    assert outputs(run_dir) == reference

    keep, tamper = batches[1]
    stored = read_result(run_dir / "samples" / tamper)
    changed = {**stored, "output_ids": stored["output_ids"][:-1] + [1]}
    (run_dir / "samples" / tamper / "result.json").write_text(json.dumps(changed), "utf-8")
    import shutil

    shutil.rmtree(run_dir / "samples" / keep)
    spy.clear()
    report = run(spec, runs_dir=runs, loader=BatchLoader())
    assert report.decoded == 1 and [c["size"] for c in spy] == [2]  # the whole batch again
    assert read_result(run_dir / "samples" / keep)["output_ids"] == reference[keep]
    lines = (run_dir / REGEN_MISMATCH_NAME).read_text("utf-8").splitlines()
    assert [json.loads(line)["item_id"] for line in lines] == [tamper]
    assert read_result(run_dir / "samples" / tamper)["output_ids"] == changed["output_ids"]


def test_out_of_memory_is_recorded_per_cell(tmp_path):
    spec = make(tmp_path, [batched(batch=(2,))])
    runs = tmp_path / "runs"
    report = run(spec, runs_dir=runs, loader=BatchLoader(oom=True))
    (cell,) = expand(spec)
    assert report.oom == (cell.run_id,) and report.decoded == 0
    body = json.loads((runs / cell.run_id / OOM_NAME).read_text("utf-8"))
    assert body["oom_at_batch_size"] == 2 and body["batch_index"] == 0


def test_max_hours_stops_between_batches(tmp_path):
    spec = make(tmp_path, [batched(batch=(2,))])
    ticks = iter(range(0, 10**6, 7200))
    report = run(
        spec,
        runs_dir=tmp_path / "runs",
        loader=BatchLoader(),
        max_hours=1.0,
        clock=lambda: next(ticks),
    )
    (cell,) = expand(spec)
    assert report.stopped_by == "max_hours"
    assert len(outputs(tmp_path / "runs" / cell.run_id)) == 2  # one whole batch


# --- score, aggregate, rows ---------------------------------------------------------------------


def flores_items():
    out = []
    for lang, src in (("es", "en"), ("en", "es")):
        for n in range(2):
            out.append(
                {
                    "id": f"flores-{lang}-{n:04d}",
                    "lang": lang,
                    "text": f"[{src}->{lang}] traducir {n}" + "x" * (11 * n),
                    "chat": True,
                    "source": "test@" + "b" * 40 + ":toy",
                    "license": "CC0",
                    "author": "test",
                    "tags": [lang, f"{src}-{lang}"],
                    "pair": f"flores-{n:04d}",
                    "reference": "La casa grande." if lang == "es" else "The big house.",
                    "doc_id": n,
                }
            )
    return out


def test_rows_and_score_work_on_batched_cell(tmp_path):
    pytest.importorskip("sacrebleu")
    from dllm_planners.analysis.items import build_item_rows
    from dllm_planners.speed.arch import dims_from_config

    name = "flores-plus-devtest-v1"
    dataset = tmp_path / f"{name}.jsonl"
    dataset.write_text(
        "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in flores_items()), "utf-8"
    )
    cells = [batched(values=(1.0, 0.9), batch=(3,))]
    spec = make(tmp_path, cells, name="fl", dataset=dataset)
    meta = tmp_path / f"{name}.meta.json"
    meta.write_text(json.dumps({"files": {f"{name}.jsonl": {"sha256": spec.dataset_sha}}}), "utf-8")
    runs, results = tmp_path / "runs", tmp_path / "results"
    run(spec, runs_dir=runs, loader=BatchLoader(), results_root=results)

    report = json.loads((results / "fl" / "report.json").read_text("utf-8"))
    by_slug = {c["run_id"]: c for c in report["cells"]}
    assert set(by_slug) == {c.run_id for c in expand(spec)}
    assert all(c["n_scored"] == 4 for c in report["cells"])
    assert {c["tag"] for c in report["cells"]} == {"b3"}
    assert not (results / "fl" / "finalize_failed.json").exists()

    def dims_for(model_key):
        path = ROOT / "tests" / "unit" / "data" / "model_configs" / f"{model_key}.json"
        return dims_from_config(json.loads(path.read_text(encoding="utf-8")))

    items = build_item_rows(
        spec, runs_dir=runs, results_root=results, dims_for=dims_for, datasets_dir=tmp_path
    )
    assert items.missing == [] and items.partial == []
    assert len(items.rows) == 2 * 4
    batches = {
        c.run_id: read_manifest(runs / c.run_id)["regime"]["engine"]["batches"]
        for c in expand(spec)
    }
    for row in items.rows:
        size = next(len(b) for b in batches[row["run_id"]] if row["item_id"] in b)
        assert row["batch_size"] == size  # the real size, 3 or 1
    assert {r["batch_size"] for r in items.rows} == {3, 1}
    # no cost model of the sub-block cache: the cost columns are null, never wrong numbers
    cost = ("flops_total", "bytes_core", "bytes_total", "cost_by_role", "cost_bytes_per_param")
    for row in items.rows:
        assert all(row[c] is None for c in cost), {c: row[c] for c in cost}


def test_default_loader_uses_the_batch_loader_with_the_sub_block_cache(tmp_path, monkeypatch):
    from dataclasses import replace

    from dllm_planners.runs import PROFILES

    seen = {}

    def fake_batch_loader(entry, dtype, **kwargs):
        seen.update(kwargs, dtype=dtype)
        return "adapter", "tokenizer"

    monkeypatch.setitem(PROFILES, V2, replace(PROFILES[V2], batch_loader=fake_batch_loader))
    (cell,) = expand(make(tmp_path, [batched()]))
    cfg = replace(cell.run_config, dtype="fp16")
    assert execute.default_loader(V2, {}, cfg) == ("adapter", "tokenizer")
    assert seen == {"block_cache": True, "small_block": 8, "dtype": torch.float16}


def test_rows_carry_the_real_batch_size_of_hf_generate_rows(tmp_path):
    """An hf-generate row at B > 1 carries the size of the batch it was generated in (a short
    last batch included), read from the manifest's recorded batches; its cost columns stay."""
    pytest.importorskip("sacrebleu")
    from dllm_planners.analysis.items import build_item_rows
    from dllm_planners.speed.arch import dims_from_config
    from tests.integration.test_bench_ar import AR_KEY, DLLM_KEY, ARLoader

    name = "flores-plus-devtest-v1"
    dataset = tmp_path / f"{name}.jsonl"
    dataset.write_text(
        "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in flores_items()), "utf-8"
    )
    rate = {"kind": "autoregressive", "engine": "hf-generate", "batch": [3]}
    cells = [{"model": AR_KEY, "pairs_with": DLLM_KEY, "rate": rate}]
    spec = make(tmp_path, cells, name="gen", dataset=dataset)
    meta = tmp_path / f"{name}.meta.json"
    meta.write_text(json.dumps({"files": {f"{name}.jsonl": {"sha256": spec.dataset_sha}}}), "utf-8")
    runs, results = tmp_path / "runs", tmp_path / "results"
    run(spec, runs_dir=runs, loader=ARLoader())

    def dims_for(model_key):
        path = ROOT / "tests" / "unit" / "data" / "model_configs" / f"{model_key}.json"
        return dims_from_config(json.loads(path.read_text(encoding="utf-8")))

    items = build_item_rows(
        spec, runs_dir=runs, results_root=results, dims_for=dims_for, datasets_dir=tmp_path
    )
    (cell,) = expand(spec)
    batches = read_manifest(runs / cell.run_id)["regime"]["engine"]["batches"]
    assert [len(b) for b in batches] == [3, 1]
    sizes = {i: len(b) for b in batches for i in b}
    assert len(items.rows) == 4
    for row in items.rows:
        assert row["batch_size"] == sizes[row["item_id"]]
        assert row["flops_total"] is not None
