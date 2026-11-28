"""Nemotron cells end to end through the bench on the CPU stub (tests/support/stub_nemotron.py):
`plan`, `run` with the default loader (the registry loaders with `load_nemotron` patched to the
stub), then score and aggregate. Both keys, loop and batched engines, padded and length-bucketed
batches. No weights, no network, no GPU."""

import json
from pathlib import Path

import pytest
import torch
import yaml

from dllm_planners.bench import execute
from dllm_planners.bench.execute import run
from dllm_planners.bench.plan import plan
from dllm_planners.bench.spec import expand, load_spec
from dllm_planners.models import nemotron, nemotron_ar, nemotron_batch
from dllm_planners.models.nemotron import MASK_ID, MASK_TOKEN, PAD_ID, STOP_ID, STOP_TOKEN
from dllm_planners.models.nemotron_attention import PADDED_ATTENTION
from dllm_planners.models.registry import get_entry
from dllm_planners.trace.io import read_manifest, read_result, read_steps
from dllm_planners.trace.schema import Manifest, SampleResult, StepRow
from tests.support.bench_fakes import BenchTokenizer, write_dataset
from tests.support.stub_nemotron import StubNemotronModel

DLLM = "nemotron-labs-diffusion-3b"
AR = "nemotron-labs-diffusion-3b-ar"
MAX_NEW = 64
IDS = [f"it-{c}" for c in "abcde"]


class NemTok(BenchTokenizer):
    """BenchTokenizer (prompt ids 1..29) with the stub's 128 pieces and Nemotron's mask and stop
    pieces, so `load_nemotron_adapter`'s id checks pass."""

    def __init__(self) -> None:
        super().__init__(vocab_size=128)
        self.pieces[MASK_ID] = MASK_TOKEN
        self.pieces[STOP_ID] = STOP_TOKEN

    def convert_tokens_to_ids(self, token):
        return self.pieces.index(token)


class Model(StubNemotronModel):
    """The stub plus what `make_manifest` reads; the mask id never wins a diffusion argmax (a
    reveal of the mask id is refused, and the stub knows nothing of it)."""

    def parameters(self):
        return iter([torch.zeros(1, dtype=torch.float32)])

    def forward(self, *args, **kwargs):
        out = super().forward(*args, **kwargs)
        out.logits[..., MASK_ID] = -1e9
        return out

    __call__ = forward


@pytest.fixture(autouse=True)
def stub_weights(monkeypatch):
    """Every Nemotron loader gets the stub instead of the weights; tokenizer-only loads get
    NemTok."""
    loads = []

    def fake_load(entry, dtype, *, device="cuda"):
        loads.append(entry["hf_id"])
        return Model(), NemTok()

    for module in (nemotron, nemotron_ar, nemotron_batch):
        monkeypatch.setattr(module, "load_nemotron", fake_load)
    monkeypatch.setattr(
        "dllm_planners.bench.plan.default_tokenizer_loader", lambda _key, _entry: NemTok()
    )
    return loads


def make(tmp_path, cells, *, name="nem"):
    dataset = tmp_path / f"{name}.jsonl"
    write_dataset(dataset, IDS)
    lines = [json.loads(line) for line in dataset.read_text("utf-8").splitlines()]
    # prompt lengths differ (padding is exercised); it-a and it-b share a length (one bucket)
    texts = {"it-a": "x" * 9, "it-b": "y" * 9, "it-c": "z" * 4, "it-d": "w" * 15, "it-e": "v" * 6}
    dataset.write_text(
        "".join(json.dumps({**o, "text": texts[o["id"]]}) + "\n" for o in lines), "utf-8"
    )
    path = tmp_path / f"{name}.yaml"
    body = {
        "name": name,
        "dataset": str(dataset),
        "max_new_tokens": MAX_NEW,
        "seeds": [0],
        "dtype": "fp16",  # resolve_dtype("auto") would query CUDA
        "cells": cells,
    }
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return load_spec(path)


def batched(rate, values, batch=2, **rate_extra):
    key = "k" if rate == "topk" else "tau"
    body = {"kind": rate, key: list(values), "engine": "batched", "batch": [batch], **rate_extra}
    return {"model": DLLM, "rate": body}


CELLS = [
    {"model": DLLM, "rate": {"kind": "threshold-prefix", "tau": [0.9]}},  # loop, B = 1
    batched("threshold-prefix", [1.0, 0.9]),
    batched("topk", [2]),
    {"model": AR, "rate": {"kind": "autoregressive"}},  # loop
    {"model": AR, "rate": {"kind": "autoregressive", "engine": "batched", "batch": [2]}},
    {
        "model": AR,
        "rate": {
            "kind": "autoregressive",
            "engine": "batched",
            "batch": [2],
            "batching": "length-bucketed",
        },
    },
]


@pytest.fixture
def decode_spy(monkeypatch):
    calls = []
    real = nemotron_batch.NemotronBatchAdapter.decode

    def wrapped(self, prompts, max_new_tokens, **kwargs):
        calls.append({"mode": self.mode, "size": len(prompts), "kwargs": kwargs})
        return real(self, prompts, max_new_tokens, **kwargs)

    def v2_never(*_args, **_kwargs):
        raise AssertionError("Fast-dLLM v2's decode_batch called for a Nemotron cell")

    monkeypatch.setattr(nemotron_batch.NemotronBatchAdapter, "decode", wrapped)
    monkeypatch.setattr(execute, "decode_batch", v2_never)
    return calls


def by_slug(spec):
    return {c.slug: c for c in expand(spec)}


def test_plan_has_no_problems(tmp_path):
    p = plan(make(tmp_path, CELLS), runs_dir=tmp_path / "runs")
    assert p.problems == [], p.problems
    assert len(p.cells) == 7


def test_stub_run_end_to_end(tmp_path, decode_spy, stub_weights):
    spec = make(tmp_path, CELLS)
    runs, results = tmp_path / "runs", tmp_path / "results"
    report = run(spec, runs_dir=runs, results_root=results)
    assert report.decoded == 7 * len(IDS) and report.oom == ()
    # one load per (key, engine): diffusion loop, diffusion batched, AR loop, AR batched
    assert report.loads == 4 and len(stub_weights) == 4

    # every batched call went to the Nemotron batch adapter, with the bench's arguments
    assert {c["mode"] for c in decode_spy} == {"diffusion", "ar"}
    for call in decode_spy:
        kwargs = call["kwargs"]
        assert kwargs["finished_rows"] == "keep" and kwargs["record_steps"] is True
        assert len(kwargs["seeds"]) == call["size"]
        rule = kwargs["planner"].describe()["count"]["rule"]
        assert rule in ({"threshold-prefix", "top-k"} if call["mode"] == "diffusion" else {"top-k"})

    cells = by_slug(spec)
    entry = get_entry(DLLM)
    for slug, cell in cells.items():
        run_dir = runs / cell.run_id
        manifest = read_manifest(run_dir)
        Manifest.model_validate(manifest)
        assert manifest["model"]["revision"] == entry["revision"]
        for item_id in IDS:
            sample = run_dir / "samples" / item_id
            SampleResult.model_validate(read_result(sample))
            for row in read_steps(sample):
                StepRow.model_validate(row)
        engine = manifest["regime"].get("engine")
        if cell.config.engine == "loop":
            assert engine is None, slug
            # B = 1 runs record the model config's attention, as before
            assert manifest["dtype"]["attn_impl"] == "stub", slug
            continue
        # batched runs decode under the padded attention function: the manifest says so
        assert manifest["dtype"]["attn_impl"] == PADDED_ATTENTION == engine["attn_implementation"]
        assert engine["name"] == "batched" and engine["batch_size"] == 2
        assert engine["pad_id"] == PAD_ID
        assert engine["attn_implementation"] == PADDED_ATTENTION
        assert engine["finished_rows"] == "keep"
        assert "block_cache" not in engine and "small_block" not in engine
        assert sorted(i for b in engine["batches"] for i in b) == sorted(IDS)
        assert engine["batching"] == cell.config.batching

    # padded batches mix prompt lengths; length-bucketed ones never do
    padded = read_manifest(runs / cells["ar-b2"].run_id)["regime"]["engine"]["batches"]
    bucketed = read_manifest(runs / cells["ar-b2-lb"].run_id)["regime"]["engine"]["batches"]
    assert padded == [["it-d", "it-a"], ["it-b", "it-e"], ["it-c"]]
    assert bucketed == [["it-d"], ["it-a", "it-b"], ["it-e"], ["it-c"]]

    # the AR key's loop and batched manifests describe the same model and pair
    loop_ar = read_manifest(runs / cells["ar"].run_id)
    batched_ar = read_manifest(runs / cells["ar-b2"].run_id)
    assert loop_ar["model"] == batched_ar["model"]
    assert loop_ar["regime"]["pairs_with"] == batched_ar["regime"]["pairs_with"] == DLLM
    assert batched_ar["regime"]["decoding"]["attn_implementation"] == PADDED_ATTENTION

    # rows with no padding give the loop's AR tokens: every length-bucketed row, and the longest
    # row of each padded batch (the stub's encoder is not padding-aware, so padded rows are not
    # compared here; tests/oracle/test_nemotron_tiny_batch.py checks them on the real code)
    def output(slug, item_id):
        return read_result(runs / cells[slug].run_id / "samples" / item_id)["output_ids"]

    for item_id in IDS:
        assert output("ar-b2-lb", item_id) == output("ar", item_id), item_id
    for batch in padded:
        assert output("ar-b2", batch[0]) == output("ar", batch[0]), batch[0]

    # score + aggregate ran (run with results_root)
    assert (results / "nem" / "report.json").is_file()
    assert not (results / "nem" / "finalize_failed.json").exists()
    scored = json.loads((results / "nem" / "report.json").read_text("utf-8"))
    assert {c["run_id"] for c in scored["cells"]} == {c.run_id for c in cells.values()}


def test_bench_cli_plan_and_status(tmp_path, capsys):
    import importlib.util

    script = Path(__file__).resolve().parents[2] / "scripts" / "bench.py"
    module_spec = importlib.util.spec_from_file_location("bench_cli_nem", script)
    cli = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(cli)
    spec = make(tmp_path, CELLS)
    assert cli.main(["plan", str(spec.path), "--runs-dir", str(tmp_path / "runs")]) == 0
    out = capsys.readouterr().out
    assert "no problems" in out and "ar-b2-lb" in out and "batch=2" in out
