"""Adapter and D2 cells through the production bench path on a tiny random-weight Nemotron built
from the REAL remote code of the pinned revision (CPU, fp32, no weights; tests/support/
tiny_nemotron.py). Only transformers' `from_pretrained` (the model loader and the tokenizer) is
patched, to return the tiny model and a fake tokenizer: `bench.execute.default_loader` ->
`load_nemotron_batch` -> `load_nemotron_adapter` -> `load_nemotron` -> `attach_adapter` all run
for real, against a fixture registry holding the base key (M0) and one `-ft-` adapter key whose
adapter (nonzero LoRA, `step.json`, true fingerprint) is saved in `tmp_path`. Skipped when the
pinned config and code are not in the local HF cache. Random weights check the mechanics only."""

import json

import pytest
import torch
import transformers

from dllm_planners.bench import execute
from dllm_planners.bench.execute import run
from dllm_planners.bench.plan import plan
from dllm_planners.bench.spec import expand
from dllm_planners.models import nemotron_batch
from dllm_planners.models.nemotron import MASK_ID, MASK_TOKEN, STOP_ID, STOP_TOKEN, load_nemotron
from dllm_planners.models.nemotron_lora import (
    ADAPTER_SCOPE,
    AdapterError,
    adapter_fingerprint,
    adapter_info,
    lora_layers,
)
from dllm_planners.models.registry import get_entry
from dllm_planners.trace.io import read_manifest, read_steps
from dllm_planners.trace.schema import Manifest
from tests.integration.test_bench_nemotron_stub import NemTok, batched, make
from tests.support.bench_fakes import BenchTokenizer
from tests.support.tiny_nemotron import VOCAB, tiny_base, with_lora
from tests.unit.test_nemotron_lora import BASE, FT, ft_entry, write_registry

STEP = 11
SCALES = (1.15, 1.3)


class TinyTok(NemTok):
    """NemTok over the tiny model's vocabulary (prompt ids 1..29, Nemotron's mask and stop
    pieces), so `load_nemotron_adapter`'s id checks pass and every generated id decodes."""

    def __init__(self) -> None:
        BenchTokenizer.__init__(self, vocab_size=VOCAB)
        self.pieces[MASK_ID] = MASK_TOKEN
        self.pieces[STOP_ID] = STOP_TOKEN


@pytest.fixture
def tiny_hub(tmp_path, monkeypatch):
    """The fixture registry (M0 plus FT, whose adapter is saved under tmp_path) and transformers'
    `from_pretrained` returning a fresh tiny model / TinyTok. Returns the adapter directory and
    the list of model loads (hf ids)."""
    tiny_base()  # skips here, before any patching, when the remote code is not cached
    wrapper, _ = with_lora()
    adapter_dir = tmp_path / "adapter"
    # the tiny vocab differs from the hub config's, so PEFT would also save the embeddings
    wrapper.save_pretrained(str(adapter_dir), save_embedding_layers=False)
    (adapter_dir / "step.json").write_text(json.dumps({"step": STEP, "arm": "m1"}), "utf-8")
    write_registry(tmp_path, monkeypatch, ft_entry(adapter_dir))
    assert get_entry(FT)["loader"] == "AutoModel"

    loads = []

    def model_from_pretrained(hf_id, **_kwargs):
        loads.append(hf_id)
        model = tiny_base()
        model.to = lambda *_a, **_k: model  # the loaders place it on cuda; this test is CPU
        return model

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", model_from_pretrained)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_k: TinyTok())
    monkeypatch.setattr(
        "dllm_planners.bench.plan.default_tokenizer_loader", lambda _key, _entry: TinyTok()
    )
    return adapter_dir, loads


@pytest.fixture
def decode_spy(monkeypatch):
    """Per batched decode call: the model's adapter record, the lora_A calls it made, and the
    conf_scale it was given."""
    calls = []
    real = nemotron_batch.NemotronBatchAdapter.decode

    def wrapped(self, prompts, max_new_tokens, **kwargs):
        count = [0]
        hooks = [
            module.register_forward_pre_hook(lambda *_: count.__setitem__(0, count[0] + 1))
            for layer in lora_layers(self.model)
            for module in layer.lora_A.values()
        ]
        try:
            out = real(self, prompts, max_new_tokens, **kwargs)
        finally:
            for hook in hooks:
                hook.remove()
        calls.append(
            {
                "adapter": adapter_info(self.model),
                "lora_calls": count[0],
                "conf_scale": kwargs.get("conf_scale"),
            }
        )
        return out

    monkeypatch.setattr(nemotron_batch.NemotronBatchAdapter, "decode", wrapped)
    return calls


def pard(model, **extra):
    return {**batched("threshold-prefix", [0.9]), "model": model, **extra}


def test_bench_runs_adapter_weights_and_records_fingerprint(tmp_path, tiny_hub, decode_spy):
    adapter_dir, loads = tiny_hub
    spec = make(tmp_path, [pard(BASE), pard(FT)])
    runs = tmp_path / "runs"
    assert plan(spec, runs_dir=runs).problems == []
    report = run(spec, runs_dir=runs)
    assert report.loads == 2 and len(loads) == 2  # one load per model key
    by_key = {}
    for call in decode_spy:
        key = FT if call["adapter"] else BASE
        by_key.setdefault(key, []).append(call["lora_calls"])
    assert len(by_key[BASE]) == len(by_key[FT]) == 3  # 5 items in batches of 2
    assert all(n == 0 for n in by_key[BASE])  # M0 has no LoRA layers
    assert all(n > 0 for n in by_key[FT])  # the attached adapter ran in the denoise forwards
    assert {call["conf_scale"] for call in decode_spy} == {None}  # absent: not passed at all

    base_cell, ft_cell = expand(spec)
    m0 = read_manifest(runs / base_cell.run_id)
    ft = read_manifest(runs / ft_cell.run_id)
    Manifest.model_validate(ft)
    assert "adapter" not in m0["model"]
    assert ft["model"]["key"] == FT
    assert ft["model"]["adapter"] == {
        "path": str(adapter_dir),
        "fingerprint": adapter_fingerprint(adapter_dir),
        "scope": ADAPTER_SCOPE,
        "step": STEP,  # read from step.json by attach_adapter
    }
    assert "conf_scale" not in ft["regime"] and "conf_scale" not in m0["regime"]


def test_load_nemotron_requires_step_json_for_ft_keys(tiny_hub):
    adapter_dir, _ = tiny_hub
    model, _ = load_nemotron(get_entry(FT), torch.float32, device="cpu")
    assert adapter_info(model)["step"] == STEP
    (adapter_dir / "step.json").unlink()
    with pytest.raises(AdapterError, match="step.json"):
        load_nemotron(get_entry(FT), torch.float32, device="cpu")
    assert adapter_info(load_nemotron(get_entry(BASE), torch.float32, device="cpu")[0]) is None


@pytest.fixture
def view_spy(monkeypatch):
    """Every `block_view` call of the batched decoder: the raw logits, the scale it got, the
    scale the running cell asked for (set by wrapping `_run_batched_cell`) and the view."""
    current = {}
    views = []
    real_view = nemotron_batch.block_view
    real_cell = execute._run_batched_cell

    def spy_view(logits, block, *args, **kwargs):
        out = real_view(logits, block, *args, **kwargs)
        views.append(
            {
                "run_id": current["run_id"],
                "logits": logits.detach().clone(),
                "block": block.clone(),
                "conf_scale": kwargs.get("conf_scale"),
                "view": out,
            }
        )
        return out

    def spy_cell(cell, *args, **kwargs):
        current["run_id"] = cell.run_id
        return real_cell(cell, *args, **kwargs)

    monkeypatch.setattr(nemotron_batch, "block_view", spy_view)
    monkeypatch.setattr(execute, "_run_batched_cell", spy_cell)
    return views


def test_bench_d2_cells_use_their_own_scale(tmp_path, tiny_hub, decode_spy, view_spy):
    _, loads = tiny_hub
    spec = make(tmp_path, [pard(BASE, conf_scale=s) for s in SCALES])
    runs = tmp_path / "runs"
    p = plan(spec, runs_dir=runs)
    assert p.problems == [] and len({c.group_key for c in p.cells}) == 1
    report = run(spec, runs_dir=runs)
    assert report.loads == 1 and len(loads) == 1  # two cells in one loader group
    assert [call["conf_scale"] for call in decode_spy] == [SCALES[0]] * 3 + [SCALES[1]] * 3

    scale_of = {cell.run_id: scale for cell, scale in zip(expand(spec), SCALES, strict=True)}
    for run_id, scale in scale_of.items():
        mine = [v for v in view_spy if v["run_id"] == run_id]
        assert mine and all(v["conf_scale"] == scale for v in mine)
        for v in mine:
            cand = torch.nonzero(v["block"] == MASK_ID).flatten()
            logits = v["logits"][cand]
            argmax = logits.argmax(dim=-1)
            want = torch.softmax(scale * logits, dim=-1).gather(-1, argmax[:, None])[:, 0]
            unscaled = torch.softmax(logits, dim=-1).gather(-1, argmax[:, None])[:, 0]
            assert torch.equal(v["view"].tok, argmax)  # the chosen token is the raw argmax
            assert torch.allclose(v["view"].conf, want, atol=1e-6)
            assert not torch.allclose(v["view"].conf, unscaled)
        # the trace on disk holds exactly these confidences, step by step
        recorded = sorted(
            row["conf"]
            for item in (runs / run_id / "samples").iterdir()
            for row in read_steps(item)
            if row["role"] == "decode"
        )
        assert recorded == sorted(v["view"].conf.float().tolist() for v in mine)
        manifest = read_manifest(runs / run_id)
        assert manifest["regime"]["conf_scale"] == scale
        Manifest.model_validate(manifest)
