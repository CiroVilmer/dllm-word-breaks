"""The confidence scale of the Nemotron diffusion decoders (D2): `block_view(conf_scale=s)` keeps
the argmax of the raw logits and takes `conf`, `top_p` and `entropy` from softmax(s * logits); the
spec key `conf_scale` makes its own cell (slug marker `-cs<s>`), leaves every existing cell id as
it was when absent, and `plan` refuses it outside the Nemotron diffusion key's batched engine.
CPU only (random logits and the Nemotron stub)."""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from dllm_planners.bench.plan import plan
from dllm_planners.bench.spec import (
    OMIT_WHEN_DEFAULT,
    SpecError,
    expand,
    load_spec,
    make_cell_id,
)
from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import PromptAlignedBlocks
from dllm_planners.metrics.broken_words import cell_tag
from dllm_planners.models import nemotron
from dllm_planners.models.nemotron import BLOCK, MASK_ID, STOP_ID, NemotronAdapter, block_view
from dllm_planners.models.nemotron_batch import decode_batch_nemotron
from dllm_planners.runs import RunConfig
from tests.integration.test_bench_nemotron_stub import DLLM, batched, make
from tests.support.stub_nemotron import StubNemotronModel

ROOT = Path(__file__).resolve().parents[2]
VOCAB = 300


def random_block(seed=0):
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn(BLOCK, VOCAB, generator=gen) * 4.0
    block = torch.full((BLOCK,), MASK_ID, dtype=torch.long)
    block[:5] = torch.arange(5) + 200  # revealed slots are not candidates
    return logits, block


def view(logits, block, **kwargs):
    return block_view(logits, block, 40, 40, mask_id=MASK_ID, softmax_dtype=None, top_k=5, **kwargs)


def test_conf_scale_keeps_argmax_and_scales_conf():
    logits, block = random_block()
    cand = torch.nonzero(block == MASK_ID).flatten()
    base = view(logits, block)
    assert torch.equal(view(logits, block, conf_scale=1.0).conf, base.conf)  # the default
    for s in (1.15, 1.3, 0.5):
        scaled = view(logits, block, conf_scale=s)
        probs = torch.softmax(s * logits, dim=-1)[cand]
        argmax = logits.argmax(dim=-1)[cand]
        assert torch.equal(scaled.tok, argmax) and torch.equal(scaled.tok, base.tok)
        assert torch.equal(scaled.pos, base.pos)
        assert torch.allclose(scaled.conf, probs.gather(-1, argmax[:, None])[:, 0], atol=1e-7)
        top_p, top_ids = torch.topk(probs, 5, dim=-1)
        assert torch.allclose(scaled.top_p, top_p, atol=1e-7)
        assert torch.equal(scaled.top_ids, top_ids)
        entropy = -(probs * torch.log(probs)).sum(dim=-1)
        assert torch.allclose(scaled.entropy, entropy, atol=1e-5)
        assert not torch.allclose(scaled.conf, base.conf)  # the scale did something
        assert scaled.cost == base.cost


def test_conf_scale_rejects_non_positive_or_non_finite():
    logits, block = random_block()
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="conf_scale"):
            view(logits, block, conf_scale=bad)
        with pytest.raises(ValueError, match="conf_scale"):
            NemotronAdapter(StubNemotronModel(), max_new_tokens=64, conf_scale=bad)
        with pytest.raises(ValueError, match="conf_scale"):
            decode_batch_nemotron(
                StubNemotronModel(),
                [[5, 6, 7]],
                64,
                mode="diffusion",
                planner=build_planner("threshold-prefix", tau=0.9),
                conf_scale=bad,
            )
    with pytest.raises(ValueError, match="diffusion"):  # AR mode takes the argmax: no scale
        decode_batch_nemotron(StubNemotronModel(), [[5, 6, 7]], 64, mode="ar", conf_scale=1.3)


@pytest.fixture
def view_spy(monkeypatch):
    """Records the conf_scale every `block_view` call of the B = 1 adapter gets."""
    scales = []
    real = nemotron.block_view

    def spy(*args, **kwargs):
        scales.append(kwargs.get("conf_scale"))
        return real(*args, **kwargs)

    monkeypatch.setattr(nemotron, "block_view", spy)
    return scales


def test_single_sample_adapter_passes_its_scale(view_spy):
    def run(**kwargs):
        return decode(
            NemotronAdapter(StubNemotronModel(n_layers=2), max_new_tokens=64, **kwargs),
            build_planner("threshold-prefix", tau=0.9),
            PromptAlignedBlocks(BLOCK),
            StopPolicy(stop_ids=(STOP_ID,), mask_id=MASK_ID),
            torch.arange(2, 47),
            64,
        )

    plain = run()
    assert view_spy and set(view_spy) == {1.0}
    view_spy.clear()
    scaled = run(conf_scale=1.3)
    assert view_spy and set(view_spy) == {1.3}
    first = next(s for s in plain.steps if s.role == "decode")
    first_scaled = next(s for s in scaled.steps if s.role == "decode")
    assert first.cand == first_scaled.cand and first.conf != first_scaled.conf


def test_conf_scale_none_keeps_existing_cell_ids():
    assert RunConfig(model=DLLM).conf_scale is None
    assert "conf_scale" in OMIT_WHEN_DEFAULT
    cfg = RunConfig(
        model=DLLM,
        planner="threshold-prefix",
        tau=0.9,
        max_new_tokens=64,
        engine="batched",
        batch_size=32,
    )
    rev = "0d51902da1f8869f83413ce642fab402fa5641e0"
    base_id = make_cell_id("sha", DLLM, rev, cfg)
    assert make_cell_id("sha", DLLM, rev, replace(cfg, conf_scale=None)) == base_id
    ids = {make_cell_id("sha", DLLM, rev, replace(cfg, conf_scale=s)) for s in (1.15, 1.3)}
    assert len(ids) == 2 and base_id not in ids
    # the ids recorded in the committed results of experiment 2 A (mgsm)
    report = json.loads((ROOT / "results" / "nemo-a-mgsm" / "report.json").read_text("utf-8"))
    spec = load_spec(ROOT / "configs" / "experiments" / "nemo-a-mgsm.yaml")
    assert [c.cell_id for c in expand(spec)] == [c["cell_id"] for c in report["cells"]]


def d2_cell(scale, **rate_extra):
    return {**batched("threshold-prefix", [0.9], **rate_extra), "conf_scale": scale}


def test_spec_conf_scale_slug_and_plan_rejects_fast_dllm_v2(tmp_path):
    spec = make(tmp_path, [batched("threshold-prefix", [0.9]), d2_cell(1.15), d2_cell(1.3)])
    cells = expand(spec)
    assert [c.slug for c in cells] == ["ptau0.9-b2", "ptau0.9-b2-cs1.15", "ptau0.9-b2-cs1.3"]
    assert [c.config.conf_scale for c in cells] == [None, 1.15, 1.3]
    assert [cell_tag(c.slug) for c in cells] == ["b2", "b2-cs1.15", "b2-cs1.3"]
    assert len({c.cell_id for c in cells}) == 3
    p = plan(spec, runs_dir=tmp_path / "runs")
    assert p.problems == [], p.problems
    assert len({c.group_key for c in p.cells}) == 1  # one model load for the three cells
    # an int scale is the same cell as its float
    assert expand(make(tmp_path, [d2_cell(2)], name="int"))[0].slug == "ptau0.9-b2-cs2.0"

    v2 = {
        "model": "fast-dllm-v2-1.5b",
        "rate": {"kind": "threshold", "tau": [0.9], "engine": "batched", "batch": [2]},
        "conf_scale": 1.15,
    }
    loop = {"model": DLLM, "rate": {"kind": "threshold-prefix", "tau": [0.9]}, "conf_scale": 1.3}
    p = plan(make(tmp_path, [v2, loop], name="bad"), runs_dir=tmp_path / "runs")
    assert len(p.problems) == 2, p.problems
    assert "conf_scale" in p.problems[0] and "fast-dllm-v2-1.5b" in p.problems[0]
    assert "conf_scale" in p.problems[1] and "batched" in p.problems[1]

    for bad in (0, -1.0, "1.2", True, float("inf"), None):
        with pytest.raises(SpecError, match="conf_scale"):
            make(tmp_path, [d2_cell(bad)], name="worse")
