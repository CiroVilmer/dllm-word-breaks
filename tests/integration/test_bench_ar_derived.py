"""Derived AR cells (`derive_from`): Qwen2.5-7B's Dream pair built from its Fast-dLLM pair run.

A temporary registry gives both pairs stop ids inside the tiny model's vocabulary (Fast-dLLM pair
{30}, Dream pair {30, X}, with X a token the model really generates), so the derived cut is
exercised. The derived cell must equal a direct run of the Dream pair, load no model, and be
refused when it cannot be exact."""

import json
from collections import Counter
from pathlib import Path

import pytest
import torch
import yaml

from dllm_planners.bench.execute import BenchError, run
from dllm_planners.bench.plan import plan
from dllm_planners.bench.spec import expand
from dllm_planners.models import registry as registry_module
from dllm_planners.models.ar import ARAdapter, ar_pair
from dllm_planners.models.registry import get_entry
from dllm_planners.trace.io import read_manifest, read_result
from dllm_planners.trace.schema import Manifest, SampleResult
from tests.integration.test_bench import make_spec
from tests.support.bench_fakes import STOP_ID, BenchTokenizer, write_dataset
from tests.support.tiny_ar import tiny_ar_model

QWEN7 = "qwen2.5-7b-instruct-ar"
V2 = "fast-dllm-v2-7b"
DREAM = "dream-7b-instruct"
IDS = [f"it-{c}" for c in "abcdefgh"]


def use_registry(monkeypatch, tmp_path, dream_stops, v2_stops=(STOP_ID,)):
    data = yaml.safe_load(registry_module.REGISTRY_PATH.read_text("utf-8"))
    pairs = data["models"][QWEN7]["pairs"]
    pairs[V2]["stop_ids"] = list(v2_stops)
    pairs[DREAM]["stop_ids"] = list(dream_stops)
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(data), "utf-8")
    monkeypatch.setattr(registry_module.load_registry, "__defaults__", (path,))
    monkeypatch.setattr(registry_module.get_entry, "__defaults__", (path,))


@pytest.fixture(autouse=True)
def tokenizers(monkeypatch):
    calls = []

    def fake(model_key, _entry):
        calls.append(model_key)
        return BenchTokenizer()

    monkeypatch.setattr("dllm_planners.bench.plan.default_tokenizer_loader", fake)
    return calls


class PairLoader:
    """A tiny random model with the stop set of the cell's pair (from the registry)."""

    def __init__(self):
        self.calls = []

    def __call__(self, model_key, entry, cfg):
        self.calls.append((model_key, cfg.pairs_with))
        stops = ar_pair(get_entry(model_key), cfg.pairs_with).stop_ids
        model = tiny_ar_model("qwen2", vocab=32)
        return ARAdapter(model, name=entry["hf_id"], stop_ids=stops), BenchTokenizer()


def dataset(tmp_path):
    path = tmp_path / "data.jsonl"
    write_dataset(path, IDS)
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    text = {i: "y" * (2 + 3 * n) for n, i in enumerate(IDS)}
    path.write_text("".join(json.dumps({**r, "text": text[r["id"]]}) + "\n" for r in rows), "utf-8")
    return path


def gen(pairs_with, batch, **extra):
    rate = {"kind": "autoregressive", "engine": "hf-generate", "batch": batch}
    return {"model": QWEN7, "pairs_with": pairs_with, "rate": rate, **extra}


def outputs(run_dir: Path) -> dict:
    return {p.name: read_result(p)["output_ids"] for p in sorted((run_dir / "samples").iterdir())}


def common_token(tmp_path, monkeypatch):
    """A token the tiny model generates often (the second stop of the Dream pair)."""
    use_registry(monkeypatch, tmp_path, dream_stops=(STOP_ID,))
    probe = make_spec(tmp_path, [gen(V2, [1])], max_new=10, name="probe", dataset=dataset(tmp_path))
    run(probe, runs_dir=tmp_path / "probe-runs", loader=PairLoader())
    (cell,) = expand(probe)
    counts = Counter(
        t for out in outputs(tmp_path / "probe-runs" / cell.run_id).values() for t in out[1:6]
    )
    counts.pop(STOP_ID, None)
    return counts.most_common(1)[0][0]


@pytest.mark.parametrize("batch", [1, 3])
def test_derived_equals_a_direct_run_and_loads_no_model(tmp_path, monkeypatch, batch):
    x = common_token(tmp_path, monkeypatch)
    use_registry(monkeypatch, tmp_path, dream_stops=(STOP_ID, x))
    data = dataset(tmp_path)
    cells = [gen(V2, [batch]), gen(DREAM, [batch], derive_from=V2, tag="dream")]
    spec = make_spec(tmp_path, cells, max_new=10, name="d", dataset=data)
    direct_spec = make_spec(
        tmp_path, [gen(DREAM, [batch], tag="dream")], max_new=10, name="x", dataset=data
    )
    runs = tmp_path / "runs"
    loader = PairLoader()
    report = run(spec, runs_dir=runs, loader=loader)
    assert loader.calls == [(QWEN7, V2)]  # the derived cell loads nothing
    run(direct_spec, runs_dir=runs, loader=PairLoader())
    source, derived = expand(spec)
    (direct,) = expand(direct_spec)
    assert report.decoded == 2 * len(IDS)
    got, want = outputs(runs / derived.run_id), outputs(runs / direct.run_id)
    assert got == want
    assert got != outputs(runs / source.run_id), "the second stop never cut: not exercised"
    manifest = read_manifest(runs / derived.run_id)
    Manifest.model_validate(manifest)
    assert manifest["model"]["stop_ids"] == [STOP_ID, x]
    assert manifest["regime"]["derived_from"]["run_id"] == source.run_id
    assert manifest["regime"]["pairs_with"] == DREAM
    for sid in IDS:
        result = read_result(runs / derived.run_id / "samples" / sid)
        SampleResult.model_validate(result)
        assert result["totals"]["wall_s"] == 0.0
        direct_result = read_result(runs / direct.run_id / "samples" / sid)
        for key in ("output_ids", "stopped_by", "tokens"):
            assert result[key] == direct_result[key], (sid, key)
        totals = {k: v for k, v in result["totals"].items() if k not in ("wall_s", "t_forward_s")}
        direct_totals = {
            k: v for k, v in direct_result["totals"].items() if k not in ("wall_s", "t_forward_s")
        }
        assert totals == direct_totals


def test_derived_cell_resumes_and_waits_for_its_source(tmp_path, monkeypatch):
    use_registry(monkeypatch, tmp_path, dream_stops=(STOP_ID, 7))
    cells = [gen(V2, [2]), gen(DREAM, [2], derive_from=V2, tag="dream")]
    spec = make_spec(tmp_path, cells, max_new=10, name="r", dataset=dataset(tmp_path))
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs, loader=PairLoader(), limit=3)  # 2 batches of the source
    source, derived = expand(spec)
    assert set(outputs(runs / derived.run_id)) == set(outputs(runs / source.run_id))
    assert len(outputs(runs / source.run_id)) == 4
    report = run(spec, runs_dir=runs, loader=PairLoader())
    assert len(outputs(runs / derived.run_id)) == len(IDS)
    assert report.decoded == 2 * (len(IDS) - 4)


def test_plan_refuses_a_derived_cell_that_cannot_be_exact(tmp_path, monkeypatch):
    data = dataset(tmp_path)
    use_registry(monkeypatch, tmp_path, dream_stops=(STOP_ID, 7))
    no_source = make_spec(
        tmp_path, [gen(DREAM, [2], derive_from=V2, tag="d")], name="a", dataset=data
    )
    assert any("needs a non-derived" in p for p in plan(no_source).problems)
    other_batch = [gen(V2, [1]), gen(DREAM, [2], derive_from=V2, tag="d")]
    spec = make_spec(tmp_path, other_batch, name="b", dataset=data)
    assert any("needs a non-derived" in p for p in plan(spec).problems)
    limits = [gen(V2, [2]), gen(DREAM, [2], derive_from=V2, tag="d", limit=3)]
    spec = make_spec(tmp_path, limits, name="c", dataset=data)
    assert any("limit 3 differs" in p for p in plan(spec).problems)
    use_registry(monkeypatch, tmp_path, dream_stops=(7,))  # does not contain the source's 30
    spec = make_spec(
        tmp_path, [gen(V2, [2]), gen(DREAM, [2], derive_from=V2, tag="d")], name="e", dataset=data
    )
    assert any("does not contain the source's" in p for p in plan(spec).problems)


class OtherDllmTokenizer(BenchTokenizer):
    def apply_chat_template(self, messages, **_kwargs):
        return "<other>" + messages[-1]["content"]


def test_prompt_ids_must_match(tmp_path, monkeypatch):
    use_registry(monkeypatch, tmp_path, dream_stops=(STOP_ID, 7))
    monkeypatch.setattr(
        "dllm_planners.bench.plan.default_tokenizer_loader",
        lambda key, _entry: OtherDllmTokenizer() if key == DREAM else BenchTokenizer(),
    )
    cells = [gen(V2, [2]), gen(DREAM, [2], derive_from=V2, tag="d")]
    spec = make_spec(tmp_path, cells, max_new=10, name="p", dataset=dataset(tmp_path))
    assert any("prompt ids differ" in p for p in plan(spec, check_prompts=True).problems)
    with pytest.raises(BenchError, match="prompt ids differ"):
        run(spec, runs_dir=tmp_path / "runs", loader=PairLoader())


def test_plan_counts_a_derived_cell_as_zero_hours(tmp_path, monkeypatch):
    use_registry(monkeypatch, tmp_path, dream_stops=(STOP_ID, 7))
    cells = [gen(V2, [2]), gen(DREAM, [2], derive_from=V2, tag="dream")]
    spec = make_spec(tmp_path, cells, max_new=10, name="z", dataset=dataset(tmp_path))
    source, derived = plan(spec, runs_dir=tmp_path / "runs").cells
    assert (derived.estimate_source, derived.s_per_sample) == ("derived", 0.0)
    assert source.estimate_source == "unmeasured"


def test_default_run_finalizes_generate_derived_and_oom_cells(tmp_path, monkeypatch):
    """`bench.py run`'s default path: decode, then score + aggregate into report.json, with a
    loop cell, hf-generate b1 and b3, an OOM cell (b4) and a derived cell."""
    from dllm_planners.bench import execute

    real = execute.generate_batch

    def fake(model, prompts, **kwargs):
        if len(prompts) >= 4:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (fake)")
        return real(model, prompts, **kwargs)

    monkeypatch.setattr(execute, "generate_batch", fake)
    use_registry(monkeypatch, tmp_path, dream_stops=(STOP_ID, 7))
    cells = [
        {"model": QWEN7, "pairs_with": V2, "rate": {"kind": "autoregressive"}},
        gen(V2, [1, 3, 4]),
        gen(DREAM, [3], derive_from=V2, tag="dream"),
    ]
    spec = make_spec(tmp_path, cells, max_new=10, name="fin", dataset=dataset(tmp_path))
    runs, results = tmp_path / "runs", tmp_path / "results"
    report = run(spec, runs_dir=runs, loader=PairLoader(), results_root=results)
    expanded = expand(spec)
    by_slug = {c.slug: c for c in expanded}
    assert report.oom == (by_slug["ar-gen-b4"].run_id,)
    assert not (results / spec.name / "finalize_failed.json").exists()
    data = json.loads((results / spec.name / "report.json").read_text("utf-8"))
    cells_by_id = {c["cell_id"]: c for c in data["cells"]}
    assert set(cells_by_id) == {c.cell_id for c in expanded}
    for slug in ("ar", "ar-gen-b1", "ar-gen-b3", "ar-gen-b3-dream"):
        assert cells_by_id[by_slug[slug].cell_id]["n_scored"] == len(IDS), slug
    assert cells_by_id[by_slug["ar-gen-b4"].cell_id]["n_scored"] == 0
    assert all(r["status"] == "no_reference" for r in data["paired"] if r["model"] == QWEN7)
    tags = {c["setting"]: c["tag"] for c in data["cells"]}
    assert tags.get("ar-gen-b3") is None and tags.get("ar-gen-b3-dream") == "dream"


def test_derived_batch1_raised_limit_resumes(tmp_path, monkeypatch):
    use_registry(monkeypatch, tmp_path, dream_stops=(STOP_ID, 7))
    data = dataset(tmp_path)
    runs = tmp_path / "runs"

    def spec_at(limit):
        cells = [
            gen(V2, [1], limit=limit),
            gen(DREAM, [1], derive_from=V2, tag="dream", limit=limit),
        ]
        return make_spec(tmp_path, cells, max_new=10, name="lim", dataset=data)

    run(spec_at(3), runs_dir=runs, loader=PairLoader())
    report = run(spec_at(6), runs_dir=runs, loader=PairLoader())
    source, derived = expand(spec_at(6))
    assert report.decoded == 2 * 3
    assert set(outputs(runs / derived.run_id)) == set(outputs(runs / source.run_id))
    assert len(outputs(runs / derived.run_id)) == 6
    batches = read_manifest(runs / derived.run_id)["regime"]["engine"]["batches"]
    assert len(batches) == 6
