"""Bench with an autoregressive cell: spec, plan, run (tiny random AR model, fake tokenizers),
score and aggregate. No weights, no network."""

import csv
import json
from dataclasses import replace

import pytest

from dllm_planners.analysis.aggregate import aggregate
from dllm_planners.bench.execute import run
from dllm_planners.bench.plan import plan, plan_lines
from dllm_planners.bench.spec import SpecError, expand
from dllm_planners.metrics.broken_words import score_experiment, spec_cells
from dllm_planners.models.ar import ARAdapter
from dllm_planners.models.registry import get_entry
from dllm_planners.runs import RunConfig, resolve_defaults, validate_config
from dllm_planners.trace.io import read_manifest, read_result, read_steps
from dllm_planners.trace.schema import Manifest, SampleResult, StepRow
from tests.integration.test_bench import QWEN, make_spec
from tests.support.bench_fakes import STOP_ID, BenchTokenizer, CountingLoader
from tests.support.tiny_ar import tiny_ar_model

AR_KEY = "qwen3-0.6b-ar"
DLLM_KEY = "qwen3-0.6b-mdlm"
AR = {"model": AR_KEY, "pairs_with": DLLM_KEY, "rate": {"kind": "autoregressive"}}
STEPS1 = {**QWEN, "rate": {"kind": "steps_fraction", "values": [1]}}


class DllmTokenizer(BenchTokenizer):
    """The paired dLLM's tokenizer: its template differs from the AR model's own."""

    def apply_chat_template(self, messages, **_kwargs):
        return "<dllm-user>" + messages[-1]["content"] + "<dllm-assistant>"


def encode(tokenizer, text):
    rendered = tokenizer.apply_chat_template([{"content": text}])
    return tokenizer(rendered).input_ids[0].tolist()


@pytest.fixture(autouse=True)
def tokenizer_loads(monkeypatch):
    calls = []

    def fake(model_key, _entry):
        calls.append(model_key)
        return DllmTokenizer() if model_key == DLLM_KEY else BenchTokenizer()

    monkeypatch.setattr("dllm_planners.bench.plan.default_tokenizer_loader", fake)
    return calls


class ARLoader(CountingLoader):
    """AR keys get a real ARAdapter over a tiny random model; dLLM keys the usual fake."""

    def __call__(self, model_key, entry, cfg):
        if not get_entry(model_key).get("pairs"):
            return super().__call__(model_key, entry, cfg)
        self.calls.append(model_key)
        adapter = ARAdapter(
            tiny_ar_model("qwen3", vocab=32), name=cfg.pairs_with, stop_ids=(STOP_ID,)
        )
        return adapter, BenchTokenizer()


def spec_with(tmp_path, cells, **kwargs):
    return make_spec(tmp_path, cells, max_new=8, **kwargs)


def test_ar_group_requires_one_seed(tmp_path):
    with pytest.raises(SpecError, match="one seed"):
        spec_with(tmp_path, [AR], seeds=(0, 1), name="a")
    with pytest.raises(SpecError, match="one seed"):
        spec_with(tmp_path, [{**AR, "seeds": [0, 1]}], seeds=(0,), name="b")
    assert len(expand(spec_with(tmp_path, [{**AR, "seeds": [3]}], seeds=(0, 1), name="c"))) == 1


def test_ar_rate_takes_no_values(tmp_path):
    bad = {**AR, "rate": {"kind": "autoregressive", "values": [1]}}
    with pytest.raises(SpecError, match="unknown keys"):
        spec_with(tmp_path, [bad], name="v")


def test_ar_slug_and_config(tmp_path):
    spec = spec_with(tmp_path, [{**AR, "tag": "x"}, AR], name="s")
    tagged, plain = expand(spec)
    assert plain.slug == "ar" and tagged.slug == "ar-x"
    assert plain.run_id == f"s-{AR_KEY}-ar-s0"
    cfg = resolve_defaults(plain.run_config)
    assert (cfg.planner, cfg.k, cfg.steps, cfg.tau) == ("topk", 1, None, None)
    assert cfg.pairs_with == DLLM_KEY


def test_ar_pairs_with_defaults_to_the_sole_pair(tmp_path):
    spec = spec_with(tmp_path, [{"model": AR_KEY, "rate": {"kind": "autoregressive"}}], name="d")
    (cell,) = expand(spec)
    assert resolve_defaults(cell.run_config).pairs_with == DLLM_KEY
    assert plan(spec, runs_dir=tmp_path / "runs").problems == []


def test_ambiguous_pair_is_a_plan_problem(tmp_path):
    cells = [{"model": "qwen2.5-7b-instruct-ar", "rate": {"kind": "autoregressive"}}]
    problems = plan(spec_with(tmp_path, cells, name="amb"), runs_dir=tmp_path / "r").problems
    assert any("--pairs-with is required" in p for p in problems)


def test_rate_kind_and_model_paradigm_must_agree(tmp_path):
    dllm_as_ar = {"model": DLLM_KEY, "rate": {"kind": "autoregressive"}}
    ar_as_dllm = {"model": AR_KEY, "rate": QWEN["rate"]}
    with pytest.raises(SpecError, match="pairs_with only applies"):
        spec_with(tmp_path, [{**QWEN, "pairs_with": DLLM_KEY}], name="pw")
    for i, cell in enumerate((dllm_as_ar, ar_as_dllm)):
        spec = spec_with(tmp_path, [cell], name=f"mix{i}")
        assert plan(spec, runs_dir=tmp_path / "runs").problems


def test_ar_sampling_and_block_size_are_plan_problems(tmp_path):
    for i, extra in enumerate(({"block_size": 32}, {"sampling": {"temperature": 0.5}})):
        spec = spec_with(tmp_path, [{**AR, **extra}], name=f"x{i}")
        assert plan(spec, runs_dir=tmp_path / "runs").problems


def test_resolved_ar_config_validates():
    cfg = RunConfig(model=AR_KEY, planner="topk", pairs_with=DLLM_KEY, max_new_tokens=8)
    assert validate_config(cfg) == []
    assert validate_config(resolve_defaults(cfg)) == []
    bare = resolve_defaults(RunConfig(model=AR_KEY, max_new_tokens=8))
    assert validate_config(bare) == []
    assert validate_config(replace(bare, k=2)) != []
    assert validate_config(replace(bare, tau=0.9)) != []
    assert validate_config(replace(bare, steps=4)) != []


def test_plan_reports_ar_hours_unmeasured(tmp_path):
    spec = spec_with(tmp_path, [AR, QWEN], name="h")
    p = plan(spec, runs_dir=tmp_path / "runs")
    assert p.problems == []
    ar_cell = next(c for c in p.cells if c.model == AR_KEY)
    dllm_cells = [c for c in p.cells if c.model == DLLM_KEY]
    assert ar_cell.estimate_source == "unmeasured" and ar_cell.s_per_sample is None
    assert all(c.estimate_source == "fallback" for c in dllm_cells)
    assert p.hours == pytest.approx(sum(c.remaining * c.s_per_sample for c in dllm_cells) / 3600)
    text = "\n".join(plan_lines(p))
    assert "unmeasured" in text and "AR cell" in text


def test_run_encodes_the_ar_cell_with_the_paired_dllm_ids(tmp_path, tokenizer_loads):
    spec = spec_with(tmp_path, [AR], name="enc")
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs, loader=ARLoader())
    (cell,) = expand(spec)
    manifest = read_manifest(runs / cell.run_id)
    Manifest.model_validate(manifest)
    expected = [encode(DllmTokenizer(), i.text) for i in spec.items]
    own = [encode(BenchTokenizer(), i.text) for i in spec.items]
    assert expected != own
    assert manifest["dataset"]["prompt_ids"] == expected
    assert manifest["regime"]["pairs_with"] == DLLM_KEY
    assert manifest["model"]["paradigm"] == "autoregressive"
    assert DLLM_KEY in tokenizer_loads


def test_run_uses_the_injected_tokenizer_loader(tmp_path):
    spec = spec_with(tmp_path, [AR], name="inj")
    seen = []

    def loader(model_key, _entry):
        seen.append(model_key)
        return DllmTokenizer()

    run(spec, runs_dir=tmp_path / "runs", loader=ARLoader(), tokenizer_loader=loader)
    assert DLLM_KEY in seen


def run_all(tmp_path, name="mix"):
    spec = spec_with(tmp_path, [AR, STEPS1], name=name)
    runs, results = tmp_path / "runs", tmp_path / "results"
    loader = ARLoader()
    run(spec, runs_dir=runs, loader=loader)
    return spec, runs, results, loader


def build_report(spec, runs, results):
    score_experiment(spec, runs_dir=runs, results_root=results)
    aggregate(spec.name, results_root=results, cells=spec_cells(spec), spec=spec, runs_dir=runs)
    return json.loads((results / spec.name / "report.json").read_text("utf-8"))


def test_ar_spec_plan_score_aggregate(tmp_path):
    spec, runs, results, loader = run_all(tmp_path)
    assert plan(spec, runs_dir=runs).problems == []
    assert sorted(loader.calls) == sorted([AR_KEY, DLLM_KEY])
    scored = score_experiment(spec, runs_dir=runs, results_root=results)
    assert len(scored.scored) == 2 and not scored.mismatched
    report = build_report(spec, runs, results)
    assert report["report_version"] == 1
    assert {c["model"] for c in report["cells"]} == {AR_KEY, DLLM_KEY}
    assert {r["setting"] for r in report["summary"]} == {"ar", "steps8"}


def test_paired_ar_group_no_reference(tmp_path):
    spec, runs, results, _ = run_all(tmp_path)
    report = build_report(spec, runs, results)
    ar_rows = [r for r in report["paired"] if r["model"] == AR_KEY]
    assert [r["status"] for r in ar_rows] == ["no_reference"]
    assert ar_rows[0]["reference_setting"] is None and ar_rows[0]["reference_run_id"] is None
    assert ar_rows[0]["d_combined_rate"] is None
    for row in report["paired"]:
        assert row["reference_run_id"] is None or AR_KEY not in row["reference_run_id"]
    ar_cell = next(c for c in expand(spec) if c.model == AR_KEY)
    metrics = results / spec.name / "metrics" / f"{ar_cell.run_id}.jsonl"
    rows = [json.loads(line) for line in metrics.read_text("utf-8").splitlines()]
    assert all(r["reference"] is None for r in rows if r["kind"] == "sample")


def test_ar_co_reveal_zero(tmp_path):
    spec, runs, results, _ = run_all(tmp_path)
    ar_cell = next(c for c in expand(spec) if c.model == AR_KEY)
    for item in spec.items:
        result = read_result(runs / ar_cell.run_id / "samples" / item.id)
        assert result["totals"]["nfe_total"] == result["totals"]["n_generated"]
        fwds = [t["reveal_fwd"] for t in result["tokens"]]
        assert len(set(fwds)) == len(fwds)
    build_report(spec, runs, results)
    metrics = results / spec.name / "metrics" / f"{ar_cell.run_id}.jsonl"
    rows = [json.loads(line) for line in metrics.read_text("utf-8").splitlines()]
    words = [r for r in rows if r["kind"] == "word"]
    assert all(not r["co_revealed"] for r in words)
    assert all(not r["pair_co_revealed"] for r in words)
    with (results / spec.name / "summary.csv").open(encoding="utf-8", newline="") as handle:
        summary = {r["setting"]: r for r in csv.DictReader(handle)}
    assert float(summary["ar"]["kept_tokens_per_reveal_fwd"]) == 1.0


def test_ar_trace_validates_trace0(tmp_path):
    """AC1: an AR run's manifest, every `result.json` and every `steps.jsonl` row validate against
    the unchanged trace/0 pydantic models (`TraceModel` forbids extra fields)."""
    spec, runs, _results, _ = run_all(tmp_path)
    ar_cell = next(c for c in expand(spec) if c.model == AR_KEY)
    run_dir = runs / ar_cell.run_id
    Manifest.model_validate(read_manifest(run_dir))
    for item in spec.items:
        sample_dir = run_dir / "samples" / item.id
        result = SampleResult.model_validate(read_result(sample_dir))
        rows = [StepRow.model_validate(row) for row in read_steps(sample_dir)]
        assert result.totals.nfe_total == len(rows) == result.totals.n_generated
        assert rows[0].role == "prefill" and all(r.role == "decode" for r in rows[1:])
