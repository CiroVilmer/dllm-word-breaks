"""Bench with engine `hf-generate` AR cells (tiny random AR model on CPU, fake tokenizers): the
outputs equal the loop engine's, one model load serves both engines, manifests and traces validate,
canonical batches, resume by batch, regenerated-row mismatches, session limit by batches,
`--max-hours` between batches, out-of-memory recorded per cell, and scoring on the new cells."""

import json

import pytest
import torch

from dllm_planners.bench import execute
from dllm_planners.bench.execute import OOM_NAME, REGEN_MISMATCH_NAME, BenchError, run
from dllm_planners.bench.spec import expand
from dllm_planners.trace.io import read_manifest, read_result, read_steps
from dllm_planners.trace.schema import Manifest, SampleResult, StepRow
from tests.integration.test_bench_ar import AR, AR_KEY, ARLoader, spec_with
from tests.integration.test_bench_ar import tokenizer_loads as tokenizer_loads  # noqa: F401

IDS = [f"it-{c}" for c in "abcdefg"]


def gen(batch):
    return {**AR, "rate": {"kind": "autoregressive", "engine": "hf-generate", "batch": batch}}


def make(tmp_path, cells, name="g", ids=IDS):
    from tests.support.bench_fakes import write_dataset

    dataset = tmp_path / f"{name}.jsonl"
    texts = {i: "x" * (3 + 2 * n) for n, i in enumerate(ids)}  # prompt lengths all differ
    write_dataset(dataset, ids)
    lines = [json.loads(line) for line in dataset.read_text("utf-8").splitlines()]
    dataset.write_text(
        "".join(json.dumps({**obj, "text": texts[obj["id"]]}) + "\n" for obj in lines), "utf-8"
    )
    return spec_with(tmp_path, cells, name=name, dataset=dataset)


def outputs(run_dir):
    samples = sorted((run_dir / "samples").iterdir())
    return {p.name: read_result(p)["output_ids"] for p in samples}


def test_generate_cells_equal_the_loop_cell(tmp_path):
    spec = make(tmp_path, [AR, gen([1, 3])])
    runs = tmp_path / "runs"
    loader = ARLoader()
    report = run(spec, runs_dir=runs, loader=loader)
    assert loader.calls == [AR_KEY]  # one load serves the loop and both generate cells
    loop_cell, b1, b3 = expand(spec)
    assert report.decoded == 3 * len(IDS) and report.oom == ()
    reference = outputs(runs / loop_cell.run_id)
    for cell in (b1, b3):
        run_dir = runs / cell.run_id
        assert outputs(run_dir) == reference
        manifest = read_manifest(run_dir)
        Manifest.model_validate(manifest)
        engine = manifest["regime"]["engine"]
        assert (engine["name"], engine["batch_size"]) == ("hf-generate", cell.config.batch_size)
        batches = engine["batches"]
        assert sorted(i for b in batches for i in b) == sorted(IDS)
        assert all(len(b) <= cell.config.batch_size for b in batches)
        for sid in IDS:
            sample_dir = run_dir / "samples" / sid
            result = read_result(sample_dir)
            SampleResult.model_validate(result)
            for row in read_steps(sample_dir):
                StepRow.model_validate(row)
                assert row["cost"]["t_forward_ms"] == 0.0
            assert result["totals"]["wall_s"] == result["totals"]["t_forward_s"] >= 0
    assert "engine" not in read_manifest(runs / loop_cell.run_id)["regime"]


def test_resume_regenerates_whole_batches_and_records_mismatches(tmp_path):
    spec = make(tmp_path, [gen([3])])
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs, loader=ARLoader())
    (cell,) = expand(spec)
    run_dir = runs / cell.run_id
    batches = read_manifest(run_dir)["regime"]["engine"]["batches"]
    first, second = batches[0][0], batches[0][1]
    stored = read_result(run_dir / "samples" / second)
    tampered = {**stored, "output_ids": stored["output_ids"][:-1] + [1]}
    (run_dir / "samples" / second / "result.json").write_text(json.dumps(tampered), "utf-8")
    import shutil

    shutil.rmtree(run_dir / "samples" / first)
    report = run(spec, runs_dir=runs, loader=ARLoader())
    assert report.decoded == 1
    assert (run_dir / "samples" / first / "result.json").is_file()
    lines = (run_dir / REGEN_MISMATCH_NAME).read_text("utf-8").splitlines()
    assert [json.loads(line)["item_id"] for line in lines] == [second]
    assert read_result(run_dir / "samples" / second)["output_ids"] == tampered["output_ids"]


def test_resume_refuses_other_batches(tmp_path):
    spec = make(tmp_path, [gen([3])])
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs, loader=ARLoader(), limit=3)
    (cell,) = expand(spec)
    path = runs / cell.run_id / "manifest.json"
    manifest = json.loads(path.read_text("utf-8"))
    manifest["regime"]["engine"]["batches"].reverse()
    path.write_text(json.dumps(manifest), "utf-8")
    from dllm_planners.bench.plan import plan

    assert any("other batches" in p for p in plan(spec, runs_dir=runs).problems)
    loader = ARLoader()
    with pytest.raises(BenchError, match="other batches"):
        run(spec, runs_dir=runs, loader=loader)
    assert loader.calls == []  # refused before any model load


def test_batch1_raised_limit_resumes_like_the_loop(tmp_path):
    """At batch 1 the cell `limit` is outside the cell id: raising it resumes the run (the
    recorded single-item batches are all in the new list), and the manifest records the new
    batches."""
    runs = tmp_path / "runs"
    small = make(tmp_path, [{**gen([1]), "limit": 2}, {**AR, "limit": 2}])
    run(small, runs_dir=runs, loader=ARLoader())
    (b1_small, _loop_small) = expand(small)
    before = outputs(runs / b1_small.run_id)
    big = make(tmp_path, [{**gen([1]), "limit": 5}, {**AR, "limit": 5}])
    (b1_big, loop_big) = expand(big)
    assert b1_big.cell_id == b1_small.cell_id
    report = run(big, runs_dir=runs, loader=ARLoader())
    after = outputs(runs / b1_big.run_id)
    assert len(after) == 5 and report.decoded == 2 * 3
    assert {k: after[k] for k in before} == before
    assert after == outputs(runs / loop_big.run_id)
    batches = read_manifest(runs / b1_big.run_id)["regime"]["engine"]["batches"]
    assert sorted(b[0] for b in batches) == sorted(after) and all(len(b) == 1 for b in batches)


class FlatTokenizer:
    """A paired-dLLM tokenizer whose template makes every prompt the same length."""

    def __new__(cls):
        from tests.integration.test_bench_ar import DllmTokenizer

        class Flat(DllmTokenizer):
            def apply_chat_template(self, messages, **_kwargs):
                return "<u>" + messages[-1]["content"][:2] + "<a>"

        return Flat()


def test_changed_prompt_ids_at_batch_above_one_refused_before_load(tmp_path, monkeypatch):
    """Same cell id, other prompt lengths (a tokenizer or template change): other canonical
    batches. `plan --check-prompts` reports it and `run` refuses it before any model load."""
    from dllm_planners.bench.plan import plan
    from tests.integration.test_bench_ar import DLLM_KEY
    from tests.support.bench_fakes import BenchTokenizer

    spec = make(tmp_path, [gen([3])])
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs, loader=ARLoader(), limit=3)
    assert plan(spec, runs_dir=runs, check_prompts=True).problems == []
    monkeypatch.setattr(
        "dllm_planners.bench.plan.default_tokenizer_loader",
        lambda key, _entry: FlatTokenizer() if key == DLLM_KEY else BenchTokenizer(),
    )
    assert plan(spec, runs_dir=runs).problems == []  # recorded ids: no tokenizer, no change seen
    problems = plan(spec, runs_dir=runs, check_prompts=True).problems
    assert any("other batches" in p for p in problems)
    loader = ARLoader()
    with pytest.raises(BenchError, match="cannot resume"):
        run(spec, runs_dir=runs, loader=loader)
    assert loader.calls == []


def test_plan_notes_the_session_limit_at_batch_above_one(tmp_path):
    from dllm_planners.bench.plan import SESSION_LIMIT_NOTE, plan, plan_lines

    assert SESSION_LIMIT_NOTE in plan_lines(plan(make(tmp_path, [gen([3])], name="n1")))
    assert SESSION_LIMIT_NOTE not in plan_lines(plan(make(tmp_path, [gen([1])], name="n2")))


def test_session_limit_takes_whole_batches(tmp_path):
    spec = make(tmp_path, [gen([1, 3])])
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs, loader=ARLoader(), limit=4)
    b1, b3 = expand(spec)
    assert len(outputs(runs / b1.run_id)) == 4  # batch 1: the stratified subset, as the loop
    batches = read_manifest(runs / b3.run_id)["regime"]["engine"]["batches"]
    assert set(outputs(runs / b3.run_id)) == set(batches[0] + batches[1])  # ceil(4 / 3) = 2


def test_max_hours_stops_between_batches(tmp_path):
    spec = make(tmp_path, [gen([3])])
    ticks = iter(range(0, 10**6, 7200))
    report = run(
        spec,
        runs_dir=tmp_path / "runs",
        loader=ARLoader(),
        max_hours=1.0,
        clock=lambda: next(ticks),
    )
    (cell,) = expand(spec)
    assert report.stopped_by == "max_hours"
    assert len(outputs(tmp_path / "runs" / cell.run_id)) == 3  # exactly one batch


def test_out_of_memory_is_recorded_per_cell_and_the_run_goes_on(tmp_path, monkeypatch):
    real = execute.generate_batch

    def fake(model, prompts, **kwargs):
        if len(prompts) > 2:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (fake)")
        return real(model, prompts, **kwargs)

    monkeypatch.setattr(execute, "generate_batch", fake)
    spec = make(tmp_path, [gen([4, 1, 2])])
    runs = tmp_path / "runs"
    report = run(spec, runs_dir=runs, loader=ARLoader())
    b4, b1, b2 = expand(spec)
    assert report.oom == (b4.run_id,) and report.stopped_by == "done"
    oom = json.loads((runs / b4.run_id / OOM_NAME).read_text("utf-8"))
    assert oom["oom_at_batch_size"] == 4 and oom["batch_index"] == 0
    assert len(oom["batch_items"]) == 4
    assert not (runs / b4.run_id / "samples").exists() or not outputs(runs / b4.run_id)
    assert len(outputs(runs / b1.run_id)) == len(outputs(runs / b2.run_id)) == len(IDS)
    again = run(spec, runs_dir=runs, loader=ARLoader())  # skipped, not retried
    assert again.oom == (b4.run_id,) and again.decoded == 0


TOY_IDS = [f"toy-{i}" for i in range(5)]


def test_score_results_on_generate_cells(tmp_path, toy_task):
    from dllm_planners.scoring.lm_eval_replay import score_results, scoring_text

    spec = make(tmp_path, [gen([2])], ids=TOY_IDS)
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs, loader=ARLoader())
    (cell,) = expand(spec)
    manifest = read_manifest(runs / cell.run_id)
    pairs = [(read_result(runs / cell.run_id / "samples" / sid), manifest) for sid in TOY_IDS]
    rows = score_results(toy_task, pairs, key=lambda task, doc_id, doc: f"toy-{doc_id}")
    assert sorted(r.item_id for r in rows) == TOY_IDS
    by_id = {r.item_id: r for r in rows}
    for result, _ in pairs:
        assert by_id[result["sample_id"]].response == scoring_text(result, manifest)


@pytest.fixture(scope="module")
def toy_task(tmp_path_factory):
    pytest.importorskip("lm_eval")
    from tests.integration.test_score_lm_eval import DOCS, MGSM_FILTERS

    path = tmp_path_factory.mktemp("toy") / "toy.jsonl"
    path.write_text("".join(json.dumps(d) + "\n" for d in DOCS), encoding="utf-8")
    return {
        "task": "toy_mgsm_es_gen",
        "dataset_path": "json",
        "dataset_kwargs": {"data_files": {"test": str(path)}},
        "test_split": "test",
        "output_type": "generate_until",
        "doc_to_text": "Pregunta: {{question}}\nRespuesta paso a paso:",
        "doc_to_target": "{{answer_number|string}}",
        "target_delimiter": " ",
        "generation_kwargs": {"until": ["Pregunta:"], "do_sample": False},
        "filter_list": MGSM_FILTERS,
        "metric_list": [{"metric": "exact_match", "aggregation": "mean", "higher_is_better": True}],
    }


def fail_on_call(monkeypatch, n, error):
    real = execute.generate_batch
    calls = {"n": 0}

    def fake(model, prompts, **kwargs):
        calls["n"] += 1
        if calls["n"] == n:
            raise error
        return real(model, prompts, **kwargs)

    monkeypatch.setattr(execute, "generate_batch", fake)


def test_mid_cell_oom_is_marked_in_the_report(tmp_path, monkeypatch, capsys):
    """OOM on the second batch: the first batch's samples stay; oom.json, RunReport, report.json
    (cell `oom` and a provisional note) and the bench CLI all say so."""
    fail_on_call(monkeypatch, 2, torch.cuda.OutOfMemoryError("CUDA out of memory (fake)"))
    spec = make(tmp_path, [gen([3])])
    runs, results = tmp_path / "runs", tmp_path / "results"
    report = run(spec, runs_dir=runs, loader=ARLoader(), results_root=results)
    (cell,) = expand(spec)
    assert report.oom == (cell.run_id,)
    oom = json.loads((runs / cell.run_id / OOM_NAME).read_text("utf-8"))
    assert (oom["batch_index"], oom["kept_items"], oom["total_items"]) == (1, 3, len(IDS))
    data = json.loads((results / spec.name / "report.json").read_text("utf-8"))
    (rcell,) = data["cells"]
    assert rcell["done"] == 3 and rcell["scored"]
    assert rcell["oom"] == {"batch_size": 3, "batch_index": 1, "kept": 3, "total": len(IDS)}
    assert any(cell.run_id in n and "out of memory" in n for n in data["provisional"]["notes"])
    from dllm_planners.api.models import ReportCell

    ReportCell.model_validate(rcell)


def test_bench_cli_prints_oom(tmp_path, monkeypatch, capsys):
    import importlib.util
    from pathlib import Path

    from dllm_planners.bench.execute import RunReport

    spec_file = importlib.util.spec_from_file_location(
        "bench_cli", Path(__file__).resolve().parents[2] / "scripts" / "bench.py"
    )
    cli = importlib.util.module_from_spec(spec_file)
    spec_file.loader.exec_module(cli)
    monkeypatch.setattr(
        cli, "run", lambda *a, **k: RunReport(1, 1, "done", ("exp-x-ar-gen-b4-s0",))
    )
    spec = make(tmp_path, [gen([4])])
    cli.main(["run", str(spec.path), "--no-report"])
    assert "OUT OF MEMORY: exp-x-ar-gen-b4-s0" in capsys.readouterr().out


def test_runtime_error_oom_heuristic(tmp_path, monkeypatch):
    """A RuntimeError naming a CUDA allocation failure (cuBLAS) counts as OOM; another
    RuntimeError still aborts the run."""
    from dllm_planners.bench.execute import is_cuda_oom

    assert is_cuda_oom(
        RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate")
    )
    assert is_cuda_oom(torch.cuda.OutOfMemoryError("x"))
    assert not is_cuda_oom(RuntimeError("shape mismatch"))
    assert not is_cuda_oom(ValueError("CUDA out of memory"))
    fail_on_call(monkeypatch, 1, RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED (fake)"))
    spec = make(tmp_path, [gen([2])])
    report = run(spec, runs_dir=tmp_path / "runs", loader=ARLoader())
    assert len(report.oom) == 1
    fail_on_call(monkeypatch, 1, RuntimeError("shape mismatch (fake)"))
    other = make(tmp_path, [gen([3])], name="h")
    with pytest.raises(RuntimeError, match="shape mismatch"):
        run(other, runs_dir=tmp_path / "runs2", loader=ARLoader())
