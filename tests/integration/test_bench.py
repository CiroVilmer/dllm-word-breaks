"""Bench: experiment spec -> grid cells -> plan -> resumable run, with the fake adapter injected
through the loader hook. No model, no GPU."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest
import yaml

from dllm_planners.api.paths import RUN_ID_PATTERN
from dllm_planners.bench.execute import BenchError, run, sample_seed
from dllm_planners.bench.plan import done_ids, plan, status_lines
from dllm_planners.bench.spec import SpecError, expand, load_spec
from dllm_planners.trace.io import read_manifest, read_result, read_steps
from dllm_planners.trace.schema import Manifest, SampleResult
from tests.support.bench_fakes import BenchTokenizer, CountingLoader, write_dataset

ROOT = Path(__file__).resolve().parents[2]
IDS = ["it-a", "it-b", "it-c"]


@pytest.fixture(autouse=True)
def tokenizer_loads(monkeypatch):
    """The prompt-length check loads only a tokenizer; here a fake one, never the network."""
    calls = []

    def fake(model_key, _entry):
        calls.append(model_key)
        return BenchTokenizer()

    monkeypatch.setattr("dllm_planners.bench.plan.default_tokenizer_loader", fake)
    return calls


def make_spec(tmp_path, cells, *, max_new=64, seeds=(0,), ids=IDS, name="t", dataset=None):
    if dataset is None:
        dataset = tmp_path / "data.jsonl"
        if not dataset.exists():
            write_dataset(dataset, ids)
    path = tmp_path / f"{name}.yaml"
    body = {
        "name": name,
        "dataset": str(dataset),
        "max_new_tokens": max_new,
        "seeds": list(seeds),
        "cells": cells,
    }
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return load_spec(path)


QWEN = {
    "model": "qwen3-0.6b-mdlm",
    "block_size": 32,
    "rate": {"kind": "steps_fraction", "values": [1, 2]},
}
V2 = {"model": "fast-dllm-v2-1.5b", "rate": {"kind": "threshold", "tau": [1.0, 0.7]}}


def outputs(runs_dir):
    """{run_id: {sample_id: (output_ids, [(chosen, tok) per step])}} of every finished sample."""
    out = {}
    for run_dir in sorted(p for p in Path(runs_dir).iterdir() if p.is_dir()):
        samples = {}
        for sdir in sorted((run_dir / "samples").iterdir()):
            result = read_result(sdir)
            steps = [(s["chosen"], s["tok"]) for s in read_steps(sdir)]
            samples[sdir.name] = (result["output_ids"], steps)
        out[run_dir.name] = samples
    return out


def test_plan_rejects_invalid_cells_before_loading(tmp_path):
    cells = [
        {
            "model": "llada-8b-instruct",
            "block_size": 32,
            "rate": {"kind": "steps_fraction", "values": [1]},
        },
        {"model": "fast-dllm-v2-1.5b", "rate": {"kind": "threshold", "tau": [0.9]}},
    ]
    spec = make_spec(tmp_path, cells, max_new=48, name="bad1")
    problems = plan(spec, runs_dir=tmp_path / "runs").problems
    assert any("llada" in p and "multiple of --block-size" in p for p in problems)
    assert any("fast-dllm-v2-1.5b" in p and "multiple of 32" in p for p in problems)

    dream = {"model": "dream-7b-instruct", "rate": {"kind": "steps_fraction", "values": [1]}}
    spec2 = make_spec(tmp_path, [dream], max_new=4096, name="bad2")
    assert any(
        "dream" in p and "2048" in p for p in plan(spec2, runs_dir=tmp_path / "runs").problems
    )

    # LLaDA needs steps to split evenly over its blocks: 256 / 64 = 4 steps over 8 blocks
    llada = {
        "model": "llada-8b-instruct",
        "block_size": 32,
        "rate": {"kind": "steps_fraction", "values": [64]},
    }
    spec3 = make_spec(tmp_path, [llada], max_new=256, name="bad3")
    assert any(
        "llada" in p and "multiple of the number of blocks" in p
        for p in plan(spec3, runs_dir=tmp_path / "runs").problems
    )

    loader = CountingLoader()
    for bad in (spec, spec2, spec3):
        with pytest.raises(BenchError):
            run(bad, runs_dir=tmp_path / "runs", loader=loader)
    assert loader.calls == []
    assert not (tmp_path / "runs").exists()


def test_dream_prompt_over_its_context_fails_before_any_model_loads(tmp_path, tokenizer_loads):
    dataset = tmp_path / "long.jsonl"
    write_dataset(dataset, ["long"], text="x" * 2000)
    dream = {"model": "dream-7b-instruct", "rate": {"kind": "steps_fraction", "values": [1]}}
    # a valid group first: it must not run either
    spec = make_spec(tmp_path, [V2, dream], max_new=64, dataset=dataset)
    assert plan(spec, runs_dir=tmp_path / "runs").problems == []  # needs the tokenizer
    checked = plan(spec, runs_dir=tmp_path / "runs", check_prompts=True).problems
    assert len(checked) == 1 and "long" in checked[0] and "context" in checked[0]
    loader = CountingLoader()
    with pytest.raises(BenchError, match="context"):
        run(spec, runs_dir=tmp_path / "runs", loader=loader)
    assert loader.calls == []
    assert tokenizer_loads == ["dream-7b-instruct", "dream-7b-instruct"]  # tokenizer only
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    "sampling, match",
    [
        ({"alg": "origin"}, "--alg must be one of"),
        ({"alg": "entropyy"}, "--alg must be one of"),
        ({"temperature": "0.1"}, "--temperature must be a finite number"),
        ({"top_p": "0.9"}, "--top-p must be a finite number"),
        ({"temperature": True}, "--temperature must be a finite number"),
    ],
)
def test_bad_dream_sampling_is_a_plan_problem(tmp_path, sampling, match):
    dream = {
        "model": "dream-7b-instruct",
        "rate": {"kind": "steps_fraction", "values": [1]},
        "sampling": sampling,
    }
    spec = make_spec(tmp_path, [dream])
    problems = plan(spec, runs_dir=tmp_path / "runs").problems
    assert any(match in p for p in problems), problems
    loader = CountingLoader()
    with pytest.raises(BenchError):
        run(spec, runs_dir=tmp_path / "runs", loader=loader)
    assert loader.calls == []


def test_unknown_dtype_is_a_plan_problem(tmp_path):
    spec = make_spec(tmp_path, [V2])
    bad = yaml.safe_load(spec.path.read_text(encoding="utf-8"))
    spec.path.write_text(yaml.safe_dump({**bad, "dtype": "bf61"}), encoding="utf-8")
    problems = plan(load_spec(spec.path), runs_dir=tmp_path / "runs").problems
    assert any("dtype must be auto or one of fp16, bf16" in p for p in problems)
    for good in ("auto", "fp16", "bf16"):
        spec.path.write_text(yaml.safe_dump({**bad, "dtype": good}), encoding="utf-8")
        assert plan(load_spec(spec.path), runs_dir=tmp_path / "runs").problems == []


def test_resume_after_crash_matches_clean_run(tmp_path):
    spec = make_spec(tmp_path, [QWEN])
    run(spec, runs_dir=tmp_path / "clean", loader=CountingLoader())

    crashed = tmp_path / "crashed"
    # 64 + 40 forwards: the first cell's first sample (steps 64) plus part of the second.
    with pytest.raises(RuntimeError, match="simulated crash"):
        run(spec, runs_dir=crashed, loader=CountingLoader(crash_after=104))
    first = crashed / expand(spec)[0].run_id
    assert sorted(p.name for p in (first / "samples").iterdir()) == ["it-a"]
    (first / "samples" / "it-b.tmp").mkdir()  # a write interrupted before its rename
    (first / "samples" / "it-c").mkdir()  # a sample dir without result.json

    loader = CountingLoader()
    report = run(spec, runs_dir=crashed, loader=loader)
    assert report.decoded == 2 * len(IDS) - 1
    assert outputs(crashed) == outputs(tmp_path / "clean")


def test_one_load_per_model_group(tmp_path):
    dream = {"model": "dream-7b-instruct", "rate": {"kind": "steps_fraction", "values": [1, 2]}}
    greedy = {
        **dream,
        "tag": "greedy",
        "sampling": {"alg": "maskgit_plus", "temperature": 0.0},
        "limit": 1,
    }
    spec = make_spec(tmp_path, [QWEN, V2, dream, greedy], ids=IDS[:2])
    loader = CountingLoader()
    report = run(spec, runs_dir=tmp_path / "runs", loader=loader)
    assert loader.calls == [
        "qwen3-0.6b-mdlm",
        "fast-dllm-v2-1.5b",
        "dream-7b-instruct",
        "dream-7b-instruct",
    ]
    assert report.loads == 4
    assert report.decoded == 2 * 2 + 2 * 2 + 2 * 2 + 2 * 1
    # all done: nothing to load
    again = CountingLoader()
    assert run(spec, runs_dir=tmp_path / "runs", loader=again).decoded == 0
    assert again.calls == []


def test_seed_per_item_order_independent(tmp_path):
    dream = {"model": "dream-7b-instruct", "rate": {"kind": "steps_fraction", "values": [4]}}
    fwd, rev = tmp_path / "fwd.jsonl", tmp_path / "rev.jsonl"
    write_dataset(fwd, IDS)
    write_dataset(rev, list(reversed(IDS)))
    spec_f = make_spec(tmp_path, [dream], dataset=fwd, name="f")
    spec_r = make_spec(tmp_path, [dream], dataset=rev, name="f")
    assert expand(spec_f)[0].cell_id == expand(spec_r)[0].cell_id  # same canonical dataset

    run(spec_f, runs_dir=tmp_path / "a", loader=CountingLoader())
    # the reversed file decoded in a fresh process state, after an unrelated RNG draw
    import torch

    torch.rand(5)
    run(spec_r, runs_dir=tmp_path / "b", loader=CountingLoader())
    a, b = outputs(tmp_path / "a"), outputs(tmp_path / "b")
    assert a == b
    per_item = next(iter(a.values()))
    assert len({tuple(v[0]) for v in per_item.values()}) == len(IDS)  # seeds differ per item

    # an item decoded first in another dataset matches the same item decoded third here
    only_c = tmp_path / "only_c.jsonl"
    write_dataset(only_c, ["it-c"])
    run(
        make_spec(tmp_path, [dream], dataset=only_c, name="f"),
        runs_dir=tmp_path / "c",
        loader=CountingLoader(),
    )
    assert next(iter(outputs(tmp_path / "c").values()))["it-c"] == per_item["it-c"]

    # sha256, not Python's salted hash: stable across processes
    assert sample_seed(0, "it-a") == int.from_bytes(hashlib.sha256(b"0:it-a").digest()[:4], "big")
    assert len({sample_seed(s, i) for s in (0, 1) for i in IDS}) == 2 * len(IDS)


def test_limit_and_max_hours_stop_cleanly(tmp_path):
    spec = make_spec(tmp_path, [QWEN])
    runs = tmp_path / "runs"
    first = run(spec, runs_dir=runs, loader=CountingLoader(), limit=1)
    assert first.decoded == 2 and first.stopped_by == "done"
    for cell in expand(spec):
        assert [p.name for p in (runs / cell.run_id / "samples").iterdir()] == ["it-a"]

    ticks = iter(range(0, 10_000, 3600))  # every clock read advances one hour
    second = run(
        spec, runs_dir=runs, loader=CountingLoader(), max_hours=0.5, clock=lambda: next(ticks)
    )
    assert second.decoded == 1 and second.stopped_by == "max_hours"
    leftovers = [p for p in runs.rglob("*.tmp")]
    assert leftovers == []

    p = plan(spec, runs_dir=runs)
    assert p.remaining == 2 * len(IDS) - 3
    rest = run(spec, runs_dir=runs, loader=CountingLoader())
    assert rest.decoded == 2 * len(IDS) - 3
    assert plan(spec, runs_dir=runs).remaining == 0


def tagged_dataset(tmp_path):
    """24 items in id order: topic t0 for ids 00-02, t1 for 03-05, ... t7 for 21-23."""
    ids = [f"it-{i:02d}" for i in range(24)]
    path = tmp_path / "tagged.jsonl"
    write_dataset(path, ids, tags={item: [f"t{i // 3}"] for i, item in enumerate(ids)})
    return path, ids


def test_limit_selects_a_tag_stratified_subset(tmp_path):
    path, ids = tagged_dataset(tmp_path)
    cell = {**QWEN, "limit": 10}
    spec = make_spec(tmp_path, [cell], dataset=path)
    p = plan(spec, runs_dir=tmp_path / "runs")
    chosen = [i.id for i in p.cells[0].items]
    # round-robin over the tags in sorted order: the first item of each of the 8 topics, then the
    # second item of t0 and t1; returned in id order
    expected = [ids[3 * t] for t in range(8)] + [ids[1], ids[4]]
    assert chosen == sorted(expected)
    assert {spec_item.tags[0] for spec_item in spec.items if spec_item.id in chosen} == {
        f"t{t}" for t in range(8)
    }
    assert p.cells[0].total == 10
    # deterministic, and a larger limit extends the smaller selection (resuming is safe)
    again = plan(spec, runs_dir=tmp_path / "runs2")
    assert [i.id for i in again.cells[0].items] == chosen
    bigger = plan(
        make_spec(tmp_path, [{**QWEN, "limit": 12}], dataset=path, name="t2"),
        runs_dir=tmp_path / "runs",
    )
    assert set(chosen) <= {i.id for i in bigger.cells[0].items}


def test_session_limit_is_stratified_and_cell_limit_governs_what_runs(tmp_path):
    path, ids = tagged_dataset(tmp_path)
    spec = make_spec(tmp_path, [QWEN], dataset=path)
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs, loader=CountingLoader(), limit=8)
    done = sorted(p.name for p in (runs / expand(spec)[0].run_id / "samples").iterdir())
    assert done == [ids[3 * t] for t in range(8)]  # one per topic, not the first 8 ids


def test_untagged_items_form_one_group_and_limit_keeps_id_order(tmp_path):
    spec = make_spec(tmp_path, [{**QWEN, "limit": 2}], ids=["it-c", "it-a", "it-b"])
    assert [i.id for i in plan(spec, runs_dir=tmp_path / "runs").cells[0].items] == [
        "it-a",
        "it-b",
    ]


def test_in_flight_tmp_sample_dirs_are_not_done(tmp_path):
    spec = make_spec(tmp_path, [QWEN])
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs, loader=CountingLoader(), limit=1)
    run_dir = runs / expand(spec)[0].run_id
    shutil.copytree(run_dir / "samples" / "it-a", run_dir / "samples" / "it-c.tmp")
    assert done_ids(run_dir) == {"it-a"}
    assert plan(spec, runs_dir=runs).cells[0].done == 1


def test_each_sample_records_its_own_seed(tmp_path):
    spec = make_spec(tmp_path, [QWEN, V2], seeds=(0, 7))
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs, loader=CountingLoader(), limit=2)
    for cell in expand(spec):
        manifest = read_manifest(runs / cell.run_id)
        assert manifest["sampling"]["seed"] == cell.seed  # the cell seed
        for item in ("it-a", "it-b"):
            result = read_result(runs / cell.run_id / "samples" / item)
            SampleResult.model_validate(result)
            assert result["seed"] == sample_seed(cell.seed, item) != cell.seed


def test_a_resume_with_another_setup_is_refused_unless_allowed(tmp_path, monkeypatch):
    spec = make_spec(tmp_path, [V2])
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs, loader=CountingLoader(), limit=1)
    cell = expand(spec)[0]
    assert len(read_manifest(runs / cell.run_id)["sessions"]) == 1

    from dllm_planners.trace import manifest as manifest_module

    real = manifest_module.git_info()
    monkeypatch.setattr(
        manifest_module,
        "git_info",
        lambda *a, **k: {**real, "sha": "e" * 40},
    )
    before = (runs / cell.run_id / "manifest.json").read_text(encoding="utf-8")
    with pytest.raises(BenchError, match="--allow-provenance-change"):
        run(spec, runs_dir=runs, loader=CountingLoader())
    assert (runs / cell.run_id / "manifest.json").read_text(encoding="utf-8") == before
    assert sorted(p.name for p in (runs / cell.run_id / "samples").iterdir()) == ["it-a"]

    report = run(spec, runs_dir=runs, loader=CountingLoader(), allow_provenance_change=True)
    assert report.decoded == 2 * len(IDS) - 2  # two cells, one sample each already done
    sessions = read_manifest(runs / cell.run_id)["sessions"]
    assert [s["git_sha"] for s in sessions] == [real["sha"], "e" * 40]
    Manifest.model_validate(read_manifest(runs / cell.run_id))


def test_cell_id_changes_with_dataset_and_config(tmp_path):
    base = expand(make_spec(tmp_path, [V2]))[0].cell_id
    other_cfg = expand(make_spec(tmp_path, [V2], max_new=96, name="o"))[0].cell_id
    other_seed = expand(make_spec(tmp_path, [V2], seeds=(1,), name="s"))[0].cell_id
    ds = tmp_path / "other.jsonl"
    write_dataset(ds, ["it-z"])
    other_data = expand(make_spec(tmp_path, [V2], dataset=ds, name="d"))[0].cell_id
    assert len({base, other_cfg, other_seed, other_data}) == 4
    assert len(base) == 12 and int(base, 16) >= 0


def test_existing_run_of_another_cell_is_a_plan_problem(tmp_path):
    spec = make_spec(tmp_path, [V2])
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs, loader=CountingLoader(), limit=1)
    write_dataset(tmp_path / "data.jsonl", ["it-x", "it-y"])  # same run ids, new dataset
    changed = make_spec(tmp_path, [V2])
    problems = plan(changed, runs_dir=runs).problems
    assert problems and all("another cell" in p for p in problems)
    loader = CountingLoader()
    with pytest.raises(BenchError):
        run(changed, runs_dir=runs, loader=loader)
    assert loader.calls == []


def test_cells_write_valid_bench_manifests(tmp_path):
    spec = make_spec(tmp_path, [QWEN, V2])
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs, loader=CountingLoader(), limit=1)
    for cell in expand(spec):
        assert RUN_ID_PATTERN.fullmatch(cell.run_id)
        manifest = read_manifest(runs / cell.run_id)
        Manifest.model_validate(manifest)
        assert manifest["run_id"] == cell.run_id
        assert manifest["experiment"]["cell_id"] == cell.cell_id
        assert manifest["experiment"]["spec_sha"] == spec.spec_sha
        assert manifest["dataset"]["n"] == len(IDS) and len(manifest["dataset"]["prompt_ids"]) == 3
        assert manifest["dataset"]["sha256"] == spec.dataset_sha
        assert manifest["sampling"]["seed"] == cell.seed
    assert [c.run_id for c in expand(spec)] == [
        "t-qwen3-0.6b-mdlm-steps64-s0",
        "t-qwen3-0.6b-mdlm-steps32-s0",
        "t-fast-dllm-v2-1.5b-tau1.0-s0",
        "t-fast-dllm-v2-1.5b-tau0.7-s0",
    ]


def test_status_lists_done_and_total_per_cell(tmp_path):
    spec = make_spec(tmp_path, [V2])
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs, loader=CountingLoader(), limit=2)
    lines = status_lines(plan(spec, runs_dir=runs))
    assert any("2/3" in line and "t-fast-dllm-v2-1.5b-tau1.0-s0" in line for line in lines)


@pytest.mark.parametrize(
    "cell, match",
    [
        ({**V2, "tua": 0.9}, "unknown"),
        ({"model": "qwen3-0.6b-mdlm", "rate": {"kind": "steps_fraction", "values": [3]}}, "divide"),
        ({"model": "qwen3-0.6b-mdlm", "rate": {"kind": "speed", "values": [1]}}, "kind"),
    ],
)
def test_spec_rejects_bad_cells(tmp_path, cell, match):
    with pytest.raises(SpecError, match=match):
        make_spec(tmp_path, [cell])


@pytest.mark.parametrize(
    "name", ["../x", "a/b", "a\b", "..", ".hidden", "name.", "a..b", "", "x y", "C:evil", 3]
)
def test_spec_name_must_be_run_id_safe(tmp_path, name):
    spec = make_spec(tmp_path, [V2])  # a valid spec file to copy
    body = yaml.safe_load(spec.path.read_text(encoding="utf-8"))
    path = tmp_path / "bad-name.yaml"
    path.write_text(yaml.safe_dump({**body, "name": name}), encoding="utf-8")
    with pytest.raises(SpecError, match="name"):
        load_spec(path)


def test_spec_name_accepts_the_shipped_names(tmp_path):
    for name in ("h001-smoke", "h001-pilot", "exp_1.2"):
        assert make_spec(tmp_path, [V2], name=name).name == name


def test_items_with_a_system_prompt_are_a_plan_problem(tmp_path):
    dataset = tmp_path / "sys.jsonl"
    write_dataset(dataset, ["it-a"])
    obj = json.loads(dataset.read_text(encoding="utf-8"))
    dataset.write_text(json.dumps({**obj, "system": "Eres útil."}) + "\n", encoding="utf-8")
    spec = make_spec(tmp_path, [V2], dataset=dataset)
    assert any("system" in p for p in plan(spec, runs_dir=tmp_path / "runs").problems)


@pytest.mark.parametrize("name, n_cells, n_loads", [("h001-smoke", 6, 2), ("h001-pilot", 21, 6)])
def test_shipped_experiments_plan_without_problems(tmp_path, name, n_cells, n_loads):
    spec = load_spec(ROOT / "configs" / "experiments" / f"{name}.yaml")
    p = plan(spec, runs_dir=tmp_path)
    assert p.problems == []
    assert len(p.cells) == n_cells
    assert len({c.group_key for c in p.cells}) == n_loads
    assert p.hours > 0
    assert all(RUN_ID_PATTERN.fullmatch(c.run_id) for c in p.cells)


def test_estimate_prefers_measured_wall_time(tmp_path):
    spec = make_spec(tmp_path, [V2])
    runs = tmp_path / "runs"
    before = plan(spec, runs_dir=runs).cells[0].s_per_sample
    run(spec, runs_dir=runs, loader=CountingLoader(), limit=1)
    after = plan(spec, runs_dir=runs).cells[0]
    assert after.s_per_sample != before and after.s_per_sample < 5  # the fake is fast
    assert after.estimate_source == "measured"
    shutil.rmtree(runs)


def test_estimates_pool_runs_of_other_specs_with_the_same_setting(tmp_path):
    runs = tmp_path / "runs"
    smoke = make_spec(tmp_path, [V2], name="smoke")
    run(smoke, runs_dir=runs, loader=CountingLoader(), limit=1)
    times = [
        read_result(runs / c.run_id / "samples" / "it-a")["totals"]["wall_s"] for c in expand(smoke)
    ]
    ds = tmp_path / "pilot.jsonl"
    write_dataset(ds, ["it-x", "it-y"])  # another dataset: other cells, same settings
    other_v2 = {"model": "fast-dllm-v2-1.5b", "rate": {"kind": "threshold", "tau": [1.0, 0.5]}}
    pilot = plan(make_spec(tmp_path, [other_v2], dataset=ds, name="pilot"), runs_dir=runs)
    same, new = pilot.cells
    assert same.estimate_source == "measured" and same.s_per_sample == times[0]
    assert new.estimate_source == "fallback"  # tau 0.5 never ran


def load_bench_cli():
    import importlib.util

    script = ROOT / "scripts" / "bench.py"
    module_spec = importlib.util.spec_from_file_location("bench_cli", script)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def test_cli_plan_and_status(tmp_path, capsys):
    cli = load_bench_cli()
    smoke = str(ROOT / "configs" / "experiments" / "h001-smoke.yaml")
    assert cli.main(["plan", smoke, "--runs-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "no problems" in out and "h001-smoke-qwen3-0.6b-mdlm-steps256-s0" in out
    assert cli.main(["status", smoke, "--runs-dir", str(tmp_path)]) == 0
    assert "0/10" in capsys.readouterr().out
    assert cli.main(["plan", smoke, "--runs-dir", str(tmp_path), "--check-prompts"]) == 0
    assert "no problems" in capsys.readouterr().out
    bad = make_spec(tmp_path, [V2], max_new=48, name="bad")
    assert cli.main(["plan", str(bad.path), "--runs-dir", str(tmp_path)]) == 1
    assert "multiple of 32" in capsys.readouterr().out


def test_cli_run_takes_the_provenance_flag():
    cli = load_bench_cli()
    parser = cli.build_parser()
    smoke = str(ROOT / "configs" / "experiments" / "h001-smoke.yaml")
    assert parser.parse_args(["run", smoke]).allow_provenance_change is False
    assert parser.parse_args(["run", smoke, "--allow-provenance-change"]).allow_provenance_change


def test_only_cell_runs_whole_selected_cells_and_keeps_the_frozen_ids(tmp_path):
    spec = make_spec(tmp_path, [QWEN, V2])
    cells = expand(spec)
    assert len(cells) == 4
    pick = [cells[1], cells[3]]  # one cell of each model, not a prefix
    loader = CountingLoader()
    report = run(
        spec, runs_dir=tmp_path / "runs", only_cells=[c.cell_id for c in pick], loader=loader
    )
    assert report.decoded == 2 * len(IDS) and report.loads == 2
    assert sorted(p.name for p in (tmp_path / "runs").iterdir()) == sorted(c.run_id for c in pick)
    # the run ids and cell ids are the full spec's: a later run of the rest continues the same cells
    assert [c.cell_id for c in expand(spec)] == [c.cell_id for c in cells]
    for c in pick:
        assert read_manifest(tmp_path / "runs" / c.run_id)["experiment"]["cell_id"] == c.cell_id
        assert len(done_ids(tmp_path / "runs" / c.run_id)) == len(IDS)
    rest = run(spec, runs_dir=tmp_path / "runs", loader=CountingLoader())
    assert rest.decoded == 2 * len(IDS)  # only the two cells not run before
    # repeating the same selection decodes nothing
    again = run(
        spec,
        runs_dir=tmp_path / "runs",
        only_cells=[c.cell_id for c in pick],
        loader=CountingLoader(),
    )
    assert again.decoded == 0


def test_only_cell_refuses_an_unknown_id_before_any_load(tmp_path):
    spec = make_spec(tmp_path, [QWEN])
    loader = CountingLoader()
    good = expand(spec)[0].cell_id
    with pytest.raises(BenchError, match="unknown cell id"):
        run(spec, runs_dir=tmp_path / "runs", only_cells=[good, "deadbeef0000"], loader=loader)
    assert loader.calls == [] and not (tmp_path / "runs").exists()
    # a known id that the other filter excludes is refused too
    with pytest.raises(BenchError, match="no cell"):
        run(
            spec,
            runs_dir=tmp_path / "runs",
            only_model="fast-dllm-v2-1.5b",
            only_cells=[good],
            loader=loader,
        )


def test_cli_run_takes_a_repeatable_only_cell_flag():
    cli = load_bench_cli()
    parser = cli.build_parser()
    smoke = str(ROOT / "configs" / "experiments" / "h001-smoke.yaml")
    assert parser.parse_args(["run", smoke]).only_cell is None
    args = parser.parse_args(["run", smoke, "--only-cell", "aaa", "--only-cell", "bbb"])
    assert args.only_cell == ["aaa", "bbb"]
