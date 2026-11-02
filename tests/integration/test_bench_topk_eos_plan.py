"""Rate kind `topk` and `eos_suppress` through `plan`, `scripts/bench.py plan` and a fake run.
Per-model validity comes from `validate_config` and the profiles. No model, no GPU."""

import pytest

from dllm_planners.bench.execute import run
from dllm_planners.bench.plan import plan
from dllm_planners.bench.spec import expand
from dllm_planners.trace.io import read_manifest
from tests.integration.test_bench import load_bench_cli, make_spec
from tests.support.bench_fakes import CountingLoader

LLADA = "llada-8b-instruct"
V2 = "fast-dllm-v2-1.5b"
DREAM = "dream-7b-instruct"


def topk(model, k=(2, 4), **extra):
    return {"model": model, "rate": {"kind": "topk", "k": list(k)}, **extra}


@pytest.mark.parametrize("model", [V2, "fast-dllm-v2-7b", "qwen3-0.6b-mdlm", LLADA])
def test_topk_plans_cleanly_where_the_profile_allows_k(tmp_path, model):
    p = plan(make_spec(tmp_path, [topk(model, k=(1, 2, 4, 8))]), runs_dir=tmp_path / "runs")
    assert p.problems == []
    assert all(c.estimate_source == "fallback" for c in p.cells)


def test_topk_on_dream_is_a_plan_problem(tmp_path):
    problems = plan(make_spec(tmp_path, [topk(DREAM)]), runs_dir=tmp_path / "runs").problems
    assert problems and all("Dream needs --planner topk --steps N" in p for p in problems)


def test_topk_on_an_ar_model_is_a_plan_problem(tmp_path):
    cell = topk("qwen3-0.6b-ar", k=(1,), pairs_with="qwen3-0.6b-mdlm")
    cell.pop("pairs_with")  # pairs_with only parses with rate kind autoregressive
    problems = plan(make_spec(tmp_path, [cell]), runs_dir=tmp_path / "runs").problems
    assert any("rate kind 'topk' does not fit" in p for p in problems)


@pytest.mark.parametrize("model", [V2, DREAM, "qwen3-0.6b-mdlm"])
@pytest.mark.parametrize("value", [True, False])
def test_eos_suppress_on_a_model_without_it_is_a_plan_problem(tmp_path, model, value):
    rate = (
        {"kind": "steps_fraction", "values": [1]}
        if model != V2
        else {"kind": "threshold", "tau": [0.9]}
    )
    cell = {"model": model, "rate": rate, "eos_suppress": value}
    problems = plan(make_spec(tmp_path, [cell]), runs_dir=tmp_path / "runs").problems
    assert any("eos_suppress does not apply to " + model in p for p in problems)


def test_eos_suppress_on_an_ar_model_is_a_plan_problem(tmp_path):
    cell = {
        "model": "qwen3-0.6b-ar",
        "pairs_with": "qwen3-0.6b-mdlm",
        "rate": {"kind": "autoregressive"},
        "eos_suppress": True,
    }
    problems = plan(make_spec(tmp_path, [cell]), runs_dir=tmp_path / "runs").problems
    assert any("eos_suppress does not apply to qwen3-0.6b-ar" in p for p in problems)


def test_llada_groups_differing_only_in_eos_suppress_plan_as_two_loads(tmp_path):
    spec = make_spec(tmp_path, [topk(LLADA, k=(2,)), topk(LLADA, k=(2,), eos_suppress=False)])
    p = plan(spec, runs_dir=tmp_path / "runs")
    assert p.problems == []
    assert len({c.run_id for c in p.cells}) == 2
    assert len({c.group_key for c in p.cells}) == 2  # the loader builds the adapter differently


def test_a_tag_that_mimics_the_marker_is_caught_as_a_run_id_clash(tmp_path):
    spec = make_spec(
        tmp_path, [topk(LLADA, k=(2,), tag="noeos"), topk(LLADA, k=(2,), eos_suppress=False)]
    )
    problems = plan(spec, runs_dir=tmp_path / "runs").problems
    assert any("2 cells share this run id" in p for p in problems)


def test_cli_plan_shows_the_effective_eos_setting_on_llada_rows_only(tmp_path, capsys):
    spec = make_spec(
        tmp_path,
        [
            topk(LLADA, k=(2,)),
            topk(LLADA, k=(4,), eos_suppress=True),
            topk(LLADA, k=(4,), eos_suppress=False),
            topk(V2, k=(4,)),
        ],
    )
    cli = load_bench_cli()
    assert cli.main(["plan", str(spec.path), "--runs-dir", str(tmp_path / "runs")]) == 0
    lines = capsys.readouterr().out.splitlines()

    def row(run_id):
        return next(line for line in lines if run_id in line.split())

    assert row(f"t-{LLADA}-k2-s0").endswith("eos_suppress=on (default)")
    assert row(f"t-{LLADA}-k4-s0").endswith("eos_suppress=on")
    assert row(f"t-{LLADA}-k4-noeos-s0").endswith("eos_suppress=off")
    assert "eos_suppress" not in row(f"t-{V2}-k4-s0")
    assert "no problems" in lines


def test_cli_plan_rejects_topk_on_dream_with_exit_1(tmp_path, capsys):
    spec = make_spec(tmp_path, [topk(DREAM, k=(2,))])
    cli = load_bench_cli()
    assert cli.main(["plan", str(spec.path), "--runs-dir", str(tmp_path / "runs")]) == 1
    assert "Dream needs --planner topk --steps N" in capsys.readouterr().out


def test_topk_cell_runs_with_plain_top_k(tmp_path):
    spec = make_spec(tmp_path, [topk(V2, k=(4,))])
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs, loader=CountingLoader(), limit=1)
    (cell,) = expand(spec)
    manifest = read_manifest(runs / cell.run_id)
    assert manifest["planner"]["count"]["rule"] == "top-k"
    assert manifest["planner"]["count"]["params"] == {"k": 4}
    assert manifest["experiment"]["cell_id"] == cell.cell_id
