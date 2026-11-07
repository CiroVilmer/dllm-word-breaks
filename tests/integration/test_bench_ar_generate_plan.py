"""`plan` for engine hf-generate and derived AR cells: estimates pool only within the same engine
and batch size, derived cells cost 0 h, and an OOM cell is marked."""

import json

from dllm_planners.bench.execute import run
from dllm_planners.bench.plan import cell_setting_key, plan, plan_lines
from dllm_planners.bench.spec import expand
from tests.integration.test_bench_ar import AR, ARLoader
from tests.integration.test_bench_ar import tokenizer_loads as tokenizer_loads  # noqa: F401
from tests.integration.test_bench_ar_generate import gen, make


def test_setting_keys_differ_by_engine_and_batch(tmp_path):
    spec = make(tmp_path, [AR, gen([1, 3])])
    keys = [cell_setting_key(c) for c in expand(spec)]
    assert None not in keys and len(set(keys)) == 3


def test_estimates_pool_within_engine_and_batch_only(tmp_path):
    runs = tmp_path / "runs"
    first = make(tmp_path, [gen([3])], name="m1")
    run(first, runs_dir=runs, loader=ARLoader())
    later = make(tmp_path, [AR, gen([1, 3])], name="m2")
    by_run = {c.cell.slug: c for c in plan(later, runs_dir=runs).cells}
    assert by_run["ar-gen-b3"].estimate_source == "measured"
    assert by_run["ar-gen-b3"].s_per_sample is not None
    assert by_run["ar-gen-b1"].estimate_source == "unmeasured"
    assert by_run["ar"].estimate_source == "unmeasured"


def test_oom_cell_is_marked(tmp_path):
    spec = make(tmp_path, [gen([4])])
    (cell,) = expand(spec)
    run_dir = tmp_path / "runs" / cell.run_id
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(
        json.dumps({"experiment": {"cell_id": cell.cell_id}}), "utf-8"
    )
    (run_dir / "oom.json").write_text("{}", "utf-8")
    lines = plan_lines(plan(spec, runs_dir=tmp_path / "runs"))
    assert any(cell.run_id in line and "OOM" in line for line in lines)
