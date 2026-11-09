"""Checkpoint-0 pilot specs (configs/experiments/cp0-pilot-*.yaml): the values of the launch spec
pinned verbatim (batch 16, caps 512 / 128 / 1280, 50 pairs per language, k 1 and 4, tau 0.9).

The FLORES+ spec reads a gated dataset that is built only where HF_TOKEN is set; its test skips
when the file is absent. Cell ids are [measured] from `bench.py plan` (2026-11-08)."""

from collections import Counter

import pytest

from dllm_planners.bench.spec import expand, load_spec, resolve_path

SPECS = {
    "cp0-pilot-mgsm": ("mgsm-cot-0shot-v1-pilot", 512),
    "cp0-pilot-flores": ("flores-plus-devtest-v1-pilot", 128),
    "cp0-pilot-ifeval": ("ifeval-v1-pilot", 1280),
}
CELL_IDS = {
    "cp0-pilot-mgsm": ["0ad5fbc88e90", "b684d0a1b2bd", "9b8decbf22b3"],
    "cp0-pilot-ifeval": ["ef21aab82be1", "e9d8743a574d", "81b584e2e972"],
}


def _load(name):
    path = resolve_path(f"configs/experiments/{name}.yaml")
    try:
        return load_spec(path)
    except FileNotFoundError:
        if name == "cp0-pilot-flores":
            pytest.skip("gated FLORES+ pilot file not built (needs HF_TOKEN)")
        raise


@pytest.mark.parametrize("name", SPECS)
def test_cp0_pilot_spec(name):
    dataset, cap = SPECS[name]
    spec = _load(name)
    assert spec.name == name and spec.dataset_name == dataset
    assert spec.max_new_tokens == cap and spec.seeds == (0,)
    assert spec.description and "batch 8" in spec.description
    assert Counter(i.lang for i in spec.items) == {"es": 50, "en": 50}
    assert len({i.pair for i in spec.items}) == 50
    cells = expand(spec)
    assert [c.slug for c in cells] == ["k1-b16", "k4-b16", "tau0.9-b16"]
    for c in cells:
        assert c.model == "fast-dllm-v2-7b"
        assert (c.config.engine, c.config.batch_size) == ("batched", 16)
        assert c.config.max_new_tokens == cap
        assert c.config.grouping == "co-reveal" and c.limit is None
    assert (cells[0].config.k, cells[1].config.k) == (1, 4)
    assert cells[2].config.planner == "threshold" and cells[2].config.tau == 0.9


@pytest.mark.parametrize("name", CELL_IDS)
def test_cp0_cell_ids_pinned(name):
    assert [c.cell_id for c in expand(_load(name))] == CELL_IDS[name]


@pytest.mark.parametrize("name", CELL_IDS)
def test_cp0_plan_reports_no_problems(name):
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "scripts/bench.py", "plan", f"configs/experiments/{name}.yaml"],
        capture_output=True,
        text=True,
        cwd=resolve_path("."),
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.rstrip().endswith("no problems"), out.stdout
