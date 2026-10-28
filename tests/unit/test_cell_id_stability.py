"""`cell_id` must not change for cells that existed before `RunConfig.pairs_with`, or
`results/h001-smoke/report.json` would be stale and resume would be refused."""

import json
from dataclasses import replace
from pathlib import Path

from dllm_planners.bench.spec import expand, load_spec, make_cell_id
from dllm_planners.runs import RunConfig

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "configs" / "experiments" / "h001-smoke.yaml"
SMOKE_IDS = [
    "3b70b3b90619",
    "a3ea38138929",
    "6edf506368bc",
    "30cb89c6c2a7",
    "92e2e90f0b33",
    "74865f10dec2",
]


def test_existing_cell_ids_unchanged():
    ids = [c.cell_id for c in expand(load_spec(SMOKE))]
    assert ids == SMOKE_IDS


def test_committed_report_has_the_same_ids():
    report = json.loads((ROOT / "results" / "h001-smoke" / "report.json").read_text("utf-8"))
    assert [c["cell_id"] for c in report["cells"]] == SMOKE_IDS


def test_pairs_with_changes_the_id_only_when_set():
    base = RunConfig(model="fast-dllm-v2-1.5b", tau=0.9, max_new_tokens=64)
    args = ("sha", "fast-dllm-v2-1.5b", "rev")
    assert make_cell_id(*args, base) == make_cell_id(*args, replace(base, pairs_with=None))
    ar = RunConfig(model="qwen2.5-7b-instruct-ar", max_new_tokens=64)
    a = make_cell_id("sha", ar.model, "rev", replace(ar, pairs_with="dream-7b-instruct"))
    b = make_cell_id("sha", ar.model, "rev", replace(ar, pairs_with="fast-dllm-v2-7b"))
    assert a != b
