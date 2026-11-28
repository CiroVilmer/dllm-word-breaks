"""Cell-id regression guard: the cell id and run id of every cell recorded in a committed
`results/*/report.json` must equal what `load_spec` + `expand` compute at HEAD for the spec the
report names. A change to the spec loader, the cell-id fields or a default (the Nemotron work
added `batching`, `langs` and a `setting_key` field) that moves an experiment 1 id would orphan its
runs and results: `bench.py run` could no longer find or resume them. The final review of the
Nemotron branch checked this by hand (60 of 60 cells); this test keeps it checked.

A spec whose dataset is not on this machine (gated FLORES+ files, `cp1-llada-flores`) is skipped
with the reason; so is a report without `experiment.spec_path` or whose spec file is gone."""

import json
from pathlib import Path

import pytest

from dllm_planners.bench.spec import expand, load_spec

ROOT = Path(__file__).resolve().parents[2]
REPORTS = sorted((ROOT / "results").glob("*/report.json"))


@pytest.mark.parametrize("report_path", REPORTS, ids=lambda p: p.parent.name)
def test_committed_report_cells_keep_their_ids(report_path: Path) -> None:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    spec_rel = (report.get("experiment") or {}).get("spec_path")
    if not spec_rel:
        pytest.skip(f"{report_path.parent.name}: the report names no spec_path")
    spec_path = ROOT / spec_rel
    if not spec_path.is_file():
        pytest.skip(f"{spec_rel}: spec file not in this checkout")
    try:
        spec = load_spec(spec_path)
    except (FileNotFoundError, OSError) as err:
        pytest.skip(f"{spec_rel}: dataset not available here ({type(err).__name__}: {err})")
    now = {cell.cell_id: cell.run_id for cell in expand(spec)}
    recorded = {c["cell_id"]: c["run_id"] for c in report["cells"]}
    assert recorded, f"{report_path} lists no cells"
    missing = sorted(set(recorded) - set(now))
    name = report_path.parent.name
    assert not missing, f"cell ids of {name} no longer computed at HEAD: {missing}"
    moved = {i: (r, now[i]) for i, r in recorded.items() if now[i] != r}
    assert not moved, f"run ids changed for cell ids {moved}"
