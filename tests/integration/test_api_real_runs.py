"""Every run kept under runs/ must validate against the trace models. Reads files only: no
tokenizer, no model, no network. Skipped when runs/ is absent or empty (a fresh clone)."""

import pytest

from dllm_planners.api.paths import RUN_ID_PATTERN
from dllm_planners.trace import io as trace_io
from dllm_planners.trace.manifest import ROOT
from dllm_planners.trace.schema import Manifest, SampleResult, StepRow

RUNS_DIR = ROOT / "runs"


def _run_dirs():
    if not RUNS_DIR.is_dir():
        return []
    return sorted(
        path
        for path in RUNS_DIR.iterdir()
        if path.is_dir()
        and RUN_ID_PATTERN.fullmatch(path.name)
        and (path / "manifest.json").is_file()
    )


def test_every_real_run_validates_against_the_trace_models():
    run_dirs = _run_dirs()
    if not run_dirs:
        pytest.skip("no runs under runs/ (fresh clone)")
    for run_dir in run_dirs:
        Manifest.model_validate(trace_io.read_manifest(run_dir))
        for sample_dir in sorted((run_dir / "samples").glob("*")):
            SampleResult.model_validate(trace_io.read_result(sample_dir))
            for row in trace_io.read_steps(sample_dir):
                StepRow.model_validate(row)
