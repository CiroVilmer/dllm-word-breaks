from dllm_planners.trace.io import read_manifest, read_result, read_steps
from dllm_planners.trace.schema import Manifest, SampleResult, StepRow
from tests.support.traces import make_fake_run


def test_a_written_run_validates_against_the_models(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000000-fake-top-k-2")
    sample_dir = run_dir / "samples" / "s0"
    manifest = Manifest.model_validate(read_manifest(run_dir))
    rows = read_steps(sample_dir)
    for row in rows:
        StepRow.model_validate(row)
    result = SampleResult.model_validate(read_result(sample_dir))
    assert manifest.run_id == run_dir.name
    assert result.sample_id == "s0"
    assert len(rows) > 0
    assert len(result.tokens) == len(result.output_ids)
