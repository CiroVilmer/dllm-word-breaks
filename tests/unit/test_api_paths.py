import pytest

from dllm_planners.api.errors import InvalidRequest, NotFound
from dllm_planners.api.paths import check_run_id, run_dir_of, sample_dir_of
from tests.support.traces import make_fake_run


@pytest.mark.parametrize(
    "run_id",
    ["20261021-002425-qwen3-0.6b-mdlm-topk-steps128", "a", "run_1.2-x"],
)
def test_valid_run_ids_pass(run_id):
    assert check_run_id(run_id) == run_id


@pytest.mark.parametrize("run_id", ["../etc", "a/b", ".hidden", "", "a b", "a..b", "x" * 201])
def test_invalid_run_ids_are_rejected(run_id):
    with pytest.raises(InvalidRequest):
        check_run_id(run_id)


def test_a_run_outside_the_runs_directory_is_not_found(tmp_path):
    with pytest.raises(NotFound):
        run_dir_of(tmp_path, "missing-run")


def test_a_written_run_resolves_and_its_sample_resolves(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000000-paths")
    assert run_dir_of(tmp_path, run_dir.name) == run_dir
    assert sample_dir_of(run_dir, "s0") == run_dir / "samples" / "s0"


@pytest.mark.parametrize("sample_id", ["s.0", "../s0", "", "s" * 65])
def test_invalid_sample_ids_are_rejected(tmp_path, sample_id):
    run_dir = make_fake_run(tmp_path, "20261021-000001-paths")
    with pytest.raises(InvalidRequest):
        sample_dir_of(run_dir, sample_id)


def test_an_unknown_sample_is_not_found(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000002-paths")
    with pytest.raises(NotFound):
        sample_dir_of(run_dir, "s9")
