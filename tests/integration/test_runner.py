from types import SimpleNamespace

import pytest
import torch

from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks
from dllm_planners.models.fake import FakeAdapter, FakeTokenizer
from dllm_planners.runner import run_and_write
from dllm_planners.trace.io import read_manifest, read_result, read_steps
from dllm_planners.trace.manifest import SCHEMA_VERSION
from tests.support.helpers import make_prompt

RUN_ID = "20261019-000000-test"


def run(tmp_path):
    fake = FakeAdapter(blocks=True, stop_ids=(30,), overrides={50: 30})
    return run_and_write(
        adapter=fake,
        tokenizer=FakeTokenizer(),
        planner=build_planner("top-k", k=2),
        windows=AbsoluteAlignedBlocks(),
        stop=StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id),
        prompt_ids=make_prompt(40),
        prompt_text="prompt",
        max_new_tokens=64,
        manifest={"schema_version": SCHEMA_VERSION, "run_id": RUN_ID},
        runs_root=tmp_path,
    )


def test_run_and_write_creates_the_documented_layout(tmp_path):
    run_dir, result = run(tmp_path)
    assert run_dir == tmp_path / RUN_ID
    sample_dir = run_dir / "samples" / "s0"
    assert read_manifest(run_dir)["run_id"] == RUN_ID
    assert len(read_steps(sample_dir)) == len(result.steps)
    assert read_result(sample_dir)["totals"]["nfe_total"] == result.counters.nfe_total


def test_a_second_run_with_the_same_id_is_refused(tmp_path):
    run(tmp_path)
    with pytest.raises(FileExistsError):
        run(tmp_path)


def test_the_prompt_is_placed_on_the_models_device(tmp_path, monkeypatch):
    seen = {}

    def fake_decode(
        adapter, planner, windows, stop, prompt_ids, max_new_tokens, *, seed=None, on_step=None
    ):
        seen["device"] = prompt_ids.device
        raise RuntimeError("stop here")

    monkeypatch.setattr("dllm_planners.runner.decode", fake_decode)
    fake = FakeAdapter(blocks=True, stop_ids=(30,))
    fake.model = SimpleNamespace(device=torch.device("meta"))  # stands in for a CUDA model
    with pytest.raises(RuntimeError, match="stop here"):
        run_and_write(
            adapter=fake,
            tokenizer=FakeTokenizer(),
            planner=build_planner("top-k", k=2),
            windows=AbsoluteAlignedBlocks(),
            stop=StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id),
            prompt_ids=make_prompt(40),
            prompt_text="prompt",
            max_new_tokens=64,
            manifest={"schema_version": SCHEMA_VERSION, "run_id": RUN_ID},
            runs_root=tmp_path,
        )
    assert seen["device"] == torch.device("meta")
    assert not (tmp_path / RUN_ID).exists()


def test_a_taken_run_dir_is_refused_before_decoding(tmp_path, monkeypatch):
    (tmp_path / RUN_ID).mkdir()

    def boom(*args, **kwargs):
        raise AssertionError("decode must not run when the run dir is taken")

    monkeypatch.setattr("dllm_planners.runner.decode", boom)
    with pytest.raises(FileExistsError):
        run(tmp_path)
