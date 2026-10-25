"""RunWriter: one run directory per bench cell, many samples, resumable by sample."""

import pytest

from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks
from dllm_planners.models.fake import FakeAdapter, FakeTokenizer
from dllm_planners.runner import RunWriter, decode_one
from dllm_planners.trace.io import read_manifest, read_result, read_steps, write_manifest
from dllm_planners.trace.manifest import build_manifest
from dllm_planners.trace.schema import Manifest, SampleResult, StepRow
from tests.support.helpers import make_prompt
from tests.support.traces import DTYPE, FAKE_ENTRY, STOP_ID

RUN_ID = "20261025-000000-bench-cell"


def experiment(cell_id="cell-a"):
    return {"name": "bench-test", "cell_id": cell_id, "spec_sha": "f" * 64}


def bench_manifest(cell_id="cell-a"):
    fake = FakeAdapter(blocks=True, stop_ids=(STOP_ID,))
    tok = FakeTokenizer()
    manifest = build_manifest(
        run_id=RUN_ID,
        model_key="qwen3-0.6b-mdlm",
        model_entry=FAKE_ENTRY,
        spec=fake.spec,
        vocab_size=fake.vocab,
        mask_token=tok.convert_ids_to_tokens([fake.spec.mask_id])[0],
        dtype=DTYPE,
        regime={"block_size": 32, "max_new_tokens": 64},
        planner=build_planner("top-k", k=2).describe(),
        sampling={"temperature": 0, "top_p": None, "seed": 0},
        dataset={
            "name": "es-draft",
            "split": None,
            "n": 2,
            "prompt_ids": [make_prompt(40).tolist()],
            "sha256": "a" * 64,
        },
    )
    manifest["experiment"] = experiment(cell_id)
    return manifest


def decode_sample(sample_id):
    fake = FakeAdapter(blocks=True, stop_ids=(STOP_ID,), overrides={50: STOP_ID})
    return decode_one(
        adapter=fake,
        tokenizer=FakeTokenizer(),
        planner=build_planner("top-k", k=2),
        windows=AbsoluteAlignedBlocks(),
        stop=StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id),
        prompt_ids=make_prompt(40),
        prompt_text="prompt",
        max_new_tokens=64,
        sample_id=sample_id,
    )


def write(writer, sample_id):
    result, sample = decode_sample(sample_id)
    return writer.write_sample(sample_id, result.steps, sample)


def test_open_writes_the_manifest_of_a_new_run(tmp_path):
    run_dir = tmp_path / RUN_ID
    RunWriter.open(run_dir, bench_manifest())
    assert read_manifest(run_dir)["experiment"]["cell_id"] == "cell-a"


def test_open_is_idempotent_for_the_same_cell(tmp_path):
    run_dir = tmp_path / RUN_ID
    write(RunWriter.open(run_dir, bench_manifest()), "item-1")
    writer = RunWriter.open(run_dir, bench_manifest())
    assert writer.has_sample("item-1")


def test_cell_id_mismatch_refuses(tmp_path):
    run_dir = tmp_path / RUN_ID
    RunWriter.open(run_dir, bench_manifest("cell-a"))
    with pytest.raises(ValueError, match="cell_id"):
        RunWriter.open(run_dir, bench_manifest("cell-b"))


def test_a_run_without_an_experiment_block_is_refused(tmp_path):
    run_dir = tmp_path / RUN_ID
    cli_manifest = {k: v for k, v in bench_manifest().items() if k != "experiment"}
    write_manifest(run_dir, cli_manifest)  # a CLI run in the cell's directory
    with pytest.raises(ValueError, match="experiment"):
        RunWriter.open(run_dir, bench_manifest())
    with pytest.raises(ValueError, match="experiment"):
        RunWriter.open(tmp_path / "other", cli_manifest)


def test_a_directory_without_a_manifest_is_refused(tmp_path):
    run_dir = tmp_path / RUN_ID
    run_dir.mkdir()
    with pytest.raises(FileExistsError):
        RunWriter.open(run_dir, bench_manifest())


def test_partial_sample_is_cleaned(tmp_path):
    run_dir = tmp_path / RUN_ID
    write(RunWriter.open(run_dir, bench_manifest()), "done")
    samples = run_dir / "samples"
    (samples / "crashed.tmp").mkdir()
    (samples / "crashed.tmp" / "result.json").write_text("{}", encoding="utf-8")
    (samples / "half").mkdir()
    (samples / "half" / "steps.jsonl").write_text("", encoding="utf-8")
    writer = RunWriter.open(run_dir, bench_manifest())
    assert sorted(p.name for p in samples.iterdir()) == ["done"]
    assert writer.has_sample("done")
    assert not writer.has_sample("half")


def test_has_sample_only_after_result(tmp_path):
    writer = RunWriter.open(tmp_path / RUN_ID, bench_manifest())
    assert not writer.has_sample("item-1")
    (tmp_path / RUN_ID / "samples" / "item-1").mkdir(parents=True)
    assert not writer.has_sample("item-1")
    (tmp_path / RUN_ID / "samples" / "item-1").rmdir()
    sample_dir = write(writer, "item-1")
    assert sample_dir == tmp_path / RUN_ID / "samples" / "item-1"
    assert writer.has_sample("item-1")
    assert not (tmp_path / RUN_ID / "samples" / "item-1.tmp").exists()


def test_write_sample_refuses_an_existing_sample(tmp_path):
    writer = RunWriter.open(tmp_path / RUN_ID, bench_manifest())
    write(writer, "item-1")
    with pytest.raises(FileExistsError):
        write(writer, "item-1")


def test_invalid_sample_ids_are_refused(tmp_path):
    writer = RunWriter.open(tmp_path / RUN_ID, bench_manifest())
    for bad in ("x.tmp", "../x", ""):
        with pytest.raises(ValueError):
            writer.has_sample(bad)
        with pytest.raises(ValueError):
            write(writer, bad)


def test_a_bench_run_validates_against_the_models(tmp_path):
    run_dir = tmp_path / RUN_ID
    writer = RunWriter.open(run_dir, bench_manifest())
    for sid in ("item-1", "item-2"):
        write(writer, sid)
    manifest = Manifest.model_validate(read_manifest(run_dir))
    assert manifest.experiment is not None
    assert manifest.experiment.cell_id == "cell-a"
    assert manifest.dataset.sha256 == "a" * 64
    for sid in ("item-1", "item-2"):
        sample_dir = run_dir / "samples" / sid
        for row in read_steps(sample_dir):
            StepRow.model_validate(row)
        assert SampleResult.model_validate(read_result(sample_dir)).sample_id == sid


def test_a_malformed_manifest_is_refused_before_anything_is_written(tmp_path):
    run_dir = tmp_path / RUN_ID
    bad = bench_manifest()
    del bad["sampling"]["seed"]
    with pytest.raises(ValueError, match="manifest"):
        RunWriter.open(run_dir, bad)
    assert not run_dir.exists()
