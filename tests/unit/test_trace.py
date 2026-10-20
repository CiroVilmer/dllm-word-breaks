import dataclasses
import json
from datetime import UTC, datetime

import pytest

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks
from dllm_planners.models.fake import FakeAdapter, FakeTokenizer
from dllm_planners.models.registry import get_entry
from dllm_planners.tokenization.words import is_predicted_word_start
from dllm_planners.trace.io import (
    read_manifest,
    read_result,
    read_steps,
    write_manifest,
    write_sample,
)
from dllm_planners.trace.manifest import (
    SCHEMA_VERSION,
    build_manifest,
    make_run_id,
    unique_run_id,
)
from dllm_planners.trace.sample import build_result
from tests.support.helpers import make_prompt

STOP = 30
N_PROMPT = 40


def make_decoded(*, stop_ids=(), overrides=None):
    fake = FakeAdapter(blocks=True, stop_ids=stop_ids, overrides=overrides)
    stop = StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id)
    result = decode(
        fake, build_planner("top-k", k=3), AbsoluteAlignedBlocks(), stop, make_prompt(N_PROMPT), 64
    )
    sample = build_result(
        result,
        tokenizer=FakeTokenizer(),
        sample_id="s0",
        prompt_text="prompt",
        special_ids=frozenset(fake.spec.stop_ids),
    )
    return result, sample


@pytest.fixture
def decoded():
    """A run that ends on a stop token revealed at position 50."""
    return make_decoded(stop_ids=(STOP,), overrides={50: STOP})


def test_steps_and_result_round_trip(tmp_path, decoded):
    result, sample = decoded
    run_dir = tmp_path / "run"
    write_manifest(run_dir, {"schema_version": SCHEMA_VERSION, "run_id": "r"})
    sample_dir = write_sample(run_dir, "s0", result.steps, sample)
    assert read_manifest(run_dir)["run_id"] == "r"
    expected_steps = [
        json.loads(json.dumps({"schema_version": SCHEMA_VERSION, **dataclasses.asdict(s)}))
        for s in result.steps
    ]
    assert read_steps(sample_dir) == expected_steps
    assert read_result(sample_dir) == json.loads(json.dumps(sample))


def test_result_tokens_cover_every_generated_position_once(decoded):
    result, sample = decoded
    positions = [t["pos"] for t in sample["tokens"]]
    assert positions == list(range(N_PROMPT, len(result.output_ids)))
    for token in sample["tokens"]:
        step = result.steps[token["reveal_fwd"]]
        assert step.fwd == token["reveal_fwd"]
        assert token["pos"] in step.chosen
        assert token["id"] == result.output_ids[token["pos"]]
    assert sample["stopped_by"] == "stop_token"
    assert sample["tokens"][-1]["id"] == STOP


def test_totals_match_the_counters(decoded):
    result, sample = decoded
    totals = sample["totals"]
    n = result.n_generated
    assert totals["nfe_total"] == result.counters.nfe_total
    assert totals["nfe_decode"] == result.counters.nfe_decode
    assert totals["nfe_per_token"] == pytest.approx(result.counters.nfe_total / n)
    assert totals["tokens_processed_per_token"] == pytest.approx(
        result.counters.tokens_processed / n
    )
    assert totals["wall_s"] == result.wall_s
    assert totals["nfe_by_role"] == result.counters.nfe_by_role


def test_word_fields_follow_the_tokenizer_and_skip_the_stop_token(decoded):
    _, sample = decoded
    tokens = sample["tokens"]
    assert tokens[-1]["word_id_true"] is None and tokens[-1]["is_word_start_true"] is False
    for token in tokens[1:-1]:  # the first token starts a word whatever its piece looks like
        assert token["is_word_start_true"] == is_predicted_word_start(token["piece"])
        assert token["word_id_true"] is not None


def test_forced_flag_marks_commit_tokens():
    result, sample = make_decoded()  # no stop: two blocks, two commit forwards
    commit_positions = {pos for s in result.steps if s.role == "commit" for pos in s.chosen}
    assert commit_positions == {64, 96}
    assert commit_positions == {t["pos"] for t in sample["tokens"] if t["forced"]}
    assert sample["stopped_by"] == "length"


def test_reader_rejects_an_unknown_schema(tmp_path):
    write_manifest(tmp_path / "run", {"schema_version": "other/1"})
    with pytest.raises(ValueError, match="schema"):
        read_manifest(tmp_path / "run")


def test_reader_tolerates_new_fields(tmp_path, decoded):
    result, sample = decoded
    sample_dir = write_sample(tmp_path / "run", "s0", result.steps, sample)
    path = sample_dir / "steps.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["future_field"] = [1, 2, 3]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert read_steps(sample_dir)[0]["future_field"] == [1, 2, 3]


def test_writer_refuses_nan(tmp_path):
    with pytest.raises(ValueError):
        write_manifest(tmp_path / "run", {"schema_version": SCHEMA_VERSION, "x": float("nan")})


def test_nan_in_manifest_leaves_no_directory_behind(tmp_path):
    run_dir = tmp_path / "run"
    with pytest.raises(ValueError):
        write_manifest(run_dir, {"schema_version": SCHEMA_VERSION, "x": float("nan")})
    assert not run_dir.exists()
    write_manifest(run_dir, {"schema_version": SCHEMA_VERSION})


def test_nan_in_result_leaves_no_sample_directory_behind(tmp_path, decoded):
    result, _ = decoded
    run_dir = tmp_path / "run"
    bad = {"schema_version": SCHEMA_VERSION, "x": float("nan")}
    with pytest.raises(ValueError):
        write_sample(run_dir, "s0", result.steps, bad)
    assert not (run_dir / "samples" / "s0").exists()


def test_writer_refuses_to_overwrite_a_run(tmp_path):
    write_manifest(tmp_path / "run", {"schema_version": SCHEMA_VERSION})
    with pytest.raises(FileExistsError):
        write_manifest(tmp_path / "run", {"schema_version": SCHEMA_VERSION})


def test_make_run_id_is_utc_stamped_and_slugged():
    now = datetime(2026, 10, 19, 12, 30, 5, tzinfo=UTC)
    assert make_run_id("Fast dLLM v2/thr 0.9", now) == "20261019-123005-fast-dllm-v2-thr-0.9"


def test_build_manifest_has_the_design_note_fields():
    fake = FakeAdapter()
    planner = build_planner("threshold", tau=0.9)
    manifest = build_manifest(
        run_id="20261019-123005-x",
        model_key="fast-dllm-v2-1.5b",
        model_entry=get_entry("fast-dllm-v2-1.5b"),
        spec=fake.spec,
        vocab_size=151936,
        mask_token="|<MASK>|",
        dtype={
            "requested": "bf16",
            "effective": "torch.bfloat16",
            "softmax_dtype": "native",
            "attn_impl": "sdpa",
        },
        regime={"block_size": 32, "window_size": 8, "cache_mode": "none", "max_new_tokens": 64},
        planner=planner.describe(),
        sampling={"temperature": 0, "top_p": None, "seed": 0},
        dataset={"name": "cli", "split": None, "n": 1, "prompt_ids": [[1, 2, 3]]},
    )
    assert manifest["schema_version"] == "trace/0"
    assert manifest["planner"]["count"] == {"rule": "threshold", "params": {"tau": 0.9}}
    assert manifest["model"]["revision"] == get_entry("fast-dllm-v2-1.5b")["revision"]
    assert manifest["trace_level"] == 2 and manifest["topk"] == 5
    assert set(manifest["git"]) == {"sha", "dirty", "branch"}
    assert {"gpu", "vram_gib", "compute_capability", "driver", "gpu_exclusive"} == set(
        manifest["hardware"]
    )
    assert {"python", "torch", "transformers", "cuda", "harness"} == set(manifest["versions"])
    assert manifest["oracle"] == {"checked": False, "against": None}
    json.dumps(manifest, allow_nan=False)


def test_reveal_unit_is_the_index_of_the_chosen_unit_and_forced_are_their_own():
    result, sample = make_decoded()
    by_pos = {t["pos"]: t for t in sample["tokens"]}
    for step in result.steps:
        for j, pos in enumerate(step.chosen):
            expected = j if step.units is None else [pos in u for u in step.units].index(True)
            assert by_pos[pos]["reveal_unit"] == expected
            assert by_pos[pos]["reveal_group"] == step.group
    assert any(s.units is not None and len(s.units) > 1 for s in result.steps)


def test_nfe_total_equals_the_forward_lines_in_steps_jsonl(tmp_path):
    result, sample = make_decoded()
    run_dir = tmp_path / "r"
    write_manifest(run_dir, {"schema_version": SCHEMA_VERSION, "run_id": "r"})
    sample_dir = write_sample(run_dir, "s0", result.steps, sample)
    assert read_result(sample_dir)["totals"]["nfe_total"] == len(read_steps(sample_dir))


def test_unique_run_id_suffixes_on_collision(tmp_path):
    assert unique_run_id(tmp_path, "r") == "r"
    (tmp_path / "r").mkdir()
    assert unique_run_id(tmp_path, "r") == "r-2"
    (tmp_path / "r-2").mkdir()
    assert unique_run_id(tmp_path, "r") == "r-3"
