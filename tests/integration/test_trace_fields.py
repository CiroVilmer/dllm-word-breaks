from dllm_planners.models.fake import FakeTokenizer
from dllm_planners.trace.io import read_result, read_steps
from dllm_planners.trace.pieces import PRESENTATION_KEYS, fill_missing, is_complete
from dllm_planners.trace.schema import SampleResult
from tests.support.traces import STOP_ID, make_fake_run


def test_a_new_result_carries_every_presentation_field(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000000-fields")
    result = read_result(run_dir / "samples" / "s0")
    assert is_complete(result)
    spans = [token["char_span"] for token in result["tokens"]]
    assert "".join(result["output_text"][s:e] for s, e in spans) == result["output_text"]
    assert result["prompt_sha256"] is not None
    assert set(result["id_display"]) >= {str(i) for i in result["output_ids"]}
    assert result["prompt_is_special"] == [False] * len(result["prompt_ids"])
    assert result["totals"]["words_out"] >= 1
    SampleResult.model_validate(result)


def test_a_stripped_result_refills_to_the_written_one(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000001-refill")
    sample_dir = run_dir / "samples" / "s0"
    original = read_result(sample_dir)
    rows = read_steps(sample_dir)
    stripped = {
        **original,
        "tokens": [
            {k: v for k, v in token.items() if k != "char_span"} for token in original["tokens"]
        ],
        "totals": {k: v for k, v in original["totals"].items() if k != "words_out"},
    }
    for key in PRESENTATION_KEYS:
        stripped.pop(key)
    assert not is_complete(stripped)
    refilled = fill_missing(stripped, rows, FakeTokenizer(), frozenset({STOP_ID}))
    assert refilled == original
