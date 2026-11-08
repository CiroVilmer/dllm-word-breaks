"""Task 5: the optional per-row `batch` block of `Totals` and `build_result(batch=...)`.

A batched Fast-dLLM v2 row (`decode_batch`, planner path) becomes a normal trace v0 sample: the
same keys as a batch-1 sample plus `totals.batch`. Old result.json files (no `batch`) still
validate."""

import pydantic
import pytest
import torch

from dllm_planners.decoding.batch_loop import decode_batch
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.metrics import broken_words_v2
from dllm_planners.models.fake import FakeTokenizer
from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter
from dllm_planners.runner import RunWriter
from dllm_planners.trace.io import read_result, read_steps
from dllm_planners.trace.sample import build_result
from dllm_planners.trace.schema import BatchStats, SampleResult, StepRow, Totals
from tests.support.fake_lexicon import fake_lexicon
from tests.support.stub_v2_batch import StubV2BatchModel
from tests.support.word_traces import make_manifest, make_result, toks

MASK, STOP, PAD = 63, 62, 61
LENS = [5, 32, 40, 64, 70]
MNT = 96
TOKENIZER = FakeTokenizer(vocab_size=64)


def make_prompts(lens, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 50, (n,), generator=gen) for n in lens]


def run(lens=LENS, *, planner=None, stop_rate=0.3, block_cache=True, finished_rows="keep"):
    model = StubV2BatchModel(seed=1, stop_rate=stop_rate)
    adapter = FastDLLMv2BatchAdapter(
        model, mask_id=MASK, stop_id=STOP, pad_id=PAD, block_cache=block_cache
    )
    kwargs = {"tau": 0.9} if planner is None else {"planner": planner}
    return decode_batch(
        adapter,
        make_prompts(lens),
        MNT,
        selection="threshold" if planner is None else "planner",
        finished_rows=finished_rows,
        **kwargs,
    )


def meta(res, r, batch_index=3):
    return {
        "batch_size": res.batch_size,
        "batch_index": batch_index,
        "slot": r,
        "finished_rows": res.finished_rows,
    }


def build_row(res, r, **kw):
    return build_result(
        res.rows[r],
        tokenizer=TOKENIZER,
        sample_id=f"s{r}",
        prompt_text="prompt",
        special_ids=frozenset({STOP}),
        batch=res.stats[r],
        batch_meta=meta(res, r),
        **kw,
    )


def test_totals_batch_optional_roundtrip():
    """An old result.json (no `batch`) still validates, and a sample with the block round-trips."""
    old = make_result(toks("el", "equipo"))
    assert "batch" not in old["totals"]
    assert SampleResult.model_validate(old).totals.batch is None
    block = {
        "batch_size": 4,
        "batch_index": 0,
        "slot": 2,
        "finished_rows": "keep",
        "batch_fwd": 40,
        "row_present_fwd": 40,
        "row_active_fwd": 20,
        "row_full_fwd": 8,
        "row_partial_fwd": 12,
    }
    new = {**old, "totals": {**old["totals"], "batch": block}}
    parsed = SampleResult.model_validate(new)
    assert parsed.totals.batch == BatchStats(**block)
    assert parsed.model_dump(exclude_none=False)["totals"]["batch"] == block
    for key in block:  # every field is required inside the block
        with pytest.raises(pydantic.ValidationError):
            Totals.model_validate(
                {**old["totals"], "batch": {k: v for k, v in block.items() if k != key}}
            )
    with pytest.raises(pydantic.ValidationError):  # strict, like every trace model
        Totals.model_validate({**old["totals"], "batch": {**block, "extra": 1}})


def test_build_result_fills_batch_block():
    res = run(planner=build_planner("top-k", k=2))
    assert any(row.stopped_by == "stop_token" for row in res.rows)
    for r, (row, st) in enumerate(zip(res.rows, res.stats, strict=True)):
        sample = build_row(res, r)
        SampleResult.model_validate(sample)
        totals = sample["totals"]
        assert totals["batch"] == {
            "batch_size": len(LENS),
            "batch_index": 3,
            "slot": r,
            "finished_rows": "keep",
            "batch_fwd": res.batch_fwd,
            "row_present_fwd": st.row_present_fwd,
            "row_active_fwd": st.row_active_fwd,
            "row_full_fwd": st.row_full_fwd,
            "row_partial_fwd": st.row_partial_fwd,
        }
        assert totals["nfe_by_role"] == {k: v for k, v in st.nfe_by_role.items() if v}
        assert totals["nfe_decode"] == st.nfe_by_role["decode"] == st.row_active_fwd
        assert totals["nfe_total"] == sum(st.nfe_by_role.values())
        # the batch wall clock over the batch's real size, as replay_one does
        assert totals["wall_s"] == pytest.approx(res.wall_s / len(LENS))
        assert totals["t_forward_s"] == totals["wall_s"]
        assert totals["tokens_processed_per_token"] > 0
        # one steps.jsonl row per counted forward (analysis/items.py checks it)
        assert len(row.steps) == totals["nfe_total"]
        assert all(0 <= t["reveal_fwd"] < res.batch_fwd for t in sample["tokens"])
        # every position is revealed once; inside the output with the token the output holds
        # (slots after the first stop are later overwritten with pad, gf:96-99, and are cut)
        revealed = [p for s in row.steps for p in s.chosen]
        assert len(revealed) == len(set(revealed))
        for s in row.steps:
            for p, tok in zip(s.chosen, s.tok, strict=True):
                if p < len(row.output_ids):
                    assert tok == row.output_ids[p], (r, s.fwd, p)
        for step in row.steps:
            StepRow.model_validate({"schema_version": "trace/0", **step.__dict__})


def test_build_result_without_batch_has_no_batch_key():
    res = run(planner=build_planner("top-k", k=2))
    sample = build_result(
        res.rows[0], tokenizer=TOKENIZER, sample_id="s0", prompt_text="p", special_ids={STOP}
    )
    assert "batch" not in sample["totals"]


def test_build_result_batch_arguments_go_together_and_are_checked():
    res = run(planner=build_planner("top-k", k=2))
    common = {"tokenizer": TOKENIZER, "sample_id": "s0", "prompt_text": "p"}
    with pytest.raises(ValueError, match="together"):
        build_result(res.rows[0], batch=res.stats[0], **common)
    with pytest.raises(ValueError, match="together"):
        build_result(res.rows[0], batch_meta=meta(res, 0), **common)
    with pytest.raises(ValueError, match="batch_meta"):
        build_result(res.rows[0], batch=res.stats[0], batch_meta={**meta(res, 0), "x": 1}, **common)


def test_vectorized_rows_have_no_steps_and_build_result_says_so():
    """The vectorized threshold path (timed path) records no steps, so it cannot give a trace."""
    res = run(planner=None)
    with pytest.raises(ValueError, match="selection='planner'"):
        build_row(res, 0)


def test_broken_words_v2_scores_batched_run(tmp_path):
    res = run(planner=build_planner("threshold", tau=0.9), stop_rate=0.3)
    assert any(row.stopped_by == "stop_token" for row in res.rows)
    manifest = make_manifest("20261107-000000-batched", experiment=None)
    manifest["model"] = {**manifest["model"], "mask_id": MASK, "stop_ids": [STOP]}
    manifest["experiment"] = {"name": "bt", "cell_id": "c" * 12, "spec_sha": "0" * 64}
    writer = RunWriter.open(tmp_path / manifest["run_id"], manifest)
    for r, row in enumerate(res.rows):
        writer.write_sample(f"s{r}", row.steps, build_row(res, r))
    for r in range(len(LENS)):
        sdir = writer.samples_dir / f"s{r}"
        SampleResult.model_validate(read_result(sdir))
        assert len(read_steps(sdir)) == read_result(sdir)["totals"]["nfe_total"]
    rows = broken_words_v2.score_run(writer.run_dir, lang="es", lexicon=fake_lexicon())
    samples = [row for row in rows if row["kind"] == "sample"]
    assert sorted(s["sample_id"] for s in samples) == [f"s{r}" for r in range(len(LENS))]
    assert any(s["stopped_by"] == "stop_token" for s in samples)


def test_prompt_only_commit_forced_token_is_recorded_as_prefill():
    """Lens [5, 64]: the block-1 commit holds only row 1's prompt (counted as its `prefill`), and
    its argmax lands at position 64, row 1's first generated slot (gf:130-141 takes `x_t` whole
    there). The trace records that forward as a prefill step with the forced reveal."""
    res = run([5, 64], planner=build_planner("top-k", k=2), stop_rate=0.0, block_cache=False)
    row, st = res.rows[1], res.stats[1]
    assert st.nfe_by_role["prefill"] == 2  # the block-0 and block-1 commits
    pre = [s for s in row.steps if s.role == "prefill"]
    assert [s.block for s in pre] == [0, 32]
    assert pre[0].chosen == ()  # the block-0 commit token lands on a prompt slot
    assert pre[1].chosen == (64,) and pre[1].why == ("forced:commit_argmax",)
    first = build_row(res, 1)["tokens"][0]
    assert (first["pos"], first["forced"], first["reveal_fwd"]) == (64, True, pre[1].fwd)
    assert len(row.steps) == sum(st.nfe_by_role.values())
