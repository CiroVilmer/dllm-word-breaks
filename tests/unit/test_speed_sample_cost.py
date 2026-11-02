"""Per-sample totals of the analytic cost over a hand-built trace (steps rows validated against the
trace schema, result.json from tests/support/word_traces.py)."""

import dataclasses
import json

import pytest

from dllm_planners.speed import cost
from dllm_planners.speed.arch import ArchDims
from dllm_planners.trace.schema import StepRow
from tests.support.tiny_dims import TINY_DIMS as DIMS
from tests.support.word_traces import STOP_ID, make_result, toks


def step(fwd, role, q, n_ctx, n_logit, chosen=()):
    row = {
        "schema_version": "trace/0",
        "fwd": fwd,
        "role": role,
        "block": None,
        "win": [0, q],
        "n_masked_total": 0,
        "n_masked_win": 0,
        "cand": list(chosen),
        "conf": [0.9] * len(chosen),
        "entropy": [0.1] * len(chosen),
        "top_ids": [[1]] * len(chosen),
        "top_p": [[0.9]] * len(chosen),
        "chosen": list(chosen),
        "tok": [1] * len(chosen),
        "why": ["top-k"] * len(chosen),
        "chosen_conf": [0.9] * len(chosen),
        "chosen_rank": [0] * len(chosen),
        "group": None,
        "units": None,
        "cost": {
            "q_tokens": q,
            "n_ctx": n_ctx,
            "n_logit_pos": n_logit,
            "t_forward_ms": 1.0,
            "t_select_ms": 0.1,
            "nfe_total": fwd + 1,
            "nfe_decode": fwd,
        },
    }
    StepRow.model_validate(row)
    return row


def ar_trace():
    """AR: prompt of 3, prefill forces token 1, then 3 decodes; output "a b c" + stop."""
    steps = [step(0, "prefill", 3, 3, 1, chosen=(3,))]
    steps += [step(i, "decode", 1, 3 + i, 1, chosen=(3 + i,)) for i in (1, 2, 3)]
    result = make_result(toks("a", "b", "c"))  # 3 words + the stop token: 4 output ids
    return steps, result


def test_ar_totals_are_the_sum_of_forwards():
    steps, result = ar_trace()
    s = cost.sample_cost(steps, result, DIMS, cost.KV_AR_DYNAMIC_CACHE, stop_ids=(STOP_ID,))
    expected = [cost.forward_cost(DIMS, 3, 3, 1, kv_write_tokens=3)]
    expected += [
        cost.forward_cost(
            DIMS, 1, 3 + i, 1, kv_read_tokens=2 + i, kv_write_tokens=1, kv_copy_tokens=2 + i
        )
        for i in (1, 2, 3)
    ]
    assert s.n_forwards == 4
    assert s.flops.total == sum(e.flops.total for e in expected)
    assert s.bytes.kv_read == sum(e.bytes.kv_read for e in expected)
    assert s.bytes.weights == sum(e.bytes.weights for e in expected)
    assert s.by_role["prefill"].n_forwards == 1 and s.by_role["decode"].n_forwards == 3
    assert s.by_role["decode"].flops.total == sum(e.flops.total for e in expected[1:])
    # 3 content tokens (before the stop), 4 generated (stop included), 4 revealed
    assert (s.n_content, s.n_generated, s.n_revealed) == (3, 4, 4)
    assert s.flops_per_content_token == s.flops.total / 3
    assert s.flops_per_generated_token == s.flops.total / 4
    assert s.flops_per_word is None


def test_full_canvas_counts_positions_after_the_stop_as_revealed():
    """LLaDA-like: no cache, prompt 3 + canvas 6, 2 forwards of the whole canvas; the output
    ("a b" + stop) is cut at the stop but the decode revealed all 6 canvas positions."""
    steps = [
        step(0, "decode", 9, 9, 9, chosen=(3, 4, 5)),
        step(1, "decode", 9, 9, 9, chosen=(6, 7, 8)),
    ]
    result = make_result(toks("a", "b"))
    s = cost.sample_cost(steps, result, DIMS, cost.KV_NO_CACHE, stop_ids=(STOP_ID,), n_words=2)
    one = cost.forward_cost(DIMS, 9, 9, 9)
    assert s.flops.total == 2 * one.flops.total
    assert s.bytes.kv_read == s.bytes.kv_write == s.bytes.kv_copy == 0
    assert (s.n_content, s.n_generated, s.n_revealed) == (2, 3, 6)
    assert s.flops_per_revealed_token == s.flops.total / 6
    assert s.flops_per_word == s.flops.total / 2
    assert s.ai_core == s.flops.total / (s.bytes.weights + s.bytes.kv_read + s.bytes.kv_write)


def test_no_content_tokens_gives_none():
    steps = [step(0, "decode", 4, 4, 4, chosen=(3,))]
    result = make_result([])  # only the stop token
    s = cost.sample_cost(steps, result, DIMS, cost.KV_NO_CACHE, stop_ids=(STOP_ID,), n_words=0)
    assert s.n_content == 0
    assert s.flops_per_content_token is None
    assert s.flops_per_word is None


def test_zero_forwards_give_none_ratios():
    s = cost.sample_cost([], make_result([]), DIMS, cost.KV_NO_CACHE, stop_ids=(STOP_ID,))
    assert s.n_forwards == 0
    assert s.ai_core is None and s.ai_all is None
    assert s.flops_per_revealed_token is None


def test_read_sample_cost_from_disk(tmp_path):
    steps, result = ar_trace()
    sdir = tmp_path / "samples" / "p1"
    sdir.mkdir(parents=True)
    (sdir / "steps.jsonl").write_text("\n".join(json.dumps(r) for r in steps) + "\n", "utf-8")
    (sdir / "result.json").write_text(json.dumps(result), "utf-8")
    from_disk = cost.read_sample_cost(sdir, DIMS, cost.KV_AR_DYNAMIC_CACHE, stop_ids=(STOP_ID,))
    in_memory = cost.sample_cost(steps, result, DIMS, cost.KV_AR_DYNAMIC_CACHE, (STOP_ID,))
    assert from_disk == in_memory


def test_dims_are_plain_data():
    assert isinstance(DIMS, ArchDims)
    assert dataclasses.is_dataclass(DIMS)
    with pytest.raises(dataclasses.FrozenInstanceError):
        DIMS.n_layers = 3  # type: ignore[misc]
