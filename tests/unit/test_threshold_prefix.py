"""Task 5: the PARD count rule `threshold-prefix` (2607.24306 §4, definition of U^{AR-C}
(unnumbered, after Eq. 2); §5.2 tau 0.9)."""

from dataclasses import replace

import pytest
import torch

from dllm_planners.decoding.batch_loop import decode_batch
from dllm_planners.decoding.planners.count import ThresholdPrefix
from dllm_planners.decoding.planners.planner import Planner, build_planner
from dllm_planners.decoding.types import Units
from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter
from tests.support.stub_v2_batch import StubV2BatchModel
from tests.unit.test_planners import make_state, make_view

MASK, STOP, PAD = 63, 62, 61


def select(conf, tau=0.9, pos=None, dtype=torch.float32):
    view = make_view(conf, dtype=dtype)
    if pos is not None:
        view = replace(view, pos=torch.tensor(pos))
    return build_planner("threshold-prefix", tau=tau).select(view, make_state())


def test_prefix_of_accepted():
    sel = select([0.95, 0.97, 0.5, 0.99])
    assert sel.positions == (10, 11)  # the 0.99 after the 0.5 is not in the prefix
    assert sel.why == ("gt_tau", "gt_tau")
    assert sel.requested is None and sel.shortfall is None


def test_strict_greater():
    sel = select([0.95, 0.9, 0.99])
    assert sel.positions == (10,)
    sel = select([0.5, 0.9, 0.99], tau=0.9)
    assert sel.why == ("forced_leftmost",)


def test_strict_in_the_softmax_dtype():
    # fp16(0.9) = 0.89990234375. Against tau 0.8998 the fp16 tensor comparison casts tau to fp16
    # (= 0.89990234375), so it is not strictly above; a float conversion would accept it.
    sel = select([0.9, 0.9, 0.5], tau=0.8998, dtype=torch.float16)
    assert sel.positions == (10,)
    assert sel.why == ("forced_leftmost",)


def test_refuses_units_that_are_not_one_per_candidate_in_order():
    view = make_view([0.95, 0.95, 0.5])
    for members in (((1,), (0,), (2,)), ((0, 1), (2,))):
        units = Units(members=members, score=view.conf[: len(members)])
        with pytest.raises(ValueError, match="co-reveal"):
            ThresholdPrefix(0.9).choose(units, view, make_state())


def test_fallback_leftmost_not_argmax():
    sel = select([0.3, 0.8, 0.5])
    assert sel.positions == (10,)  # Threshold would force position 11
    assert sel.why == ("forced_leftmost",)
    thr = build_planner("threshold", tau=0.9).select(make_view([0.3, 0.8, 0.5]), make_state())
    assert thr.positions == (11,)


def test_revealed_positions_not_in_scan():
    # position 11 is already revealed, so it is not a candidate and does not break the prefix
    sel = select([0.95, 0.95, 0.2], pos=[10, 12, 13])
    assert sel.positions == (10, 12)


def test_refuses_score_and_conflicts():
    view = make_view([0.95, 0.5])
    scored = replace(view, score=torch.tensor([0.1, 0.2]))
    planner = build_planner("threshold-prefix", tau=0.9)
    with pytest.raises(ValueError, match="StepView.score"):
        planner.select(scored, make_state())
    units = Units(members=((0,), (1,)), score=view.conf, conflicts=((0, 1),))
    with pytest.raises(ValueError, match="conflicts"):
        ThresholdPrefix(0.9).choose(units, view, make_state())


def test_k1_like_behaviour_documented():
    # nothing above tau: exactly one reveal per step, the leftmost (a left-to-right step)
    sel = select([0.1, 0.2, 0.3, 0.4])
    assert sel.positions == (10,)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_tau_one_is_left_to_right_one_token(dtype):
    # L2R of checkpoint 4 (preregistration §2): a probability is never > 1.0, so every step
    # takes the fallback, even when confidences round to exactly 1.0 in the softmax dtype
    sel = select([1.0, 1.0, 0.99, 1.0], tau=1.0, dtype=dtype)
    assert sel.positions == (10,)
    assert sel.why == ("forced_leftmost",)
    sel = select([0.2, 1.0, 1.0], tau=1.0, pos=[14, 15, 20], dtype=dtype)
    assert sel.positions == (14,)


def test_decode_batch_tau_one_reveals_the_leftmost_candidate_each_step():
    model = StubV2BatchModel(seed=2, stop_rate=0.0)
    adapter = FastDLLMv2BatchAdapter(
        model, mask_id=MASK, stop_id=STOP, pad_id=PAD, block_cache=False
    )
    gen = torch.Generator().manual_seed(1)
    prompts = [torch.randint(0, 50, (n,), generator=gen) for n in (7, 30, 41)]
    res = decode_batch(
        adapter,
        prompts,
        64,
        selection="planner",
        finished_rows="keep",
        planner=build_planner("threshold-prefix", tau=1.0),
    )
    for row in res.rows:
        steps = [s for s in row.steps if s.role == "decode"]
        assert steps
        for s in steps:
            assert len(s.chosen) == 1 and s.why == ("forced_leftmost",)
            assert s.chosen[0] == min(s.cand)


def test_names_and_params():
    rule = ThresholdPrefix(0.9)
    assert rule.name == "threshold-prefix" and rule.published_name == "PARD"
    assert rule.params() == {"tau": 0.9}
    assert isinstance(build_planner("threshold-prefix", tau=0.9), Planner)
    with pytest.raises(ValueError, match="tau"):
        build_planner("threshold-prefix")


def test_decode_batch_with_threshold_prefix_runs():
    model = StubV2BatchModel(seed=1, stop_rate=0.0)
    adapter = FastDLLMv2BatchAdapter(
        model, mask_id=MASK, stop_id=STOP, pad_id=PAD, block_cache=False
    )
    gen = torch.Generator().manual_seed(0)
    prompts = [torch.randint(0, 50, (n,), generator=gen) for n in (5, 32, 40)]
    res = decode_batch(
        adapter,
        prompts,
        64,
        selection="planner",
        finished_rows="keep",
        planner=build_planner("threshold-prefix", tau=0.9),
    )
    for row in res.rows:
        steps = [s for s in row.steps if s.role == "decode"]
        assert steps and row.counters.nfe_decode == len(steps)
        assert all(s.requested is None for s in steps)
