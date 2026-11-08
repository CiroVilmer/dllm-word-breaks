"""Task 5: the PARD count rule `threshold-prefix` (2607.24306 §4 Eq. 2, §5.2)."""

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
        view = view.__class__(**{**view.__dict__, "pos": torch.tensor(pos)})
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
    # 0.9 in fp16 is 0.89990234..., so the python float 0.9 is above it once both are compared
    # as fp16 tensors would give equality: the comparison must stay a tensor op in its dtype.
    conf = torch.tensor([0.9], dtype=torch.float16)
    assert not bool(conf > 0.9)
    assert select([0.9, 0.99], dtype=torch.float16).positions == (10,)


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
    scored = view.__class__(**{**view.__dict__, "score": torch.tensor([0.1, 0.2])})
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
