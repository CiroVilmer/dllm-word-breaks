import pytest
import torch

from dllm_planners.decoding.planners.count import ScheduledTopK
from dllm_planners.decoding.planners.grouping import CoReveal
from dllm_planners.decoding.planners.planner import Planner, build_planner
from dllm_planners.decoding.types import Counters, DecodeState
from tests.unit.test_planners import Tripwire, make_state, make_view


def test_follows_the_library_schedule_step_by_step():
    # n_masked=10, steps=4 gives the schedule (2, 3, 2, 3): candidates left before each step
    # are 10, 8, 5, 3 (see tests/unit/test_schedules.py).
    planner = build_planner("top-k-schedule", steps=4, n_masked=10)
    for n_candidates, k in {10: 2, 8: 3, 5: 2, 3: 3}.items():
        view = make_view([0.1 + 0.01 * i for i in range(n_candidates)])  # last = most confident
        sel = planner.select(view, make_state())
        assert sel.positions == tuple(range(10 + n_candidates - k, 10 + n_candidates))
        assert sel.why == ("topk",) * k


def test_refuses_a_candidate_count_that_is_not_a_step():
    planner = build_planner("top-k-schedule", steps=4, n_masked=10)
    with pytest.raises(ValueError, match="not a step of the schedule"):
        planner.select(make_view([0.5] * 9), make_state())


@pytest.mark.parametrize("seed", range(3))
def test_one_token_per_step_equals_topk_1(seed):
    torch.manual_seed(seed)
    scheduled = build_planner("top-k-schedule", steps=8, n_masked=8)
    for n_candidates in range(8, 0, -1):
        view = make_view(torch.rand(n_candidates).tolist())
        assert (
            scheduled.select(view, make_state()).positions
            == build_planner("top-k", k=1).select(view, make_state()).positions
        )


def test_ties_are_resolved_like_torch_topk_on_the_canvas_vector():
    conf = [0.5, 0.5, 0.5, 0.25, 0.5, 0.5, 0.1, 0.5, 0.5, 0.5]  # many equal scores
    view = make_view(conf, dtype=torch.bfloat16)
    planner = build_planner("top-k-schedule", steps=5, n_masked=10)  # first step: k = 2
    state = make_state()
    canvas = torch.full((state.tokens.numel(),), -torch.inf, dtype=torch.bfloat16)
    canvas[view.pos] = view.conf
    expected = sorted(torch.topk(canvas, 2).indices.tolist())
    assert list(planner.select(view, state).positions) == expected


def test_is_pure_and_never_touches_the_cache():
    view = make_view([0.1, 0.8, 0.4, 0.95])
    state = make_state(cache=Tripwire())
    tokens_before = state.tokens.clone()
    conf_before = view.conf.clone()
    sel = build_planner("top-k-schedule", steps=2, n_masked=4).select(view, state)
    assert sel.positions == (11, 13)
    assert torch.equal(state.tokens, tokens_before)
    assert torch.equal(view.conf, conf_before)


def test_describe_lists_the_schedule():
    info = build_planner("top-k-schedule", steps=4, n_masked=10).describe()
    assert info["name"] == "top-k-schedule x co-reveal"
    assert info["count"] == {
        "rule": "top-k-schedule",
        "params": {"steps": 4, "n_masked": 10, "schedule": [2, 3, 2, 3]},
    }


def test_validation():
    with pytest.raises(ValueError, match="steps"):
        ScheduledTopK(steps=0, n_masked=4)
    with pytest.raises(ValueError, match="n_masked"):
        ScheduledTopK(steps=2, n_masked=0)
    with pytest.raises(ValueError, match="needs steps and n_masked"):
        build_planner("top-k-schedule", steps=2)


def block_state(prompt_len, n_new):
    return DecodeState(
        tokens=torch.zeros(prompt_len + n_new, dtype=torch.long),
        prompt_len=prompt_len,
        cache=None,
        counters=Counters(),
    )


def test_blocks_restart_the_schedule_in_every_block():
    # 10 slots, blocks of 4 -> widths 4, 4, 2; steps=6 -> ceil(6 / 3) = 2 per block:
    # schedules (2, 2), (2, 2), (1, 1)
    rule = ScheduledTopK(steps=6, n_masked=10, block_size=4)
    assert rule.n_blocks == 3 and rule.steps_per_block == 2
    assert [rule.block_schedule(b) for b in range(3)] == [(2, 2), (2, 2), (1, 1)]
    planner = Planner(grouping=CoReveal(), count=rule)
    state = block_state(prompt_len=10, n_new=10)
    for first_pos, n_candidates, expected_k in [(10, 4, 2), (12, 2, 2), (14, 4, 2), (18, 2, 1)]:
        view = make_view([0.1 + 0.01 * i for i in range(n_candidates)], first_pos=first_pos)
        assert len(planner.select(view, state).positions) == expected_k


def test_blocks_derive_the_block_from_the_candidates_not_from_history():
    rule = ScheduledTopK(steps=8, n_masked=8, block_size=4)  # one token per step in each block
    state = block_state(prompt_len=10, n_new=8)
    view = make_view([0.9, 0.1, 0.2], first_pos=15)  # 3 masks left in the second block
    assert rule.k_for(3, rule._block_of(view, state)) == 1
    assert Planner(grouping=CoReveal(), count=rule).select(view, state).positions == (15,)


def test_blocks_refuse_a_canvas_that_is_not_opened_up_front():
    rule = ScheduledTopK(steps=8, n_masked=8, block_size=4)
    with pytest.raises(ValueError, match="opened up front"):
        Planner(grouping=CoReveal(), count=rule).select(
            make_view([0.5] * 4), block_state(prompt_len=10, n_new=4)
        )


def test_block_size_is_validated_and_reported():
    with pytest.raises(ValueError, match="block_size"):
        ScheduledTopK(steps=4, n_masked=8, block_size=0)
    params = build_planner("top-k-schedule", steps=6, n_masked=10, block_size=4).count.params()
    assert params["block_size"] == 4 and params["steps_per_block"] == 2
    assert params["block_schedules"] == [[2, 2], [2, 2], [1, 1]]
    assert "block_size" not in ScheduledTopK(steps=4, n_masked=8).params()
