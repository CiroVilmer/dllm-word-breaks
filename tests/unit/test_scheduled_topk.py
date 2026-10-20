import pytest
import torch

from dllm_planners.decoding.planners.count import ScheduledTopK
from dllm_planners.decoding.planners.planner import build_planner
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
