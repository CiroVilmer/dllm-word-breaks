import pytest
import torch

from dllm_planners.decoding.planners.count import Threshold, TopK
from dllm_planners.decoding.planners.grouping import CoReveal
from dllm_planners.decoding.planners.planner import Planner, build_planner
from dllm_planners.decoding.types import Counters, DecodeState, ForwardCost, StepView


def make_view(conf, dtype=torch.float32, first_pos=10):
    conf_t = torch.tensor(conf, dtype=dtype)
    n = len(conf)
    return StepView(
        pos=torch.arange(first_pos, first_pos + n),
        tok=torch.arange(n) + 100,
        conf=conf_t,
        entropy=torch.zeros(n),
        top_ids=torch.zeros(n, 5, dtype=torch.long),
        top_p=torch.zeros(n, 5),
        cost=ForwardCost(q_tokens=8, n_ctx=8, n_logit_pos=n),
    )


def make_state(cache=None):
    return DecodeState(
        tokens=torch.zeros(30, dtype=torch.long), prompt_len=10, cache=cache, counters=Counters()
    )


class Tripwire:
    """Stands in for the adapter cache: any access means the planner touched model internals.

    Planners never receive the adapter, so this is the equivalent of a fake adapter that raises
    when called from a planner: the only route from a planner to the model is `state.cache`."""

    def __getattribute__(self, name):
        raise AssertionError(f"planner touched cache.{name}")


def test_topk_picks_the_k_most_confident_in_position_order():
    sel = build_planner("top-k", k=2).select(make_view([0.2, 0.9, 0.5, 0.7]), make_state())
    assert sel.positions == (11, 13)
    assert sel.why == ("topk", "topk")
    assert sel.units == ((11,), (13,))


def test_topk_never_returns_more_than_the_candidates():
    sel = build_planner("top-k", k=10).select(make_view([0.2, 0.9, 0.5]), make_state())
    assert sel.positions == (10, 11, 12)


def test_topk_rejects_k_below_one():
    with pytest.raises(ValueError):
        TopK(0)


def test_threshold_is_strict_and_forces_the_best():
    view = make_view([0.5, 0.9, 0.5])
    sel = build_planner("threshold", tau=0.9).select(view, make_state())
    assert sel.positions == (11,)
    assert sel.why == ("forced_min",)


def test_threshold_takes_everything_above_tau():
    sel = build_planner("threshold", tau=0.9).select(make_view([0.95, 0.97, 0.2]), make_state())
    assert sel.positions == (10, 11)
    assert sel.why == ("gt_tau", "gt_tau")


def test_threshold_forced_best_breaks_ties_to_the_lowest_position():
    sel = build_planner("threshold", tau=0.9).select(make_view([0.3, 0.3, 0.1]), make_state())
    assert sel.positions == (10,)


def test_threshold_mixes_above_tau_and_forced_best_without_duplicates():
    sel = build_planner("threshold", tau=0.5).select(make_view([0.6, 0.4, 0.45]), make_state())
    assert sel.positions == (10,)
    assert sel.why == ("gt_tau",)


def test_threshold_compares_in_the_confidence_dtype():
    # Measured with torch 2.9.1 on CPU while writing this plan: bf16(0.30078125) > 0.3 is False
    # because the Python scalar is rounded into bf16. A planner that upcast conf to float32 (or
    # to Python floats) would flip this. See modeling.py L810 (x1_p is a bf16/fp16 tensor).
    conf = torch.tensor([0.30078125, 0.1], dtype=torch.bfloat16)
    assert not bool((conf[0] > 0.3).item())
    view = make_view([0.0, 0.0], dtype=torch.bfloat16)
    view = StepView(**{**view.__dict__, "conf": conf})
    sel = build_planner("threshold", tau=0.3).select(view, make_state())
    assert sel.why == ("forced_min",)


def test_planner_is_pure_and_never_touches_the_cache():
    view = make_view([0.1, 0.8, 0.4, 0.95])
    state = make_state(cache=Tripwire())
    tokens_before = state.tokens.clone()
    conf_before = view.conf.clone()
    pos_before = view.pos.clone()
    for planner in (build_planner("top-k", k=2), build_planner("threshold", tau=0.5)):
        sel = planner.select(view, state)
        assert len(sel.positions) >= 1
        assert set(sel.positions) <= set(view.pos.tolist())
        assert list(sel.positions) == sorted(sel.positions)
        assert len(set(sel.positions)) == len(sel.positions)
    assert torch.equal(state.tokens, tokens_before)
    assert torch.equal(view.conf, conf_before)
    assert torch.equal(view.pos, pos_before)


@pytest.mark.parametrize("seed", range(5))
def test_k1_identity_topk_and_threshold_above_one_agree(seed):
    torch.manual_seed(seed)
    view = make_view(torch.rand(8).tolist())
    a = build_planner("top-k", k=1).select(view, make_state())
    b = build_planner("threshold", tau=2.0).select(view, make_state())
    assert a.positions == b.positions


def test_planner_rejects_empty_candidates():
    with pytest.raises(ValueError, match="no candidates"):
        build_planner("top-k", k=1).select(make_view([]), make_state())


def test_build_planner_aliases_and_validation():
    assert build_planner("topk", k=3).name == "top-k x co-reveal"
    assert build_planner("threshold", tau=0.9).name == "threshold x co-reveal"
    with pytest.raises(ValueError, match="needs k"):
        build_planner("top-k")
    with pytest.raises(ValueError, match="needs tau"):
        build_planner("threshold")
    with pytest.raises(ValueError, match="unknown count rule"):
        build_planner("factor", k=1)
    with pytest.raises(ValueError, match="grouping"):
        build_planner("top-k", "word-serial", k=1)


def test_describe_lists_rules_and_parameters():
    info = build_planner("threshold", tau=0.9).describe()
    assert info == {
        "name": "threshold x co-reveal",
        "count": {"rule": "threshold", "params": {"tau": 0.9}},
        "grouping": {"rule": "co-reveal", "params": {}},
    }
    assert Threshold(0.5).params() == {"tau": 0.5}
    assert TopK(3).params() == {"k": 3}


def test_co_reveal_makes_one_unit_per_position():
    view = make_view([0.2, 0.9, 0.5])
    units = CoReveal().units(view, make_state())
    assert units.members == ((0,), (1,), (2,))
    assert torch.equal(units.score, view.conf)
    assert isinstance(Planner(CoReveal(), TopK(1)), Planner)
