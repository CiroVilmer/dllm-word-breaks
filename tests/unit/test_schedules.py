import pytest
import torch

from dllm_planners.decoding.planners.count import DreamScheduledTopK
from dllm_planners.decoding.planners.schedules import dream_transfer_count, linear_transfer_schedule
from dllm_planners.decoding.types import Counters, DecodeState, ForwardCost, StepView, Units
from tests.support.official_mdlm import LinearAlphaScheduler, get_num_transfer_tokens


def official(n_masked, steps):
    mask_index = torch.ones(1, n_masked, dtype=torch.bool)
    return get_num_transfer_tokens(mask_index, steps, LinearAlphaScheduler())[0].tolist()


@pytest.mark.parametrize("n_masked", [1, 2, 3, 7, 8, 10, 16, 24, 33, 64, 100, 128])
@pytest.mark.parametrize("steps", [1, 2, 3, 4, 5, 6, 8, 10, 20, 24, 40, 64, 128, 200])
def test_matches_the_verbatim_library_function(n_masked, steps):
    assert list(linear_transfer_schedule(n_masked, steps)) == official(n_masked, steps)


@pytest.mark.parametrize(
    "n_masked,steps,expected",
    [
        (8, 4, (2, 2, 2, 2)),
        (10, 4, (2, 3, 2, 3)),
        (24, 5, (5, 5, 5, 4, 5)),
        (8, 20, (1,) * 8),  # more steps than masks: the empty steps are dropped
        (6, 1, (6,)),
        (16, 16, (1,) * 16),
    ],
)
def test_known_schedules(n_masked, steps, expected):
    assert linear_transfer_schedule(n_masked, steps) == expected


@pytest.mark.parametrize("n_masked,steps", [(10, 4), (33, 7), (64, 24), (5, 50)])
def test_schedule_is_positive_covers_every_mask_and_has_at_most_steps_entries(n_masked, steps):
    schedule = linear_transfer_schedule(n_masked, steps)
    assert all(count >= 1 for count in schedule)
    assert sum(schedule) == n_masked
    assert len(schedule) <= steps


def test_schedule_is_not_the_base_plus_remainder_split_of_the_model_card():
    # The model card's own generate() gives (3, 3, 2, 2) for 10 masks in 4 steps
    # (base = 10 // 4, the first 10 % 4 steps get one more). The library sampler does not.
    assert linear_transfer_schedule(10, 4) != (3, 3, 2, 2)


def test_invalid_arguments():
    with pytest.raises(ValueError, match="n_masked"):
        linear_transfer_schedule(0, 4)
    with pytest.raises(ValueError, match="steps"):
        linear_transfer_schedule(4, 0)


# ---- Dream's schedule (generation_utils.py L405, L436-L437 @ 05334cb9) ----


def official_dream_count(n_masked_now, step, steps, eps=1e-3):
    """The official expression, as written in Dream's _sample for batch size 1."""
    timesteps = torch.linspace(1, eps, steps + 1)
    t, s = timesteps[step], timesteps[step + 1]
    mask_index = torch.ones(1, n_masked_now, dtype=torch.bool)
    num_mask_token = mask_index.sum() / mask_index.shape[0]
    return int(num_mask_token * (1 - s / t)) if step < steps - 1 else int(num_mask_token)


@pytest.mark.parametrize("steps", [1, 7, 64, 128, 256, 512])
def test_dream_transfer_count_matches_the_official_expression(steps):
    for n in range(1, 301, 7):
        for step in sorted({0, 1, steps // 2, steps - 2, steps - 1} & set(range(steps))):
            assert dream_transfer_count(n, step, steps) == official_dream_count(n, step, steps)


@pytest.mark.parametrize("n,steps", [(256, 256), (256, 512), (128, 64), (32, 40), (5, 1)])
def test_a_dream_run_reveals_everything_by_its_last_step(n, steps):
    left = n
    for step in range(steps):
        left -= dream_transfer_count(left, step, steps)
    assert left == 0


def test_dream_schedule_has_empty_steps_with_more_steps_than_tokens():
    left, counts = 256, []
    for step in range(512):
        counts.append(dream_transfer_count(left, step, 512))
        left -= counts[-1]
    assert counts.count(0) > 0 and sum(counts) == 256


def test_dream_schedule_raises_after_last_step():
    rule = DreamScheduledTopK(steps=2, n_masked=4)
    tokens = torch.cat([torch.zeros(3, dtype=torch.long), torch.full((4,), 9)])
    state = DecodeState(
        tokens=tokens, prompt_len=3, cache=None,
        counters=Counters(nfe_by_role={"decode": 2}),
    )  # fmt: skip
    view = StepView(
        pos=torch.arange(3, 7), tok=torch.zeros(4, dtype=torch.long), conf=torch.ones(4),
        entropy=torch.zeros(4), top_ids=torch.zeros(4, 1, dtype=torch.long),
        top_p=torch.zeros(4, 1), cost=ForwardCost(7, 7, 7),
    )  # fmt: skip
    units = Units(members=tuple((i,) for i in range(4)), score=torch.ones(4))
    with pytest.raises(ValueError, match="past its last step"):
        rule.choose(units, view, state)
