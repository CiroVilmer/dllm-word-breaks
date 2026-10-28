"""Pure helpers of the AR-only speed script: statistics, ladder, padding and token counting."""

import pytest
import torch

from dllm_planners.speed.ar import (
    batch_ladder,
    count_new_tokens,
    left_pad,
    summarize_latencies,
    tokens_per_second,
)


def test_summarize_latencies():
    s = summarize_latencies([5, 1, 3, 2, 4])
    assert s["p50"] == pytest.approx(3.0)
    assert s["p90"] == pytest.approx(4.6)
    assert s["mean"] == pytest.approx(3.0)
    assert s["n"] == 5


def test_summarize_single_sample_and_empty():
    s = summarize_latencies([2.0])
    assert s["p50"] == s["p90"] == 2.0
    with pytest.raises(ValueError):
        summarize_latencies([])


def test_tokens_per_second():
    assert tokens_per_second(100, 4.0) == 25.0
    with pytest.raises(ValueError):
        tokens_per_second(1, 0.0)


def test_batch_ladder():
    assert batch_ladder(8) == [1, 2, 4, 8]
    assert batch_ladder(1) == [1]
    assert batch_ladder(6) == [1, 2, 4]
    with pytest.raises(ValueError):
        batch_ladder(0)


def test_left_pad_and_mask():
    ids, mask = left_pad([torch.tensor([7, 8, 9]), torch.tensor([4])], pad_id=0)
    assert ids.tolist() == [[7, 8, 9], [0, 0, 4]]
    assert mask.tolist() == [[1, 1, 1], [0, 0, 1]]


def test_count_new_tokens_stops_and_pad_equal_to_stop():
    # pad id (9) equals a stop id: rows after the first stop are padding and must not count
    new = torch.tensor([[3, 9, 9, 9], [3, 4, 5, 6], [9, 9, 9, 9]])
    assert count_new_tokens(new, (9,), fixed_length=False) == [2, 4, 1]


def test_count_new_tokens_fixed_length_ignores_stops():
    new = torch.tensor([[3, 9, 9, 9], [3, 4, 5, 6]])
    assert count_new_tokens(new, (9,), fixed_length=True) == [4, 4]
