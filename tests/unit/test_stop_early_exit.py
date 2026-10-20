import torch

from dllm_planners.decoding.stop import StopPolicy

MASK = 99
STOP = 7


def test_early_exit_is_on_by_default():
    assert StopPolicy(stop_ids=(STOP,), mask_id=MASK).early_exit is True


def test_early_exit_off_never_settles_but_still_sees_and_truncates_at_a_stop_token():
    tokens = torch.tensor([5, 6, STOP, MASK])
    early = StopPolicy(stop_ids=(STOP,), mask_id=MASK)
    never = StopPolicy(stop_ids=(STOP,), mask_id=MASK, early_exit=False)
    assert early.settled(tokens, 0)
    assert not never.settled(tokens, 0)
    assert never.any_stop(tokens, 0)
    assert never.truncate(tokens, 1).tolist() == [5, 6, STOP]
