import pytest
from pydantic import ValidationError

from dllm_planners.trace.schema import StepRow, TokenRow


def step_row(**overrides):
    row = {
        "schema_version": "trace/0",
        "fwd": 0,
        "role": "prefill",
        "block": None,
        "win": None,
        "n_masked_total": 3,
        "n_masked_win": 0,
        "cand": [],
        "conf": [],
        "entropy": [],
        "top_ids": [],
        "top_p": [],
        "chosen": [5],
        "tok": [7],
        "why": ["forced:prefill_argmax"],
        "chosen_conf": [0.9],
        "chosen_rank": [0],
        "group": None,
        "units": None,
        "cost": {"nfe_total": 1},
    }
    return {**row, **overrides}


def token_row(**overrides):
    row = {
        "pos": 4,
        "id": 7,
        "piece": "s0",
        "reveal_fwd": 0,
        "reveal_group": None,
        "reveal_unit": 0,
        "conf": 0.5,
        "rank": 0,
        "forced": True,
        "word_id_true": None,
        "is_word_start_true": False,
    }
    return {**row, **overrides}


def test_a_prefill_step_with_null_block_group_and_units_is_valid():
    StepRow.model_validate(step_row())


def test_a_window_must_be_a_pair():
    with pytest.raises(ValidationError):
        StepRow.model_validate(step_row(win=[1, 2, 3]))


def test_unknown_keys_are_rejected():
    with pytest.raises(ValidationError):
        StepRow.model_validate(step_row(surprise=1))


def test_char_span_is_optional_and_must_be_a_pair():
    assert TokenRow.model_validate(token_row()).char_span is None
    assert TokenRow.model_validate(token_row(char_span=[0, 2])).char_span == [0, 2]
    with pytest.raises(ValidationError):
        TokenRow.model_validate(token_row(char_span=[0, 2, 4]))


def test_a_token_without_reveal_unit_is_valid_early_trace_0_runs():
    row = token_row()
    del row["reveal_unit"]
    assert TokenRow.model_validate(row).reveal_unit is None
