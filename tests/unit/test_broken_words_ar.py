"""An autoregressive run is never the one-token-per-step reference of a paired contrast, and its
bench slug `ar` (with an optional tag) parses."""

import pytest

from dllm_planners.metrics.broken_words import cell_tag, reference_kind


def manifest(paradigm, rule, params, max_new=64):
    return {
        "model": {"paradigm": paradigm},
        "planner": {"count": {"rule": rule, "params": params}},
        "regime": {"max_new_tokens": max_new},
    }


def test_reference_kind_none_for_ar():
    assert reference_kind(manifest("autoregressive", "top-k", {"k": 1})) is None


def test_reference_kind_none_for_ar_even_with_reference_shapes():
    """The paradigm guard wins over the threshold and schedule shapes."""
    assert reference_kind(manifest("autoregressive", "threshold", {"tau": 1.0})) is None
    sched = manifest("autoregressive", "top-k-schedule", {"steps": 64})
    assert reference_kind(sched) is None


def test_reference_kind_dllm_unchanged():
    assert (
        reference_kind(manifest("full-diffusion", "threshold", {"tau": 1.0})) == "threshold tau=1.0"
    )
    assert reference_kind(manifest("full-diffusion", "top-k", {"k": 1})) is None


@pytest.mark.parametrize(
    "setting, tag", [("ar", None), ("ar-greedy", "greedy"), ("tau0.9", None), ("steps32-x", "x")]
)
def test_slug_regex_accepts_ar(setting, tag):
    assert cell_tag(setting) == tag


def test_slug_regex_does_not_take_ar_prefixes():
    assert cell_tag("array") is None
    assert cell_tag("ar2") is None
