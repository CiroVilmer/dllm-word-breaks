"""Diagnostics for confidence ties, shared by the oracle and the GPU parity tests."""

from dllm_planners.decoding.records import DecodeResult


def boundary_ties(result: DecodeResult) -> int:
    """Decode steps where the k-th and (k+1)-th best candidate confidences are equal.

    These are the steps where which positions a top-k keeps depends on how ties are broken."""
    ties = 0
    for step in result.steps:
        k = len(step.chosen)
        if k < len(step.cand):
            ranked = sorted(step.conf, reverse=True)
            ties += ranked[k - 1] == ranked[k]
    return ties
