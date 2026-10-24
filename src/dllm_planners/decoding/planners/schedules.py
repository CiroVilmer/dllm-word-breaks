"""Per-step reveal counts for count rules that follow a precomputed schedule."""

from __future__ import annotations

from functools import lru_cache

import torch


@lru_cache(maxsize=256)
def linear_transfer_schedule(n_masked: int, steps: int) -> tuple[int, ...]:
    """How many positions the dLLM library's MDLMSampler reveals at each forward, for one block of
    `n_masked` masks and `steps` nominal steps, with its default `LinearAlphaScheduler` and
    `stochastic_transfer=False`. Zero entries are dropped, so `len(result)` is the number of
    forwards the sampler runs and `sum(result) == n_masked`.

    Port of `get_num_transfer_tokens` (Apache-2.0, https://github.com/ZHZisZZ/dllm, commit
    ca176752fbceec49c6b4777a2c18ae88e4eb10ed, dllm/core/samplers/utils.py L6-L69) for batch size 1
    and the linear scheduler. The sampler calls it once per block with the block's mask count and
    `ceil(steps / num_blocks)` steps, then runs one forward per entry
    [sourced: mdlm.py L129-L131, L149-L161 of the same commit]; with one block that is `steps`.

    The float32 and float64 operations are kept on purpose so the rounding is the same;
    `tests/unit/test_schedules.py` checks it against the verbatim copy in
    `tests/support/official_mdlm.py` (identical on the 12 x 14 grid of that test, and on 69 x 79
    masks and steps when the plan was written). For the linear scheduler the step with
    `steps - j` steps left reveals `round(remaining / (steps - j))` positions [derived]."""
    if n_masked < 1:
        raise ValueError(f"n_masked must be >= 1, got {n_masked}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    remaining = n_masked
    counts: list[int] = []
    for j in range(steps):
        s = (steps - 1 - j) / steps
        t = (steps - j) / steps
        s_t = torch.tensor(s, dtype=torch.float32)
        t_t = torch.tensor(t, dtype=torch.float32)
        reverse_mask_prob = ((1 - (1 - s_t)) / (1 - (1 - t_t))).item()
        expected = torch.tensor(remaining, dtype=torch.float64) * (1 - reverse_mask_prob)
        count = min(int(torch.round(expected)), remaining)
        remaining -= count
        if count > 0:
            counts.append(count)
        if remaining == 0:
            break
    return tuple(counts)


def dream_transfer_count(
    n_masked_now: int,
    step: int,
    steps: int,
    eps: float = 1e-3,
    device: torch.device | str = "cpu",
) -> int:
    """How many positions Dream's official sampler reveals at forward `step` (0-based) of `steps`,
    with `n_masked_now` masks left. It may be 0: those forwards reveal nothing; the last step
    reveals everything left.

    The official expression for batch size 1 [sourced: generation_utils.py L405, L436-L437 of
    Dream-org/Dream-v0-Instruct-7B at revision 05334cb9faaf763692dcf9d8737c642be2b2a6ae,
    Apache-2.0]: `timesteps = torch.linspace(1, eps, steps + 1)`,
    `num_mask_token = mask_index.sum() / 1` (a float32 tensor), then
    `int(num_mask_token * (1 - s / t))` with `t, s = timesteps[i], timesteps[i+1]`.
    The tensor ops and dtypes are kept, on the sampler's device, so the truncation is the same."""
    if not 0 <= step < steps:
        raise ValueError(f"step must be in [0, {steps}), got {step}")
    if step == steps - 1:
        return n_masked_now
    timesteps = torch.linspace(1, eps, steps + 1, device=device)
    t, s = timesteps[step], timesteps[step + 1]
    num_mask_token = torch.tensor(n_masked_now, dtype=torch.int64, device=device) / 1
    return int(num_mask_token * (1 - s / t))
