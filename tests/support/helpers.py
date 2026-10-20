"""Helpers shared by loop, trace and adapter tests."""

import torch

from dllm_planners.decoding.records import DecodeResult


def make_prompt(n: int) -> torch.Tensor:
    """Deterministic prompt ids in 1..29 (never the fake mask id 31 or stop id 30)."""
    return (torch.arange(n) % 29) + 1


def reconstruct_canvas(result: DecodeResult, mask_id: int) -> torch.Tensor:
    """Rebuild the final canvas from the prompt and the reveals recorded in the steps.

    Asserts that no position is revealed twice."""
    canvas = torch.full((len(result.tokens),), mask_id, dtype=result.tokens.dtype)
    canvas[: result.prompt_len] = result.tokens[: result.prompt_len]
    for step in result.steps:
        for pos, tok in zip(step.chosen, step.tok, strict=True):
            assert canvas[pos] == mask_id, f"position {pos} revealed twice"
            canvas[pos] = tok
    return canvas


def expected_canvas_len(prompt_len: int, max_new_tokens: int, block: int = 32) -> int:
    """Final canvas length of the official v2 loop when no stop token appears.

    Derived by reading modeling.py L684-745 (not executed): a prefill that finds
    prompt_len % block == 0 appends one forced token; the first block ends at the next multiple
    of `block`; every later block adds `block`; the last commit appends one forced token."""
    n0 = prompt_len + 1 if (prompt_len > block and prompt_len % block == 0) else prompt_len
    first_end = (n0 // block + 1) * block
    n_blocks = max_new_tokens // block
    return first_end + block * (n_blocks - 1) + 1
