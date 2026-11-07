"""The batched decode loop for Fast-dLLM v2 (`decode_batch`): it owns every forward and counter of
a batched call, the way `loop.decode` does at batch 1.

The control flow is the official `batch_sample` [sourced: NVlabs/Fast-dLLM
`v2/generation_functions.py` @ a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b, lines 33-168; "gf"],
transcribed statement by statement, with each `self.forward` replaced by the matching
`FastDLLMv2BatchAdapter` primitive: prefill (gf:36-55), block loop with the global `num_blocks`
(gf:33, 59-71), sub-block loop with the refresh rule (gf:96-112), the threshold selection
(gf:113-123, verbatim), finished flags (gf:125-126), commit (gf:73-87) and row removal (gf:142-157).
Token equality with that code on the CPU stub is tested in
`tests/oracle/test_batch_loop_vs_official.py` [measured on the stub only; real weights: GPU test
`tests/gpu/test_batch_v2_gpu.py`, human-run, not run yet].

Deliberate differences, each marked `# DIFF:` below:
1. The prefill forward runs only when `min_len > 32` (as gf:36) and is counted then.
2. When every row finishes inside block 0 with `min_len <= 32` no commit runs, the prefix cache
   is still `None`, and gf:153 would crash; the loop skips the cache row selection instead.
3. If the block loop never runs (`start_block_idx >= num_blocks`) gf reads an undefined `x_t`;
   the loop returns the canvas as it is.
4. Output of a row: cut at `max_new_tokens` counted from its own prompt length, before a mask
   (never a generated token), and after the first stop id. The official rows can run past the
   cap because `num_blocks` is global (gf:33).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Literal

import torch

from dllm_planners.decoding.batch_records import BatchDecodeResult, RowStats
from dllm_planners.decoding.planners.planner import Planner
from dllm_planners.decoding.records import DecodeResult
from dllm_planners.decoding.types import ROLE_COMMIT, ROLE_DECODE, ROLE_PREFILL, Counters
from dllm_planners.models.fast_dllm_v2 import BLOCK
from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter


def _now(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _cut(row: list[int], prompt_len: int, max_new_tokens: int, mask_id: int, stop_id: int):
    gen = row[prompt_len:][:max_new_tokens]
    if mask_id in gen:  # DIFF 3/4: a mask is never a generated token
        gen = gen[: gen.index(mask_id)]
    stopped = stop_id in gen
    if stopped:
        gen = gen[: gen.index(stop_id) + 1]
    return tuple(row[:prompt_len] + gen), stopped


@torch.no_grad()
def decode_batch(
    adapter: FastDLLMv2BatchAdapter,
    prompts: Sequence[torch.Tensor],
    max_new_tokens: int,
    *,
    selection: Literal["threshold", "planner"],
    tau: float | None = None,
    planner: Planner | None = None,
    finished_rows: Literal["keep", "drop"] = "keep",
    record_steps: bool = True,
) -> BatchDecodeResult:
    """Decode `prompts` together with the official Fast-dLLM v2 batched schedule.

    Prompts are right-padded with `mask_id` (the gf caller, `v2/eval.py` L228-246). `seq_len`,
    `min_len` and the global `num_blocks` (gf:33) are computed here. The sub-block cache is used
    only when `adapter.block_cache` is set. `selection="threshold"` is the official vectorized
    rule with threshold `tau`; `steps` stay empty on that path (`record_steps` applies to the
    planner path). Rows of the result come in input order."""
    del record_steps  # used by the planner path (Task 4)
    if selection == "planner":
        raise NotImplementedError("selection='planner' is not implemented yet")
    if selection != "threshold":
        raise ValueError(f"unknown selection {selection!r}")
    if tau is None:
        raise ValueError("selection='threshold' needs tau")
    if finished_rows == "keep":
        raise NotImplementedError("finished_rows='keep' is not implemented yet")
    if finished_rows != "drop":
        raise ValueError(f"unknown finished_rows {finished_rows!r}")
    if not prompts:
        raise ValueError("prompts is empty")

    mask_id = adapter.mask_id
    stop_token = adapter.stop_id
    pad_token_id = adapter.pad_id
    block_size = BLOCK
    small_block_size = adapter.small_block
    threshold = tau
    use_block_cache = adapter.block_cache
    device = getattr(adapter.model, "device", prompts[0].device)

    batch_size = len(prompts)
    lens = [int(p.numel()) for p in prompts]
    seq_len = torch.tensor(lens, device=device, dtype=torch.long)
    min_len = min(lens)
    input_ids = torch.full((batch_size, max(lens)), mask_id, device=device, dtype=torch.long)
    for r, p in enumerate(prompts):
        input_ids[r, : lens[r]] = p.to(device)
    first_gen_block = seq_len // block_size  # the block holding position seq_len (not mutated)

    # Per original row, on device; one host copy at the end.
    zeros = torch.zeros(batch_size, device=device, dtype=torch.long)
    present, full_act, part_act = zeros.clone(), zeros.clone(), zeros.clone()
    role_prefill, role_commit = zeros.clone(), zeros.clone()
    batch_fwd = 0

    start_wall = _now(device)
    num_blocks = max_new_tokens // block_size + int(seq_len.max().item()) // block_size  # gf:33

    # gf:36-55
    past_key_values, next_token = adapter.prefill(input_ids, min_len=min_len)
    if min_len > block_size:  # DIFF 1: the adapter only runs the prefill forward here
        batch_fwd += 1
        present += 1
        role_prefill += 1
        if next_token is not None:  # min_len % block_size == 0
            predict_sample_idx = seq_len == min_len
            next_token = next_token[predict_sample_idx].unsqueeze(-1)
            if input_ids.shape[1] <= min_len:
                input_ids = torch.cat([input_ids, next_token], dim=1)
            else:
                input_ids[predict_sample_idx, min_len] = next_token.squeeze(dim=-1)

    seq_block_idx = seq_len // block_size
    finished_flag = torch.zeros((batch_size), device=device, dtype=torch.bool)

    start_block_idx = min_len // block_size
    num_small_blocks = block_size // small_block_size

    sample_indices = torch.arange(batch_size, device=device)
    finished_samples: dict[int, torch.Tensor] = {}
    x_t = input_ids  # DIFF 3: defined even if the block loop never runs
    for block_idx in range(start_block_idx, num_blocks):
        if finished_flag.all():
            break
        if (seq_block_idx == block_idx).all():
            x_init = mask_id * torch.ones(
                (input_ids.shape[0], block_size - input_ids.shape[1] % block_size),
                device=device,
                dtype=torch.long,
            )
            x_init = torch.cat([input_ids, x_init], dim=1)
            input_ids = x_init
        else:
            x_init = input_ids[:, : (block_idx + 1) * block_size]

        x_init[finished_flag, -block_size:] = pad_token_id
        x_t = x_init.clone()
        block_past_key_values = None
        while True:
            mask_idx = x_t[:, -block_size:] == mask_id
            if mask_idx.sum() == 0:
                for sample_idx in range(x_t.shape[0]):
                    if (
                        finished_flag[sample_idx]
                        and seq_len[sample_idx] < (block_idx + 1) * block_size
                    ):
                        stop_token_idx = x_t[sample_idx, seq_len[sample_idx] :] == stop_token
                        stop_token_idx = stop_token_idx.nonzero()[0][0]
                        x_t[sample_idx, seq_len[sample_idx] + stop_token_idx + 1 :] = pad_token_id
                if finished_flag.all():
                    break
                past_key_values, next_token = adapter.commit(x_t[:, -block_size:], past_key_values)
                batch_fwd += 1
                present[sample_indices] += 1
                before_gen = first_gen_block[sample_indices] > block_idx
                role_prefill[sample_indices] += before_gen.long()
                role_commit[sample_indices] += (~before_gen & ~finished_flag).long()
                next_token = next_token.unsqueeze(-1)
                next_token[finished_flag] = pad_token_id
                x_t = torch.cat([x_t, next_token], dim=1)
                break

            for small_block_idx in range(num_small_blocks):
                small_block_start_idx = small_block_idx * small_block_size
                small_block_end_idx = small_block_start_idx + small_block_size

                start = -block_size + small_block_start_idx
                end = (
                    None if block_size == small_block_end_idx else -block_size + small_block_end_idx
                )
                while True:
                    mask_idx = x_t[:, -block_size:] == mask_id
                    if mask_idx[:, start:end].sum() == 0:
                        break

                    active = mask_idx[:, start:end].any(dim=1).long()
                    batch_fwd += 1
                    present[sample_indices] += 1
                    if use_block_cache:
                        if (
                            block_past_key_values is None
                            or (x_t[:, -block_size + small_block_start_idx] == mask_id).any()
                        ):
                            logits, block_past_key_values = adapter.forward_full(
                                x_t[:, -block_size:], past_key_values
                            )
                            logits = logits[:, start:end]
                            full_act[sample_indices] += active
                        else:
                            logits = adapter.forward_partial(
                                x_t[:, start:end],
                                past_key_values,
                                block_past_key_values,
                                small_block_start_idx,
                            )
                            part_act[sample_indices] += active
                    else:
                        logits, _ = adapter.forward_full(x_t[:, -block_size:], past_key_values)
                        logits = logits[:, start:end]
                        full_act[sample_indices] += active
                    # sample_with_top_p at temperature 0 (modeling.py L834-841)
                    p_1t = torch.softmax(logits, dim=-1)
                    x_1 = p_1t.argmax(dim=-1)
                    # gf:116-123, verbatim
                    x1_p = torch.squeeze(
                        torch.gather(p_1t, dim=-1, index=torch.unsqueeze(x_1, -1)), -1
                    )
                    x1_p = torch.where(mask_idx[:, start:end], x1_p, -torch.inf)

                    unmask_idx = x1_p > threshold
                    max_prob_idx = x1_p.argmax(dim=-1)
                    unmask_idx[torch.arange(x_1.shape[0]), max_prob_idx] = True
                    unmask_idx = unmask_idx & mask_idx[:, start:end]

                    x_t[:, start:end][unmask_idx] = x_1[unmask_idx]

                    finished_row_flags = ((x_1 == stop_token) & unmask_idx).any(dim=1)
                    finished_flag = finished_flag | finished_row_flags

        # gf:130-141
        if input_ids.shape[1] == x_t.shape[1]:
            input_ids = x_t
        else:
            input_ids[:, : (block_idx + 1) * block_size] = x_t[:, :-1]
            if (seq_block_idx == block_idx).all():
                input_ids = torch.cat([input_ids, x_t[:, -1:]], dim=1)
            else:
                if input_ids.shape[1] <= (block_idx + 1) * block_size:
                    input_ids = x_t
                else:
                    input_ids[seq_block_idx == block_idx, (block_idx + 1) * block_size] = x_t[
                        seq_block_idx == block_idx, (block_idx + 1) * block_size
                    ]
        seq_block_idx[seq_block_idx == block_idx] = block_idx + 1
        # gf:142-157
        if finished_flag.any():
            for sample_idx in range(x_t.shape[0]):
                if finished_flag[sample_idx]:
                    original_idx = sample_indices[sample_idx].item()
                    finished_samples[original_idx] = (
                        x_t[sample_idx : sample_idx + 1].clone().squeeze(dim=0)
                    )
            sample_indices = sample_indices[~finished_flag]
            input_ids = input_ids[~finished_flag]
            seq_block_idx = seq_block_idx[~finished_flag]
            seq_len = seq_len[~finished_flag]
            x_t = x_t[~finished_flag]
            if past_key_values is not None:  # DIFF 2: None when all rows stopped in block 0
                past_key_values = adapter.select_rows(past_key_values, ~finished_flag)
            finished_flag = finished_flag[~finished_flag]

    # gf:160-164: rows not finished when num_blocks ran out
    for sample_idx in range(x_t.shape[0]):
        original_idx = sample_indices[sample_idx].item()
        finished_samples[original_idx] = x_t[sample_idx : sample_idx + 1].clone().squeeze(dim=0)
    assert len(finished_samples) == batch_size

    counts = torch.stack([present, full_act, part_act, role_prefill, role_commit]).tolist()
    wall_s = _now(device) - start_wall

    rows: list[DecodeResult] = []
    stats: list[RowStats] = []
    for r in range(batch_size):
        n_present, n_full, n_part, n_pre, n_commit = (c[r] for c in counts)
        by_role = {ROLE_PREFILL: n_pre, ROLE_DECODE: n_full + n_part, ROLE_COMMIT: n_commit}
        canvas = finished_samples[r].cpu()
        output_ids, stopped = _cut(canvas.tolist(), lens[r], max_new_tokens, mask_id, stop_token)
        rows.append(
            DecodeResult(
                tokens=canvas,
                output_ids=output_ids,
                prompt_len=lens[r],
                steps=(),
                counters=Counters(dict(by_role)),
                wall_s=wall_s,
                stopped_by="stop_token" if stopped else "length",
            )
        )
        stats.append(
            RowStats(
                batch_fwd=batch_fwd,
                row_present_fwd=n_present,
                row_active_fwd=n_full + n_part,
                row_full_fwd=n_full,
                row_partial_fwd=n_part,
                nfe_by_role=by_role,
            )
        )
    return BatchDecodeResult(
        rows=tuple(rows),
        stats=tuple(stats),
        batch_fwd=batch_fwd,
        wall_s=wall_s,
        finished_rows=finished_rows,
        batch_size=batch_size,
    )
