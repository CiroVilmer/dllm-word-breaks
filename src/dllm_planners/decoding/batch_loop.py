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
3. If the block loop would never run (`start_block_idx >= num_blocks`, i.e. `max_new_tokens < 32`
   with every prompt in one block) gf reads an undefined `x_t`; the loop raises `ValueError`.
4. Output of a row: cut at `max_new_tokens` counted from its own prompt length, before a mask
   (never a generated token), and after the first stop id. The official rows can run past the
   cap because `num_blocks` is global (gf:33).
5. Selection `planner` (per row) replaces gf:113-123: for every active row one `StepView` is built
   from that row's sub-block logits, the way `FastDLLMv2Adapter.forward_window` builds it, and
   `planner.select` decides the reveals, checked as in `loop._run_window`.
6. Finished rows `keep` (the default) never drops a row: a settled row is inert until the batch
   ends.

Settled, capped and active (rulings after the Task 3 review and Task 4 fix round 1). A row is
*settled* once its first stop id after its own prompt is revealed with no mask before it: the same
rule as `StopPolicy.settled`, which `loop.decode` uses at batch 1. It is re-evaluated after the
prefill and commit forced tokens (at the next block opening) and after every decode reveal. A row
is *capped* once every slot of `[n, n + max_new_tokens)` is revealed: the global `num_blocks`
(gf:33) runs short-prompt rows past their own cap, and those slots are cut from the output. A row
is *active* in a decode forward only if it has a mask inside its cap in the active sub-block and
is not settled; only active forwards count as `decode`, and the planner is called only for active
rows. A commit counts as the row's `commit` only if the row was not settled before it and the
block holds a slot inside the cap. Two schedules therefore coexist:
- gf's `finished_flag` (a stop revealed by a decode step) drives the schedule only for
  `selection="threshold"` with `drop`, so that this mode stays token-identical to gf (check a): a
  settled or capped row keeps decoding its leftover masks there, in forwards that are not active.
- In every other mode a row that is settled or capped turns inert at that moment: its masks in
  the current block become the pad id, and so do the masks of its later blocks when they open
  (and a settled row's commit token). It then never triggers the refresh (`.any()`, gf:102) nor
  holds back the sub-block exit (gf:98). The batch ends when every row is settled or past its
  cap; `drop` removes such rows at the end of the block (gf:142-157), `keep` never removes them.
  Slots past the cap stay masks until the row is capped, so the in-cap tokens see the same fed
  block as in gf.

Consequence [measured on the stub, `tests/integration/test_batch_loop_planner.py`]: with the
sub-block cache, a row's leftover masks under gf's drop change which forward (full refresh or
partial) the other rows get, so their tokens can differ from `keep` and from planner + `drop`
(e.g. prompt seed 30, stop rate 0.02: rows 2 and 4 differ). Without the block cache rows are
independent and all modes give the same tokens. Whether the same holds on real weights is a
hypothesis (the mechanism is the same).

A sub-block iteration that changes nothing in any row (e.g. the model predicts the mask id) raises
`RuntimeError` instead of looping forever, unless a count rule allows empty steps.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

import torch

from dllm_planners.decoding.batch_records import BatchDecodeResult, RowStats
from dllm_planners.decoding.loop import _decode_record, _Run
from dllm_planners.decoding.protocols import Planner
from dllm_planners.decoding.records import DecodeResult
from dllm_planners.decoding.types import (
    ROLE_COMMIT,
    ROLE_DECODE,
    ROLE_PREFILL,
    Counters,
    DecodeState,
    ForwardCost,
    Selection,
    StepView,
    Window,
)
from dllm_planners.models.fast_dllm_v2 import BLOCK
from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter


def _now(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _cut(row: list[int], prompt_len: int, max_new_tokens: int, mask_id: int, stop_id: int):
    gen = row[prompt_len:][:max_new_tokens]
    if mask_id in gen:  # DIFF 4: a mask is never a generated token
        gen = gen[: gen.index(mask_id)]
    stopped = stop_id in gen
    if stopped:
        gen = gen[: gen.index(stop_id) + 1]
    return tuple(row[:prompt_len] + gen), stopped


def _settled(x: torch.Tensor, seq_len: torch.Tensor, mask_id: int, stop_id: int) -> torch.Tensor:
    """`[B]` bool: the row's first stop id at or after its own `seq_len` is revealed and no mask
    lies between `seq_len` and it (`StopPolicy.settled` per row, on device)."""
    pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
    gen = pos >= seq_len.unsqueeze(1)
    is_stop = (x == stop_id) & gen
    has_stop = is_stop.any(dim=1)
    first = torch.where(has_stop, is_stop.long().argmax(dim=1), x.shape[1])
    mask_before = gen & (pos < first.unsqueeze(1)) & (x == mask_id)
    return has_stop & ~mask_before.any(dim=1)


def _capped(x: torch.Tensor, seq_len: torch.Tensor, cap_end: torch.Tensor, mask_id: int):
    """`[B]` bool: the canvas reaches the row's cap (`seq_len + max_new_tokens`) and no mask is
    left in `[seq_len, cap)`: every slot the row can output is revealed."""
    pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
    region = (pos >= seq_len.unsqueeze(1)) & (pos < cap_end.unsqueeze(1))
    return (cap_end <= x.shape[1]) & ~(region & (x == mask_id)).any(dim=1)


def _pad_masks(x_block: torch.Tensor, rows: torch.Tensor, mask_id: int, pad_id: int) -> None:
    """In place: the masks of `rows` in `x_block` become `pad_id` (a settled row turns inert)."""
    x_block[rows.unsqueeze(1) & (x_block == mask_id)] = pad_id


def _row_view(
    probs: torch.Tensor,
    x1: torch.Tensor,
    x1_p: torch.Tensor,
    mask_row: torch.Tensor,
    sub_start: int,
    cost: ForwardCost,
) -> StepView:
    """One row's `StepView`, built as `FastDLLMv2Adapter.forward_window` builds it: argmax `tok`,
    `conf` in the softmax dtype, `entropy` and `top_ids`/`top_p` (K = 5) over the candidates in
    float32. `probs` is `[sub, V]`; candidates are the masked slots, ascending, at the absolute
    positions `sub_start + j` of the row's own canvas."""
    cand = torch.nonzero(mask_row).flatten()
    cand_probs = probs[cand].float()
    top_p, top_ids = torch.topk(cand_probs, min(TOP_K, cand_probs.shape[-1]), dim=-1)
    entropy = -(cand_probs * torch.log(cand_probs.clamp_min(1e-30))).sum(dim=-1)
    return StepView(
        pos=cand + sub_start,
        tok=x1[cand],
        conf=x1_p[cand],
        entropy=entropy,
        top_ids=top_ids,
        top_p=top_p,
        cost=cost,
    )


def _check_selection(sel: Selection, cand: list[int]) -> None:
    """The checks `loop._run_window` makes on every selection."""
    if not sel.positions and not sel.allows_empty:
        raise ValueError("planner returned an empty selection; the loop would never end")
    if len(set(sel.positions)) != len(sel.positions):
        raise ValueError(f"selection {sel.positions} has duplicate positions")
    if not set(sel.positions) <= set(cand):
        raise ValueError(f"selection {sel.positions} is outside the candidates {cand}")


TOP_K = 5  # width of top_ids / top_p, FastDLLMv2Adapter's default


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
    rule with threshold `tau`; `steps` stay empty on that path. `selection="planner"` calls
    `planner.select` once per active row and decode forward; with `record_steps` each call
    appends a decode `StepRecord` whose `fwd` is the batch forward index (prefill and commit
    forwards are not recorded as steps). Rows of the result come in input order."""
    if selection == "planner":
        if planner is None:
            raise ValueError("selection='planner' needs a planner")
    elif selection == "threshold":
        if tau is None:
            raise ValueError("selection='threshold' needs tau")
    else:
        raise ValueError(f"unknown selection {selection!r}")
    if finished_rows not in ("keep", "drop"):
        raise ValueError(f"unknown finished_rows {finished_rows!r}")
    if not prompts:
        raise ValueError("prompts is empty")
    # gf's finished_flag drives the schedule only in the mode that check a compares with gf
    official = selection == "threshold" and finished_rows == "drop"
    record = record_steps and selection == "planner"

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
    min_len = min(lens)
    num_blocks = max_new_tokens // block_size + max(lens) // block_size  # gf:33
    start_block_idx = min_len // block_size
    if start_block_idx >= num_blocks:  # DIFF 3
        raise ValueError(
            f"max_new_tokens={max_new_tokens} opens no block for these prompts (blocks "
            f"{start_block_idx}..{num_blocks - 1}); use max_new_tokens >= {block_size}"
        )
    seq_len = torch.tensor(lens, device=device, dtype=torch.long)
    input_ids = torch.full((batch_size, max(lens)), mask_id, device=device, dtype=torch.long)
    for r, p in enumerate(prompts):
        input_ids[r, : lens[r]] = p.to(device)
    first_gen_block = seq_len // block_size  # the block holding position seq_len (not mutated)

    # Per original row, on device; one host copy at the end.
    zeros = torch.zeros(batch_size, device=device, dtype=torch.long)
    present, full_act, part_act = zeros.clone(), zeros.clone(), zeros.clone()
    role_prefill, role_commit = zeros.clone(), zeros.clone()
    batch_fwd = 0
    runs = [_Run() for _ in range(batch_size)]

    start_wall = _now(device)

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
    settled = torch.zeros((batch_size), device=device, dtype=torch.bool)

    num_small_blocks = block_size // small_block_size

    sample_indices = torch.arange(batch_size, device=device)
    finished_samples: dict[int, torch.Tensor] = {}
    for block_idx in range(start_block_idx, num_blocks):
        # a row ends at its own cap (lens + max_new_tokens), not at the global num_blocks
        beyond_cap = block_idx * block_size >= seq_len + max_new_tokens
        if (finished_flag if official else settled | beyond_cap).all():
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

        # the forced token of the prefill or of the previous commit may have settled a row
        settled = _settled(x_init, seq_len, mask_id, stop_token)
        cap_end = seq_len + max_new_tokens
        blk_pos = block_idx * block_size + torch.arange(block_size, device=device)
        in_cap = blk_pos.unsqueeze(0) < cap_end.unsqueeze(1)  # [B, 32]
        if official:
            x_init[finished_flag, -block_size:] = pad_token_id
        else:
            ended = settled | _capped(x_init, seq_len, cap_end, mask_id)
            _pad_masks(x_init[:, -block_size:], ended, mask_id, pad_token_id)
        x_t = x_init.clone()
        block_past_key_values = None
        while True:
            mask_idx = x_t[:, -block_size:] == mask_id
            done = finished_flag if official else settled
            if mask_idx.sum() == 0:
                for sample_idx in range(x_t.shape[0]):
                    if done[sample_idx] and seq_len[sample_idx] < (block_idx + 1) * block_size:
                        stop_token_idx = x_t[sample_idx, seq_len[sample_idx] :] == stop_token
                        stop_token_idx = stop_token_idx.nonzero()[0][0]
                        x_t[sample_idx, seq_len[sample_idx] + stop_token_idx + 1 :] = pad_token_id
                if done.all():
                    break
                past_key_values, next_token = adapter.commit(x_t[:, -block_size:], past_key_values)
                batch_fwd += 1
                present[sample_indices] += 1
                before_gen = first_gen_block[sample_indices] > block_idx
                role_prefill[sample_indices] += before_gen.long()
                # a row settled before this commit gets nothing from it (its token is pad)
                # nor does a block lying entirely at or past the row's cap
                role_commit[sample_indices] += (~before_gen & ~settled & ~beyond_cap).long()
                next_token = next_token.unsqueeze(-1)
                next_token[done] = pad_token_id
                x_t = torch.cat([x_t, next_token], dim=1)
                break

            for small_block_idx in range(num_small_blocks):
                small_block_start_idx = small_block_idx * small_block_size
                small_block_end_idx = small_block_start_idx + small_block_size

                start = -block_size + small_block_start_idx
                end = (
                    None if block_size == small_block_end_idx else -block_size + small_block_end_idx
                )
                n_masked_prev = None
                empty_allowed = False
                while True:
                    mask_idx = x_t[:, -block_size:] == mask_id
                    n_masked = int(mask_idx[:, start:end].sum())
                    if n_masked == 0:
                        break
                    if n_masked == n_masked_prev and not empty_allowed:
                        raise RuntimeError(
                            f"no progress in block {block_idx}, sub-block {small_block_idx}: the "
                            "last forward revealed nothing in any row (the loop would never end)"
                        )
                    n_masked_prev = n_masked

                    # active: a mask inside the row's cap in the active sub-block, not settled
                    in_cap_masks = mask_idx[:, start:end] & in_cap[:, start:end]
                    active_rows = in_cap_masks.any(dim=1) & ~settled
                    active = active_rows.long()
                    batch_fwd += 1
                    present[sample_indices] += 1
                    n_ctx = 0 if past_key_values is None else int(past_key_values.get_seq_length())
                    q_tokens = block_size
                    t0 = _now(device) if record else 0.0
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
                            q_tokens = small_block_size
                            part_act[sample_indices] += active
                    else:
                        logits, _ = adapter.forward_full(x_t[:, -block_size:], past_key_values)
                        logits = logits[:, start:end]
                        full_act[sample_indices] += active
                    t_forward = _now(device) - t0 if record else 0.0
                    # sample_with_top_p at temperature 0 (modeling.py L834-841)
                    p_1t = torch.softmax(logits, dim=-1)
                    x_1 = p_1t.argmax(dim=-1)
                    x1_p = torch.squeeze(
                        torch.gather(p_1t, dim=-1, index=torch.unsqueeze(x_1, -1)), -1
                    )
                    if selection == "threshold":
                        # gf:116-123, verbatim
                        x1_p = torch.where(mask_idx[:, start:end], x1_p, -torch.inf)

                        unmask_idx = x1_p > threshold
                        max_prob_idx = x1_p.argmax(dim=-1)
                        unmask_idx[torch.arange(x_1.shape[0]), max_prob_idx] = True
                        unmask_idx = unmask_idx & mask_idx[:, start:end]

                        x_t[:, start:end][unmask_idx] = x_1[unmask_idx]

                        finished_row_flags = ((x_1 == stop_token) & unmask_idx).any(dim=1)
                    else:  # DIFF 5: one planner call per active row replaces gf:113-123
                        finished_row_flags = torch.zeros_like(finished_flag)
                        sub_start = block_idx * block_size + small_block_start_idx
                        window = Window(
                            start=sub_start,
                            end=sub_start + small_block_size,
                            block_start=block_idx * block_size,
                            block_end=(block_idx + 1) * block_size,
                            region_start=block_idx * block_size,
                        )
                        cost = ForwardCost(q_tokens, n_ctx + block_size, q_tokens)
                        rows_now = torch.nonzero(active_rows).flatten().tolist()
                        role_now = torch.stack(
                            [role_prefill, full_act + part_act, role_commit]
                        ).tolist()
                        for i in rows_now:
                            orig = int(sample_indices[i])
                            view = _row_view(
                                p_1t[i], x_1[i], x1_p[i], mask_idx[i, start:end], sub_start, cost
                            )
                            n_pre, n_dec, n_com = (c[orig] for c in role_now)
                            # the planner sees the counters before this forward, as in decode()
                            state = DecodeState(
                                tokens=x_t[i].clone(),
                                prompt_len=lens[orig],
                                cache=None,
                                counters=Counters(
                                    {
                                        ROLE_PREFILL: n_pre,
                                        ROLE_DECODE: n_dec - 1,
                                        ROLE_COMMIT: n_com,
                                    }
                                ),
                            )
                            t1 = _now(device) if record else 0.0
                            sel = planner.select(view, state)
                            empty_allowed = empty_allowed or sel.allows_empty
                            t_select = _now(device) - t1 if record else 0.0
                            cand = view.pos.tolist()
                            _check_selection(sel, cand)
                            tok_by_pos = dict(zip(cand, view.tok.tolist(), strict=True))
                            toks = [tok_by_pos[p] for p in sel.positions]
                            if sel.positions:
                                x_t[i, list(sel.positions)] = torch.tensor(
                                    toks, device=device, dtype=x_t.dtype
                                )
                                finished_row_flags[i] = stop_token in toks
                            if record:
                                after = Counters(
                                    {ROLE_PREFILL: n_pre, ROLE_DECODE: n_dec, ROLE_COMMIT: n_com}
                                )
                                rec = _decode_record(
                                    state,
                                    after,
                                    window,
                                    view,
                                    sel,
                                    (t_forward, t_select),
                                    runs[orig].next_group(sel.positions),
                                    mask_id,
                                )
                                runs[orig].steps.append(replace(rec, fwd=batch_fwd - 1))
                    finished_flag = finished_flag | finished_row_flags
                    settled = _settled(x_t, seq_len, mask_id, stop_token)
                    if not official:
                        # a row that settled or revealed its last slot inside its cap turns inert
                        ended = settled | _capped(x_t, seq_len, cap_end, mask_id)
                        _pad_masks(x_t[:, -block_size:], ended, mask_id, pad_token_id)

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
        # gf:142-157, drop only (keep never removes a row)
        drop = (
            finished_flag
            if official
            else settled | ((block_idx + 1) * block_size >= seq_len + max_new_tokens)
        )
        if finished_rows == "drop" and drop.any():
            for sample_idx in range(x_t.shape[0]):
                if drop[sample_idx]:
                    original_idx = sample_indices[sample_idx].item()
                    finished_samples[original_idx] = (
                        x_t[sample_idx : sample_idx + 1].clone().squeeze(dim=0)
                    )
            kept = ~drop
            sample_indices = sample_indices[kept]
            input_ids = input_ids[kept]
            seq_block_idx = seq_block_idx[kept]
            seq_len = seq_len[kept]
            x_t = x_t[kept]
            if past_key_values is not None:  # DIFF 2: None when all rows stopped in block 0
                past_key_values = adapter.select_rows(past_key_values, kept)
            finished_flag = finished_flag[kept]
            settled = settled[kept]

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
                steps=tuple(runs[r].steps),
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
