"""The batched decode loop for Fast-dLLM v2 (`decode_batch`): it owns every forward and counter of
a batched call, the way `loop.decode` does at batch 1.

The control flow is the official `batch_sample` [sourced: NVlabs/Fast-dLLM
`v2/generation_functions.py` @ a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b, lines 33-168; "gf"],
transcribed statement by statement, with each `self.forward` replaced by the matching
`FastDLLMv2BatchAdapter` primitive: prefill (gf:36-55), block loop with a batch-wide block budget
(gf:33, 59-71; the budget is extended by DIFF 7), sub-block loop with the refresh rule
(gf:96-112), the threshold selection (gf:113-123, verbatim), finished flags (gf:125-126), commit
(gf:73-87) and row removal (gf:142-157).
Token equality with that code on the CPU stub is tested in
`tests/oracle/test_batch_loop_vs_official.py` [measured on the stub only; real weights: GPU test
`tests/gpu/test_batch_v2_gpu.py`, human-run, not run yet].

Deliberate differences, each marked `# DIFF:` below:
1. The prefill forward runs only when `min_len > 32` (as gf:36) and is counted then.
2. When every row finishes inside block 0 with `min_len <= 32` no commit runs, the prefix cache
   is still `None`, and gf:153 would crash; the loop skips the cache row selection instead.
3. gf's block loop never runs when `max_new_tokens < 32` and every prompt sits in one block
   (`start_block_idx >= num_blocks`), and gf then reads an undefined `x_t`. With the budget of
   DIFF 7 the loop always opens the block holding the cap, so any `max_new_tokens >= 1` decodes;
   `max_new_tokens < 1` raises `ValueError`.
4. Output of a row: cut at `max_new_tokens` counted from its own prompt length, before a mask
   (never a generated token), and after the first stop id. The official rows can run past the
   cap because `num_blocks` is global (gf:33).
5. Selection `planner` (per row) replaces gf:113-123: for every active row one `StepView` is built
   from that row's sub-block logits, the way `FastDLLMv2Adapter.forward_window` builds it, and
   `planner.select` decides the reveals, checked as in `loop._run_window`.
6. Finished rows `keep` (the default) never drops a row: a settled row is inert until the batch
   ends.
7. The block budget is `ceil((max(lens) + max_new_tokens) / 32)` instead of gf:33's
   `max_new_tokens // 32 + max(lens) // 32`, so every row can reach its own `max_new_tokens`
   cap (the same cap as HF `generate` on the AR side, comparability contract item 4). gf's
   budget ends the canvas early for the longest rows when their length is not a multiple of 32
   (a 70-token prompt with 64 new tokens got 59 on the CPU stub [measured]). It only appends
   blocks after gf's last block, so tokens inside gf's canvas are unchanged; a row that never
   stops can generate up to 31 tokens more than gf. In the appended blocks the official mode
   (threshold + `drop`) follows the cap-aware rules below (a capped row turns inert and is
   dropped at the end of the block), since gf has no behaviour there to match and decoding
   leftover masks past every cap would only add forwards.
8. Wall clock: without step records (`record_steps=False`, or the threshold path) `wall_s` is
   a host clock (`time.perf_counter`) with no CUDA synchronize, so a timed call (`speed/dllm.py`)
   has no `torch.cuda.synchronize` of the loop's own inside its window (the final host copy of
   the counters still waits for the device). With records it synchronizes at entry and exit,
   as before.

Settled, capped and active (rulings after the Task 3 review and Task 4 fix round 1). A row is
*settled* once its first stop id after its own prompt is revealed with no mask before it: the same
rule as `StopPolicy.settled`, which `loop.decode` uses at batch 1. It is re-evaluated after the
prefill and commit forced tokens (at the next block opening) and after every decode reveal. A row
is *capped* once every slot of `[n, n + max_new_tokens)` is revealed: the batch-wide block budget
(`num_blocks`, DIFF 7) runs short-prompt rows past their own cap, and those slots are cut from
the output. A row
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
(e.g. prompt seed 30, stop rate 0.02: rows 2 and 4 differ). Cap padding is a second source of
the same divergence, by the code (not separately measured): in official mode (threshold +
`drop`, inside gf's budget) the leftover masks of a capped row stay masks and keep triggering
the refresh (`.any()`, gf:102), while in every other mode they become the pad id. At B = 1 the
two schedules coincide (keep and drop give the same tokens, pinned in
`tests/integration/test_batch_loop_planner.py`). Without the block cache rows are independent
and all modes give the same tokens. Whether the same holds on real weights is a hypothesis (the
mechanism is the same).

A sub-block iteration that changes nothing in any row (e.g. the model predicts the mask id) raises
`RuntimeError` instead of looping forever, unless a count rule allows empty steps. On the planner
path a selection that reveals the mask id raises `ValueError` first (before any token is
written), so a model that predicts the mask id reaches the no-progress `RuntimeError` only on the
vectorized path (`test_no_progress_guard`).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Literal

import torch

from dllm_planners.decoding.batch_records import BatchDecodeResult, RowStats
from dllm_planners.decoding.loop import _cost_dict, _decode_record, _Run
from dllm_planners.decoding.protocols import Planner
from dllm_planners.decoding.records import DecodeResult, StepRecord
from dllm_planners.decoding.types import (
    REASON_COMMIT_ARGMAX,
    REASON_PREFILL_ARGMAX,
    ROLE_COMMIT,
    ROLE_DECODE,
    ROLE_PREFILL,
    Counters,
    DecodeState,
    Forced,
    ForwardCost,
    Selection,
    StepView,
    Window,
)
from dllm_planners.models.fast_dllm_v2 import BLOCK, candidate_words
from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter
from dllm_planners.tokenization.piece_table import PieceTable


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
    # masked_fill_ on a bool mask instead of boolean-index assignment. Hypothesis: boolean-index
    # assignment (index_put_) may sync the host on CUDA; a sync-debug-mode check did not flag it,
    # so this is not a measured reason.
    x_block.masked_fill_(rows.unsqueeze(1) & (x_block == mask_id), pad_id)


def _row_view(
    probs: torch.Tensor,
    x1: torch.Tensor,
    x1_p: torch.Tensor,
    mask_row: torch.Tensor,
    sub_start: int,
    cost: ForwardCost,
    canvas: torch.Tensor,
    piece_table: PieceTable | None,
    mask_id: int,
) -> StepView:
    """One row's `StepView`, built as `FastDLLMv2Adapter.forward_window` builds it: argmax `tok`,
    `conf` in the softmax dtype, `entropy` and `top_ids`/`top_p` (K = 5) over the candidates in
    float32. `probs` is `[sub, V]`; candidates are the masked slots, ascending, at the absolute
    positions `sub_start + j` of the row's own `canvas`. With a `piece_table`, `word` holds the
    R3 word ids and `window_word_starts` the word starts of the sub-block, both computed on a copy
    of `canvas` with the candidates' argmax written in."""
    cand = torch.nonzero(mask_row).flatten()
    cand_probs = probs[cand].float()
    top_p, top_ids = torch.topk(cand_probs, min(TOP_K, cand_probs.shape[-1]), dim=-1)
    entropy = -(cand_probs * torch.log(cand_probs.clamp_min(1e-30))).sum(dim=-1)
    pos = cand + sub_start
    tok = x1[cand]
    window = (sub_start, sub_start + int(mask_row.numel()))
    word, starts = candidate_words(canvas, pos, tok, piece_table, mask_id, window)
    return StepView(
        pos=pos,
        tok=tok,
        conf=x1_p[cand],
        entropy=entropy,
        top_ids=top_ids,
        top_p=top_p,
        cost=cost,
        word=word,
        window_word_starts=starts,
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


def _forced_conf(last_logits: torch.Tensor, row: int, token: int) -> float:
    """Probability of `token` under the row's last-position logits, in float32: what
    `FastDLLMv2Adapter._forced` records for a forced reveal."""
    return float(torch.softmax(last_logits[row].float(), dim=-1)[token])


def _forced_step(
    run: _Run,
    *,
    fwd: int,
    role: str,
    window: tuple[int, int] | None,
    tokens: torch.Tensor,
    forced: tuple[Forced, ...],
    cost: ForwardCost,
    wall: float,
    counters: Counters,
    mask_id: int,
) -> StepRecord:
    """The StepRecord of a prefill or commit forward for one row, field by field as
    `loop._apply_forced` builds it. `window` is the fed block (None for the prefill); `tokens`
    is the row's canvas before the forced reveal; `counters` are the row's after this forward."""
    positions = tuple(f.pos for f in forced)
    return StepRecord(
        fwd=fwd,
        role=role,
        block=None if window is None else window[0],
        win=(0, cost.q_tokens) if window is None else window,
        n_masked_total=int((tokens == mask_id).sum()),
        n_masked_win=0,
        cand=(),
        conf=(),
        entropy=(),
        top_ids=(),
        top_p=(),
        chosen=positions,
        tok=tuple(f.token for f in forced),
        why=tuple(f.reason for f in forced),
        chosen_conf=tuple(f.conf for f in forced),
        chosen_rank=(0,) * len(forced),
        group=run.next_group(positions),
        units=None,
        cost=_cost_dict(cost, wall, 0.0, counters),
    )


def _record_commit(
    runs: list[_Run],
    pending: tuple,
    took: list[bool],
    rows: list[int],
    lens: list[int],
    block_start: int,
    role_now: list[list[int]],
    mask_id: int,
) -> None:
    """Append one record per row whose commit counted: role `prefill` for a block holding only
    the row's prompt, else `commit`. The forced reveal is recorded when the commit token landed
    in the row's canvas (`took`, gf:130-141) on a generated slot (at or after its prompt end).
    Uncounted commits (row settled, or block past its cap) get no record, as in `decode()`."""
    fwd, wall, cost, before_gen, as_commit, x_before, tokens, last_logits = pending
    pos = block_start + BLOCK
    for i, orig in enumerate(rows):
        if not (before_gen[i] or as_commit[i]):
            continue
        forced: tuple[Forced, ...] = ()
        # a counted row is not settled, so its token is the model's argmax (pad only if the
        # model predicts pad); a mask id written there is no reveal (that slot decodes later)
        if took[i] and pos >= lens[orig] and tokens[i] != mask_id:
            conf = _forced_conf(last_logits, i, tokens[i])
            forced = (Forced(pos, tokens[i], conf, REASON_COMMIT_ARGMAX),)
        n_pre, n_dec, n_com = (c[orig] for c in role_now)
        runs[orig].add(
            _forced_step(
                runs[orig],
                fwd=fwd,
                role=ROLE_PREFILL if before_gen[i] else ROLE_COMMIT,
                window=(block_start, pos),
                tokens=x_before[i],
                forced=forced,
                cost=cost,
                wall=wall,
                counters=Counters({ROLE_PREFILL: n_pre, ROLE_DECODE: n_dec, ROLE_COMMIT: n_com}),
                mask_id=mask_id,
            )
        )


@torch.no_grad()
def _row_observer(
    on_step: Callable[[int, StepRecord], None] | None, row: int
) -> Callable[[StepRecord], None] | None:
    """`decode_batch`'s observer gets (row in input order, record); `_Run` takes one argument."""
    if on_step is None:
        return None
    return lambda step: on_step(row, step)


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
    seeds: Sequence[int] | None = None,
    on_step: Callable[[int, StepRecord], None] | None = None,
) -> BatchDecodeResult:
    """Decode `prompts` together with the official Fast-dLLM v2 batched schedule.

    Prompts are right-padded with `mask_id` [sourced: the gf caller, `v2/eval.py` L228-248, read
    in a local copy that is not pinned to a9b81e4].
    `seq_len`, `min_len` and the batch-wide `num_blocks` (DIFF 7, not gf:33's) are computed here.
    The sub-block cache is used only when `adapter.block_cache` is set. `selection="threshold"`
    is the official vectorized rule with threshold `tau`; `steps` stay empty on that path.
    `selection="planner"` calls `planner.select` once per active row and decode forward; with
    `record_steps` each call appends a decode `StepRecord` whose `fwd` is the batch forward
    index, and every prefill or commit forward counted for a row appends one record as
    `loop.decode` records it: role `prefill` or `commit` (a commit of a block holding only the
    row's prompt counts, and is recorded, as `prefill`), with the forced reveal it made in that
    row (`forced:prefill_argmax`, `forced:commit_argmax`) if any. A row then has one step per
    forward of its `nfe_by_role`. Rows of the result come in input order. `seeds` (one per
    prompt, input order) only sets each row's `DecodeState.seed` for the planner. `on_step` is
    the passive observer of `loop.decode` (`StepObserver`) with the row's input index first: it
    sees each record a row stores, in order; it sees nothing on the threshold path, which records
    no steps."""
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
    if seeds is not None and len(seeds) != len(prompts):
        raise ValueError(f"seeds has {len(seeds)} entries for {len(prompts)} prompts")
    # gf's finished_flag drives the schedule only in the mode that check a compares with gf
    official_mode = selection == "threshold" and finished_rows == "drop"
    record = record_steps and selection == "planner"

    mask_id = adapter.mask_id
    stop_token = adapter.stop_id
    pad_token_id = adapter.pad_id
    block_size = BLOCK
    small_block_size = adapter.small_block
    threshold = tau
    use_block_cache = adapter.block_cache
    # read only by the planner path; the vectorized threshold path computes no words
    piece_table = getattr(adapter, "piece_table", None)
    device = getattr(adapter.model, "device", prompts[0].device)

    batch_size = len(prompts)
    lens = [int(p.numel()) for p in prompts]
    min_len = min(lens)
    # DIFF 7: every row can reach its own cap; gf:33's budget is `gf_blocks`
    gf_blocks = max_new_tokens // block_size + max(lens) // block_size
    num_blocks = -(-(max(lens) + max_new_tokens) // block_size)
    start_block_idx = min_len // block_size
    if max_new_tokens < 1:  # DIFF 3
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    seq_len = torch.tensor(lens, device=device, dtype=torch.long)
    input_ids = torch.full((batch_size, max(lens)), mask_id, device=device, dtype=torch.long)
    for r, p in enumerate(prompts):
        input_ids[r, : lens[r]] = p.to(device)
    first_gen_block = seq_len // block_size  # the block holding position seq_len (not mutated)

    # Per original row, on device; one host copy at the end.
    zeros = torch.zeros(batch_size, device=device, dtype=torch.long)
    present, full_act, part_act = zeros.clone(), zeros.clone(), zeros.clone()
    role_prefill, role_commit = zeros.clone(), zeros.clone()
    tok_proc = zeros.clone()  # tokens processed by the row's counted forwards
    batch_fwd = 0
    runs = [_Run(_row_observer(on_step, r)) for r in range(batch_size)]

    clock = (lambda: _now(device)) if record else time.perf_counter  # DIFF 8
    start_wall = clock()

    # the adapter keeps a [B, V] copy of the prefill/commit logits only when steps are recorded
    adapter.keep_last_logits = record
    # gf:36-55
    t0 = _now(device) if record else 0.0
    past_key_values, next_token = adapter.prefill(input_ids, min_len=min_len)
    if min_len > block_size:  # DIFF 1: the adapter only runs the prefill forward here
        batch_fwd += 1
        present += 1
        role_prefill += 1
        usable = min_len // block_size * block_size
        tok_proc += usable
        if record:
            wall = _now(device) - t0
            cost = ForwardCost(usable, usable, usable)
            for r in range(batch_size):
                forced: tuple[Forced, ...] = ()
                if next_token is not None and lens[r] == min_len:
                    tok = int(next_token[r])
                    conf = _forced_conf(adapter.last_logits, r, tok)
                    forced = (Forced(min_len, tok, conf, REASON_PREFILL_ARGMAX),)
                runs[r].add(
                    _forced_step(
                        runs[r],
                        fwd=batch_fwd - 1,
                        role=ROLE_PREFILL,
                        window=None,
                        tokens=input_ids[r],
                        forced=forced,
                        cost=cost,
                        wall=wall,
                        counters=Counters({ROLE_PREFILL: 1}),
                        mask_id=mask_id,
                    )
                )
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
        # DIFF 7: blocks appended after gf's budget follow the cap-aware rules even under the
        # official mode (no gf reference exists there; no forward is spent past a row's cap)
        official = official_mode and block_idx < gf_blocks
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
        pending_commit = None  # what the commit records need, written after gf:130-141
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
                n_ctx = 0 if past_key_values is None else int(past_key_values.get_seq_length())
                t0 = _now(device) if record else 0.0
                past_key_values, next_token = adapter.commit(x_t[:, -block_size:], past_key_values)
                t_commit = _now(device) - t0 if record else 0.0
                batch_fwd += 1
                present[sample_indices] += 1
                before_gen = first_gen_block[sample_indices] > block_idx
                role_prefill[sample_indices] += before_gen.long()
                # a row settled before this commit gets nothing from it (its token is pad)
                # nor does a block lying entirely at or past the row's cap
                as_commit = ~before_gen & ~settled & ~beyond_cap
                role_commit[sample_indices] += as_commit.long()
                tok_proc[sample_indices] += block_size * (before_gen | as_commit).long()
                next_token = next_token.unsqueeze(-1)
                next_token[done] = pad_token_id
                if record:
                    pending_commit = (
                        batch_fwd - 1,
                        t_commit,
                        ForwardCost(block_size, n_ctx + block_size, block_size),
                        before_gen.tolist(),
                        as_commit.tolist(),
                        x_t.clone(),
                        next_token.squeeze(-1).tolist(),
                        adapter.last_logits,
                    )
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
                    tok_proc[sample_indices] += q_tokens * active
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
                                p_1t[i],
                                x_1[i],
                                x1_p[i],
                                mask_idx[i, start:end],
                                sub_start,
                                cost,
                                x_t[i],
                                piece_table,
                                mask_id,
                            )
                            n_pre, n_dec, n_com = (c[orig] for c in role_now)
                            # the planner sees the counters before this forward, as in decode()
                            state = DecodeState(
                                tokens=x_t[i].clone(),
                                prompt_len=lens[orig],
                                cache=None,
                                seed=None if seeds is None else seeds[orig],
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
                            for p, tok in zip(sel.positions, toks, strict=True):
                                if tok == mask_id:  # as DecodeState.reveal: no progress possible
                                    raise ValueError(
                                        f"refusing to reveal the mask id ({mask_id}) at "
                                        f"position {p}"
                                    )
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
                                runs[orig].add(replace(rec, fwd=batch_fwd - 1))
                    finished_flag = finished_flag | finished_row_flags
                    settled = _settled(x_t, seq_len, mask_id, stop_token)
                    if not official:
                        # a row that settled or revealed its last slot inside its cap turns inert
                        ended = settled | _capped(x_t, seq_len, cap_end, mask_id)
                        _pad_masks(x_t[:, -block_size:], ended, mask_id, pad_token_id)

        # gf:130-141; `took`: the rows whose canvas receives the commit token
        took = [True] * x_t.shape[0]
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
                    took = (seq_block_idx == block_idx).tolist()
                    input_ids[seq_block_idx == block_idx, (block_idx + 1) * block_size] = x_t[
                        seq_block_idx == block_idx, (block_idx + 1) * block_size
                    ]
        if pending_commit is not None:
            _record_commit(
                runs,
                pending_commit,
                took,
                sample_indices.tolist(),
                lens,
                block_idx * block_size,
                torch.stack([role_prefill, full_act + part_act, role_commit]).tolist(),
                mask_id,
            )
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

    counts = torch.stack(
        [present, full_act, part_act, role_prefill, role_commit, tok_proc]
    ).tolist()
    wall_s = clock() - start_wall

    rows: list[DecodeResult] = []
    stats: list[RowStats] = []
    for r in range(batch_size):
        n_present, n_full, n_part, n_pre, n_commit, n_tok = (c[r] for c in counts)
        by_role = {ROLE_PREFILL: n_pre, ROLE_DECODE: n_full + n_part, ROLE_COMMIT: n_commit}
        canvas = finished_samples[r].cpu()
        output_ids, stopped = _cut(canvas.tolist(), lens[r], max_new_tokens, mask_id, stop_token)
        rows.append(
            DecodeResult(
                tokens=canvas,
                output_ids=output_ids,
                prompt_len=lens[r],
                steps=tuple(runs[r].steps),
                counters=Counters(dict(by_role), tokens_processed=n_tok),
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
