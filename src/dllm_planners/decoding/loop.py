"""The single decode loop.

It is the only caller of the adapter's forward methods and the only owner of the counters
(NFE by role, tokens processed, forward wall time). Control flow mirrors Fast-dLLM v2's
`generate()` [sourced: modeling.py L684-822]; see the stop-rule table in the plan.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import torch

from dllm_planners.decoding.protocols import ModelAdapter, Planner, WindowPolicy
from dllm_planners.decoding.records import DecodeResult, StepRecord
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.types import (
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

log = logging.getLogger(__name__)

StepObserver = Callable[[StepRecord], None]
"""Called with each step record right after the loop stores it (engineering project, live
streaming). Passive: it gets the frozen record, never the state; its return value is ignored."""


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _now(device: torch.device) -> float:
    _sync(device)
    return time.perf_counter()


def _timed(device: torch.device, fn: Callable[..., Any], *args: Any) -> tuple[Any, float]:
    start = _now(device)
    out = fn(*args)
    return out, _now(device) - start


class _Run:
    """Mutable accumulator local to one decode() call (or one row of decode_batch()).

    `add` stores a step and then tells the observer, if any. An observer that raises is logged
    once and switched off, so it can never stop or change the decode."""

    def __init__(self, observer: StepObserver | None = None) -> None:
        self.steps: list[StepRecord] = []
        self._n_groups = 0
        self._observer = observer

    def add(self, step: StepRecord) -> None:
        self.steps.append(step)
        if self._observer is None:
            return
        try:
            self._observer(step)
        except Exception:
            log.exception("step observer failed; it gets no more steps in this run")
            self._observer = None

    def next_group(self, chosen: Sequence[int]) -> int | None:
        if not chosen:
            return None
        group = self._n_groups
        self._n_groups += 1
        return group


def _cost_dict(
    cost: ForwardCost, t_forward_s: float, t_select_s: float, counters: Counters
) -> dict[str, float | int]:
    return {
        "q_tokens": cost.q_tokens,
        "n_ctx": cost.n_ctx,
        "n_logit_pos": cost.n_logit_pos,
        "t_forward_ms": t_forward_s * 1000.0,
        "t_select_ms": t_select_s * 1000.0,
        "nfe_total": counters.nfe_total,
        "nfe_decode": counters.nfe_decode,
    }


def _apply_forced(
    state: DecodeState,
    run: _Run,
    *,
    role: str,
    window: Window | None,
    cost: ForwardCost,
    wall: float,
    forced: tuple[Forced, ...],
    mask_id: int,
) -> DecodeState:
    """Record a prefill or commit forward and apply the reveals the adapter forced."""
    positions = tuple(f.pos for f in forced)
    new_state = state.reveal(positions, [f.token for f in forced], mask_id) if forced else state
    run.add(
        StepRecord(
            fwd=state.counters.nfe_total - 1,
            role=role,
            block=None if window is None else window.block_start,
            win=(0, cost.q_tokens) if window is None else (window.block_start, window.block_end),
            n_masked_total=state.n_masked(mask_id),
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
            cost=_cost_dict(cost, wall, 0.0, state.counters),
        )
    )
    return new_state


def _apply_prefill(
    adapter: ModelAdapter, state: DecodeState, run: _Run, device: torch.device
) -> DecodeState:
    pre, wall = _timed(device, adapter.prefill, state.tokens)
    if pre.cost is None:  # the model did no forward for this prompt: nothing to count
        return replace(state, cache=pre.cache)
    counters = state.counters.record(ROLE_PREFILL, pre.cost, wall)
    state = replace(state, cache=pre.cache, counters=counters)
    return _apply_forced(
        state,
        run,
        role=ROLE_PREFILL,
        window=None,
        cost=pre.cost,
        wall=wall,
        forced=pre.forced,
        mask_id=adapter.spec.mask_id,
    )


def _apply_commit(
    adapter: ModelAdapter, state: DecodeState, window: Window, run: _Run, device: torch.device
) -> DecodeState:
    commit, wall = _timed(device, adapter.after_window, state, window)
    if commit is None:
        return state
    counters = state.counters.record(ROLE_COMMIT, commit.cost, wall)
    state = replace(state, cache=commit.cache, counters=counters)
    return _apply_forced(
        state,
        run,
        role=ROLE_COMMIT,
        window=window,
        cost=commit.cost,
        wall=wall,
        forced=commit.forced,
        mask_id=adapter.spec.mask_id,
    )


def _decode_record(
    state: DecodeState,
    counters: Counters,
    window: Window,
    view: StepView,
    sel: Selection,
    times: tuple[float, float],
    group: int | None,
    mask_id: int,
) -> StepRecord:
    cand = view.pos.tolist()
    conf = view.conf.float().tolist()
    score = None if view.score is None else view.score.float().tolist()
    ranked_by = conf if score is None else score
    order = sorted(range(len(conf)), key=lambda i: (-ranked_by[i], i))
    rank_of = {cand[i]: rank for rank, i in enumerate(order)}
    index_of = {pos: i for i, pos in enumerate(cand)}
    tok_list = view.tok.tolist()
    return StepRecord(
        fwd=counters.nfe_total - 1,
        role=ROLE_DECODE,
        block=window.block_start,
        win=(window.start, window.end),
        n_masked_total=state.n_masked(mask_id),
        n_masked_win=len(cand),
        cand=tuple(cand),
        conf=tuple(conf),
        entropy=tuple(view.entropy.float().tolist()),
        top_ids=tuple(tuple(row) for row in view.top_ids.tolist()),
        top_p=tuple(tuple(row) for row in view.top_p.float().tolist()),
        chosen=sel.positions,
        tok=tuple(tok_list[index_of[p]] for p in sel.positions),
        why=sel.why,
        chosen_conf=tuple(conf[index_of[p]] for p in sel.positions),
        chosen_rank=tuple(rank_of[p] for p in sel.positions),
        group=group,
        units=sel.units,
        cost=_cost_dict(view.cost, times[0], times[1], counters),
        score=None if score is None else tuple(score),
        requested=sel.requested,
        shortfall=sel.shortfall,
    )


def _run_window(
    adapter: ModelAdapter,
    planner: Planner,
    stop: StopPolicy,
    state: DecodeState,
    window: Window,
    run: _Run,
    device: torch.device,
) -> DecodeState:
    mask_id = adapter.spec.mask_id
    while True:
        cand = state.masked_in(window.start, window.end, mask_id)
        if not cand or stop.settled(state.tokens, window.region_start):
            return state
        view, t_forward = _timed(device, adapter.forward_window, state, window)
        counters = state.counters.record(ROLE_DECODE, view.cost, t_forward)
        if view.pos.tolist() != cand:
            raise ValueError("adapter candidates differ from the masked positions of the window")
        sel, t_select = _timed(device, planner.select, view, state)
        if not sel.positions and not sel.allows_empty:
            raise ValueError("planner returned an empty selection; the loop would never end")
        if len(set(sel.positions)) != len(sel.positions):
            raise ValueError(f"selection {sel.positions} has duplicate positions")
        if not set(sel.positions) <= set(cand):
            raise ValueError(f"selection {sel.positions} is outside the candidates {cand}")
        tok_by_pos = dict(zip(cand, view.tok.tolist(), strict=True))
        revealed = state.reveal(sel.positions, [tok_by_pos[p] for p in sel.positions], mask_id)
        run.add(
            _decode_record(
                state,
                counters,
                window,
                view,
                sel,
                (t_forward, t_select),
                run.next_group(sel.positions),
                mask_id,
            )
        )
        state = replace(revealed, counters=counters)


def decode(
    adapter: ModelAdapter,
    planner: Planner,
    windows: WindowPolicy,
    stop: StopPolicy,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    *,
    rng: torch.Generator | None = None,
    seed: int | None = None,
    on_step: StepObserver | None = None,
) -> DecodeResult:
    """Decode one prompt (batch size 1). `prompt_ids` is a 1-D tensor. `rng` goes to
    `DecodeState.rng` (None: the device's global generator). `seed` goes to `DecodeState.seed`
    (planners that draw random numbers need it; nothing else reads it). `on_step` sees every
    step record as it is stored (see `StepObserver`); its time counts in `wall_s`, so keep it
    cheap.

    A decode step may reveal nothing when the count rule allows empty steps (the rule then bounds
    the run itself, e.g. Dream's schedule ends at its last step); its forward is still counted,
    because the official sampler runs it too."""
    if prompt_ids.dim() != 1:
        raise ValueError("prompt_ids must be 1-D (batch size is always 1)")
    mask_id = adapter.spec.mask_id
    device = prompt_ids.device
    run = _Run(on_step)
    start = _now(device)
    state = DecodeState(
        tokens=prompt_ids.clone(),
        prompt_len=int(prompt_ids.numel()),
        cache=None,
        counters=Counters(),
        rng=rng,
        seed=seed,
    )
    state = _apply_prefill(adapter, state, run, device)
    for block_idx in range(windows.n_blocks(max_new_tokens)):
        # without early exit (full diffusion) a stop token never ends the run: later blocks decode
        if stop.early_exit and stop.any_stop(state.tokens, state.prompt_len):
            break
        state, block_windows = windows.open_block(state, block_idx, mask_id, max_new_tokens)
        for window in block_windows:
            state = _run_window(adapter, planner, stop, state, window, run, device)
        last = block_windows[-1]
        if stop.settled(state.tokens, last.region_start):
            continue  # the official loop leaves the block without a commit forward
        state = _apply_commit(adapter, state, last, run, device)
    wall = _now(device) - start
    output = stop.truncate(state.tokens, state.prompt_len)
    return DecodeResult(
        tokens=state.tokens,
        output_ids=tuple(output.tolist()),
        prompt_len=state.prompt_len,
        steps=tuple(run.steps),
        counters=state.counters,
        wall_s=wall,
        stopped_by="stop_token" if stop.any_stop(state.tokens, state.prompt_len) else "length",
    )
