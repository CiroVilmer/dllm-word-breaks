"""Batched decoding for Nemotron-Labs-Diffusion-3B with left padding, in diffusion and AR mode.

`decode_batch_nemotron` decodes B prompts together and returns the batched loop's result type
(`BatchDecodeResult`, the type `decoding.batch_loop.decode_batch` returns), so a caller can use
either. Each row follows the schedule of the single-sample loop with the B = 1 adapter of its mode:
- diffusion (`NemotronAdapter` + `PromptAlignedBlocks` + `StopPolicy`): causal prefill forcing
  the first token, then per block of 32 the denoise forwards (diffusion on, the block against the
  cache, the cache not updated) with the planner choosing the reveals, then the causal commit
  forward over the block (cache updated) that forces the next block's first token (none after
  the final block). A row is done once a stop id is revealed with no mask before it: no forward
  of its own after that (no commit for the block that settled it, nothing in later blocks).
- AR (`NemotronARAdapter` + `OneSlotWindow`, planner top-k with k = 1 by default): one encoder
  forward over the prompt forcing the first token, then one forward per token feeding the
  previous one, until a stop id or `max_new_tokens`.

Left padding. Every prompt is padded on the left with `PAD_ID` to the longest one, so all prompts
end at the same canvas index P and the blocks (prompt-aligned, `[P + 32j, P + 32(j+1))`) line up
across rows. Each row's RoPE positions are `cumsum(real) - 1` clamped at 0 (`row_positions`), so a
row sees the positions it has alone. The pad keys are hidden from every query in every forward by
the padded attention function (`models/nemotron_attention.py`), which works on the position in
the cache layout, so the pad token id itself never matters. Rows are independent: a row's tokens
and counters do not depend on the batch (pinned on the tiny real-code model in
`tests/oracle/test_nemotron_tiny_batch.py` [measured on CPU fp32 only; on real weights in bf16
padding can change the low bits of the logits, so tokens can differ at near ties: hypothesis,
the GPU check of Task 10]).

Counters per row are built forward by forward the way `loop.decode` builds them (the same
`Counters.record` calls, so `nfe_by_role`, `tokens_processed`, costs and the step trace equal the
single-sample loop's), with every role present in `nfe_by_role` (0 if unused), as in the
Fast-dLLM v2 batched loop. Step records reuse that loop's bookkeeping (`_forced_step` for the
prefill and commit forwards, `loop._decode_record` for decode forwards); `fwd` is the batch forward
index, as in `decode_batch`. Positions in a row's result (tokens, steps) are row-local, without
the padding.

Timing: with `record_steps=True` every forward is timed with a CUDA sync (`_now`); with
`record_steps=False` no forward is timed (`t_forward_s` and every per-forward wall are 0.0) and
`wall_s` is a host clock with no sync, as `decoding.batch_loop.decode_batch` does on that path.

`finished_rows="keep"` leaves a done row in the batch (fed, never counted) until the batch ends;
`"drop"` removes it (its cache rows too) after the block (diffusion) or step (AR) in which it
finished. Rows are independent, so both give the same rows; only `row_present_fwd` and the
compute differ.

`decode_rows` (diffusion mode only) chooses which live rows a denoise forward runs on. `"all"`
(the default) feeds every live row, as above. `"active"` feeds only the rows that still have a
mask in the current block (not done, block not settled) whenever some live row is not active (no
size threshold: the L4 microbenchmark measures when it pays): the block, positions and key-padding
mask of those rows are selected (in batch order), and the cache is passed as a lazy read-only view
of their rows (`_RowsCache`), and the logits of row j go back to batch row `fed[j]`. `batch.cache`
is never modified, which is safe because a denoise forward does not update the cache: the pinned
remote attention reads `past_key_values.layers[i].keys/values` and concatenates the block's keys
(modeling_ministral.py L159-162), and the encoder reads `get_seq_length()` (L413). The view
gathers one layer's fed rows only when that layer reads them (a contiguous run of rows is a
slice, no copy), so the extra peak memory is one layer's gathered K and V for the fed rows, not a
copy of the whole cache. When every live row is active the full-batch call runs unchanged.
Prefill and commits stay full-batch. Rows are independent, so both policies give the same rows
(tokens, counters, step trace) [measured: CPU fp32 on the tiny real-code model,
`tests/oracle/test_nemotron_tiny_decode_rows.py`]. On GPU in bf16 tokens can differ at near ties
[hypothesis, unmeasured]: a different batch composition changes the matmul shapes, and in
particular when the compacted rows have no left padding the key-padding mask resolves to None and
attention takes the stock unmasked SDPA path (`models/nemotron_attention.py`, `keep is None and
stock`, and `set_keep` turning an all-True mask into None), whereas under `"all"` the same row sat
in a batch whose mask is not None and went through the masked path. A GPU token-agreement check
of `"active"` against `"all"` is required before treating `"active"` as quality-neutral. What
changes in the result: `row_present_fwd` counts only forwards a row was fed to, so under
`"active"` it drops for rows that sit inactive (under `finished_rows="drop"` it mixes rows
dropped from the batch and rows skipped by compaction, so it no longer tells them apart); and the
timed forward (`t_forward`, the same clock as before) includes the per-layer row gather under
`"active"`.

`on_denoise` (diffusion mode only; default None, no behaviour change) is an observer for the
forward microbenchmark (`analysis/fwd_bench.py`): `_diffusion` calls `on_denoise(call)` right
before each denoise forward (outside its timer), with a `DenoiseCall` that exposes the live
batch's block, positions, key-padding mask, cache, original row indices, active flags, the rows
this forward feeds, and per live row the pad, prompt length, canvas, counters, seed and window;
`call.logits(fed)` runs that same forward (the decoder's own `_denoise_logits`) and
`call.view` / `call.decode_state` build a row's planner inputs with the decoder's own helpers.
The callback must not modify the batch (canvas, cache, mask) and must restore any model state it
changes (e.g. `set_lora_impl`) before returning; `call.logits` restores the key-padding mask
itself. What it keeps it must copy: the tensors are the live ones and change after the forward.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Literal

import torch

from dllm_planners.decoding.batch_loop import _check_selection, _forced_step, _now
from dllm_planners.decoding.batch_records import BatchDecodeResult, RowStats
from dllm_planners.decoding.loop import _decode_record, _Run
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.protocols import Planner
from dllm_planners.decoding.records import DecodeResult
from dllm_planners.decoding.stop import StopPolicy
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
    ModelSpec,
    Window,
)
from dllm_planners.models.nemotron import (
    BLOCK,
    MASK_ID,
    PAD_ID,
    STOP_ID,
    block_view,
    check_conf_scale,
    diffusion_mode,
    load_nemotron,
)
from dllm_planners.models.nemotron_ar import NemotronARAdapter
from dllm_planners.models.nemotron_attention import padded_attention

ROLES = (ROLE_PREFILL, ROLE_DECODE, ROLE_COMMIT)
TOP_K = 5  # width of top_ids / top_p, as the B = 1 adapters


def bucket_by_length(prompts: Sequence[Sequence[int]], batch: int) -> list[list[int]]:
    """Indices of `prompts` grouped by equal length (groups in order of first appearance, indices
    ascending), each group cut into chunks of at most `batch`: the fallback that needs no padding
    at all."""
    if batch < 1:
        raise ValueError(f"batch must be >= 1, got {batch}")
    groups: dict[int, list[int]] = {}
    for i, prompt in enumerate(prompts):
        groups.setdefault(len(prompt), []).append(i)
    return [g[s : s + batch] for g in groups.values() for s in range(0, len(g), batch)]


def row_positions(keep: torch.Tensor) -> torch.Tensor:
    """`[B, L]` RoPE positions of a left-padded canvas: `cumsum(keep) - 1` clamped at 0, so each
    row's first real token is position 0 (pads get 0; their keys are masked)."""
    return (keep.long().cumsum(dim=1) - 1).clamp(min=0)


def _llama4_limit(model: Any) -> int | None:
    rope = getattr(model.config, "rope_parameters", None) or {}
    limit = rope.get("original_max_position_embeddings") if isinstance(rope, dict) else None
    return None if limit is None else int(limit)


@dataclass
class _Rows:
    """Per original row: the run accumulator, counters, canvas end and forward presence."""

    lens: list[int]
    width: int  # canvas index P where every prompt ends (longest prompt + left_pad)
    pad: list[int]
    runs: list[_Run]
    counters: list[Counters]
    end: list[int]  # canvas end (absolute) of the row as the single-sample loop would have it
    present: list[int]

    @classmethod
    def new(cls, lens: list[int], width: int) -> _Rows:
        b = len(lens)
        return cls(
            lens=lens,
            width=width,
            pad=[width - n for n in lens],
            runs=[_Run() for _ in range(b)],
            counters=[Counters() for _ in range(b)],
            end=[width] * b,
            present=[0] * b,
        )


class _Batch:
    """The live batch: canvas, key-padding mask, positions and cache, with the original index of
    each live row (`alive`); `drop` selects rows of all of them at once."""

    def __init__(self, x: torch.Tensor, keep: torch.Tensor, set_keep: Any) -> None:
        self.x = x
        self.keep = keep
        self.pos = row_positions(keep)
        self.alive = list(range(x.shape[0]))
        self.cache: Any = None
        self._set_keep = set_keep
        self._keep_all = False
        self._install_keep()

    def _install_keep(self) -> None:
        """Install the live batch's key-padding mask, reading `keep.all()` on the host once and
        reusing the flag: `_keep_all` (whether the whole live batch's mask is all True, so
        `only_rows` does not sync on exit) is set here, at init and after each drop (the only
        places `keep` changes), and an all-True mask goes in as `None`, which is what the setter
        turns it into anyway, so the setter does not read it again. A padded mask goes in as is
        (the setter still reduces it itself: `padded_attention`'s `set_keep`)."""
        self._keep_all = bool(self.keep.all())
        self._set_keep(None if self._keep_all else self.keep)

    def drop(self, done: list[bool]) -> list[bool]:
        """Remove the live rows marked done; return the new `done` (all False)."""
        kept = [i for i, d in enumerate(done) if not d]
        if len(kept) == len(done):
            return done
        idx = torch.tensor(kept, device=self.x.device, dtype=torch.long)
        self.x, self.keep, self.pos = self.x[idx], self.keep[idx], self.pos[idx]
        self.alive = [self.alive[i] for i in kept]
        if self.cache is not None:
            self.cache.batch_select_indices(idx)
        self._install_keep()
        return [False] * len(kept)

    @contextmanager
    def only_rows(self, idx: torch.Tensor) -> Iterator[None]:
        """Set the key-padding mask to the live rows `idx` for the body (one compacted forward),
        then back to the whole live batch's, also when the body raises. Nothing else changes. The
        restore passes `None` when the whole batch's mask is all True, which is what the setter
        turns an all-True mask into anyway (`padded_attention`), without another `keep.all()`."""
        self._set_keep(self.keep[idx])
        try:
            yield
        finally:
            self._set_keep(None if self._keep_all else self.keep)


class _RowsLayer:
    """One layer of a `_RowsCache`: `keys` / `values` gather the fed rows of the source layer each
    time they are read, and hold nothing (`__slots__`), so a gathered copy lives only as long as
    the reader keeps it (the pinned remote attention binds it to locals, concatenates the block's
    keys, and drops it when the layer returns). A `slice` of rows (contiguous fed rows) is a view
    of the source tensor, no copy; a tensor of row indices is an `index_select` copy. Read-only:
    nothing here writes to the source."""

    __slots__ = ("_src", "_rows")

    def __init__(self, src: Any, rows: slice | torch.Tensor) -> None:
        self._src = src
        self._rows = rows

    def _take(self, t: torch.Tensor) -> torch.Tensor:
        if isinstance(self._rows, slice):
            return t[self._rows]
        return t.index_select(0, self._rows)

    @property
    def keys(self) -> torch.Tensor:
        return self._take(self._src.keys)

    @property
    def values(self) -> torch.Tensor:
        return self._take(self._src.values)

    def get_seq_length(self) -> int:
        return int(self._src.get_seq_length())


class _RowsCache:
    """A read-only, lazy view of the batch rows `fed` (ascending) of a `DynamicCache`, for one
    denoise forward (`cache` is never modified). It implements what the pinned remote code touches
    on a `use_cache=False` forward: `layers[i].keys/.values` (modeling_ministral.py L159-162, via
    `_RowsLayer`, one layer gathered at a time instead of every layer up front) and
    `get_seq_length()` (L413, delegated to the source: the cached length is the same for every
    row). Any other attribute raises `AttributeError`, so a path that would need more (an update,
    a crop) fails loudly instead of acting on the wrong rows."""

    __slots__ = ("layers", "_src")

    def __init__(self, cache: Any, fed: Sequence[int], idx: torch.Tensor | None = None) -> None:
        """`idx`: the caller's long tensor of the same `fed` rows on the cache's device, reused
        for a non-contiguous gather instead of building a second one."""
        first = fed[0]
        contiguous = list(fed) == list(range(first, first + len(fed)))
        rows: slice | torch.Tensor
        if contiguous:
            rows = slice(first, first + len(fed))
        elif idx is not None:
            rows = idx
        else:
            rows = torch.tensor(list(fed), device=cache.layers[0].keys.device, dtype=torch.long)
        self._src = cache
        self.layers = [_RowsLayer(layer, rows) for layer in cache.layers]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return int(self._src.get_seq_length(layer_idx))


def _denoise_logits(model: Any, batch: _Batch, bs: int, be: int, fed: list[int]) -> torch.Tensor:
    """One denoise forward (diffusion on, the block against the cache, cache not updated) on the
    live rows `fed` (ascending batch indices); returns logits `[len(fed), 32, V]`, row j being
    batch row `fed[j]`. All live rows: the full-batch call. A subset: a compacted call on a lazy
    view of those rows' cache (`_RowsCache`) with their key-padding mask (`batch.cache` and
    `batch.keep` end untouched)."""
    block = batch.x[:, bs:be]
    if len(fed) == block.shape[0]:
        with diffusion_mode(model, on=True):
            out = model(
                block,
                past_key_values=batch.cache,
                use_cache=False,
                position_ids=batch.pos[:, bs:be],
            )
        return out.logits
    idx = torch.tensor(fed, device=batch.x.device, dtype=torch.long)
    sub = _RowsCache(batch.cache, fed, idx)
    with batch.only_rows(idx), diffusion_mode(model, on=True):
        out = model(
            block[idx],
            past_key_values=sub,
            use_cache=False,
            position_ids=batch.pos[idx, bs:be],
        )
    return out.logits


def _row_canvas(batch: _Batch, i: int, rows: _Rows, end: int | None = None) -> torch.Tensor:
    orig = batch.alive[i]
    return batch.x[i, rows.pad[orig] : rows.end[orig] if end is None else end]


def _conf(logits: torch.Tensor, token: int) -> float:
    return float(torch.softmax(logits.float(), dim=-1)[token])


def _row_view(
    logits_row: torch.Tensor,
    batch: _Batch,
    rows: _Rows,
    i: int,
    bs: int,
    be: int,
    *,
    softmax_dtype: torch.dtype | None,
    top_k: int,
    conf_scale: float,
) -> Any:
    """The `StepView` of live row `i` from its denoise logits `[32, V]` (row-local positions)."""
    n_ctx = bs - rows.pad[batch.alive[i]]
    return block_view(
        logits_row,
        batch.x[i, bs:be],
        n_ctx,
        n_ctx,
        mask_id=MASK_ID,
        softmax_dtype=softmax_dtype,
        top_k=top_k,
        conf_scale=conf_scale,
    )


def _row_decode_state(
    batch: _Batch, rows: _Rows, i: int, seeds: Sequence[int] | None
) -> DecodeState:
    """The planner's `DecodeState` of live row `i` before this denoise forward's reveals."""
    orig = batch.alive[i]
    return DecodeState(
        tokens=_row_canvas(batch, i, rows).clone(),
        prompt_len=rows.lens[orig],
        cache=None,
        counters=rows.counters[orig],
        seed=None if seeds is None else seeds[orig],
    )


@dataclass(frozen=True)
class DenoiseCall:
    """What `on_denoise` sees right before one denoise forward (see the module doc). Live rows
    are indexed `i` in `range(n_live)` (batch order); `alive[i]` is the original row index. The
    tensors are the decoder's live ones: read them, copy what you keep, never write them."""

    model: Any
    block_index: int
    fwd: int  # the batch forward index this denoise forward will get
    bs: int  # absolute block start in the left-padded canvas = the cache length
    be: int
    active: tuple[bool, ...]  # per live row: not done and the block still has a mask
    fed: tuple[int, ...]  # live rows this forward runs on (all unless decode_rows compacts)
    decode_rows: str
    conf_scale: float
    softmax_dtype: torch.dtype | None
    top_k: int
    _batch: _Batch
    _rows: _Rows
    _seeds: Sequence[int] | None
    _windows: dict[int, Window]

    @property
    def n_live(self) -> int:
        return len(self._batch.alive)

    @property
    def alive(self) -> tuple[int, ...]:
        return tuple(self._batch.alive)

    @property
    def block(self) -> torch.Tensor:
        """`[n_live, 32]` block tokens (masks where not revealed yet)."""
        return self._batch.x[:, self.bs : self.be]

    @property
    def positions(self) -> torch.Tensor:
        """`[n_live, 32]` RoPE position ids of the block."""
        return self._batch.pos[:, self.bs : self.be]

    @property
    def keep(self) -> torch.Tensor:
        """`[n_live, L]` key-padding mask of the live batch (True on real tokens)."""
        return self._batch.keep

    @property
    def cache(self) -> Any:
        """The live `DynamicCache` (`bs` positions per row); never modify it."""
        return self._batch.cache

    def pad(self, i: int) -> int:
        return self._rows.pad[self._batch.alive[i]]

    def prompt_len(self, i: int) -> int:
        return self._rows.lens[self._batch.alive[i]]

    def canvas(self, i: int) -> torch.Tensor:
        """Row-local canvas of live row `i` up to its current end (a copy)."""
        return _row_canvas(self._batch, i, self._rows).clone()

    def counters(self, i: int) -> Counters:
        return self._rows.counters[self._batch.alive[i]]

    def seed(self, i: int) -> int | None:
        return None if self._seeds is None else self._seeds[self._batch.alive[i]]

    def window(self, i: int) -> Window:
        return self._windows[self._batch.alive[i]]

    def logits(self, fed: Sequence[int] | None = None) -> torch.Tensor:
        """Run this denoise forward (the decoder's `_denoise_logits`) on the live rows `fed`
        (ascending; default every live row): logits `[len(fed), 32, V]`. Under whatever LoRA
        implementation is installed now; the key-padding mask ends as it was."""
        rows = list(range(self.n_live)) if fed is None else list(fed)
        return _denoise_logits(self.model, self._batch, self.bs, self.be, rows)

    def view(self, i: int, logits_row: torch.Tensor) -> Any:
        """Live row `i`'s `StepView` from its logits `[32, V]`, as the decoder builds it."""
        return _row_view(
            logits_row,
            self._batch,
            self._rows,
            i,
            self.bs,
            self.be,
            softmax_dtype=self.softmax_dtype,
            top_k=self.top_k,
            conf_scale=self.conf_scale,
        )

    def decode_state(self, i: int) -> DecodeState:
        """Live row `i`'s planner `DecodeState`, as the decoder builds it."""
        return _row_decode_state(self._batch, self._rows, i, self._seeds)


@torch.no_grad()
def decode_batch_nemotron(
    model: Any,
    prompts: Sequence[Sequence[int] | torch.Tensor],
    max_new_tokens: int,
    *,
    mode: Literal["diffusion", "ar"],
    planner: Planner | None = None,
    finished_rows: Literal["keep", "drop"] = "keep",
    record_steps: bool = True,
    stop_ids: tuple[int, ...] = (STOP_ID,),
    seeds: Sequence[int] | None = None,
    softmax_dtype: torch.dtype | None = None,
    top_k: int = TOP_K,
    left_pad: int = 0,
    conf_scale: float = 1.0,
    decode_rows: Literal["all", "active"] = "all",
    on_denoise: Callable[[DenoiseCall], None] | None = None,
) -> BatchDecodeResult:
    """Decode `prompts` (token id lists or 1-D tensors) together, left-padded with `PAD_ID`; see
    the module doc. `mode="diffusion"` needs a `planner` (the count x grouping rule of the run) and
    `max_new_tokens` a positive multiple of 32; `mode="ar"` uses top-k with k = 1 when `planner`
    is None. `stop_ids`: the stop set (the AR pair's set in AR mode). `seeds` (one per prompt)
    only sets each row's `DecodeState.seed` for the planner. `softmax_dtype`: as
    `NemotronAdapter` (diffusion confidences). `left_pad`: extra pad columns on the left of
    every row (0 everywhere except the smoke's artificial-padding test, which decodes one prompt
    with N pads at B = 1). `conf_scale`: diffusion mode only, the confidence scale of every
    denoise view (`block_view`; the bench passes a cell's `conf_scale` per call, so cells with
    different scales share one model load); 1.0 is the official softmax. `decode_rows`: diffusion
    mode only, `"all"` (default) or `"active"` (each denoise forward runs only the rows that still
    have masks in the block; see the module doc). `on_denoise`: diffusion mode only, an
    observer called with a `DenoiseCall` right before each denoise forward (see the module doc;
    None, the default, changes nothing). Rows of the result come in input order."""
    if mode not in ("diffusion", "ar"):
        raise ValueError(f"unknown mode {mode!r}")
    check_conf_scale(conf_scale)
    if mode == "ar" and conf_scale != 1.0:
        raise ValueError("conf_scale applies to mode='diffusion' only (AR takes the argmax)")
    if finished_rows not in ("keep", "drop"):
        raise ValueError(f"unknown finished_rows {finished_rows!r}")
    if decode_rows not in ("all", "active"):
        raise ValueError(f"unknown decode_rows {decode_rows!r}")
    if mode == "ar" and decode_rows != "all":
        raise ValueError("decode_rows applies to mode='diffusion' only (AR has no denoise forward)")
    if mode == "ar" and on_denoise is not None:
        raise ValueError("on_denoise applies to mode='diffusion' only (AR has no denoise forward)")
    if not prompts:
        raise ValueError("prompts is empty")
    if seeds is not None and len(seeds) != len(prompts):
        raise ValueError(f"seeds has {len(seeds)} entries for {len(prompts)} prompts")
    if not stop_ids:
        raise ValueError("stop_ids is empty")
    if left_pad < 0:
        raise ValueError(f"left_pad must be >= 0, got {left_pad}")
    ids = [p.tolist() if isinstance(p, torch.Tensor) else list(p) for p in prompts]
    if any(not p for p in ids):
        raise ValueError("every prompt needs at least one token")
    if mode == "diffusion":
        if planner is None:
            raise ValueError("mode='diffusion' needs a planner")
        if max_new_tokens < BLOCK or max_new_tokens % BLOCK != 0:
            raise ValueError(
                f"max_new_tokens must be a positive multiple of {BLOCK}, got {max_new_tokens}"
            )
    elif max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    lens = [len(p) for p in ids]
    width = max(lens) + left_pad
    canvas_len = width + max_new_tokens
    limit = _llama4_limit(model)
    if limit is not None and canvas_len > limit:
        raise ValueError(
            f"padded canvas of {canvas_len} positions exceeds original_max_position_embeddings "
            f"({limit}); the query scale would differ from B = 1 (use bucket_by_length)"
        )

    device = torch.device(getattr(model, "device", "cpu"))
    x = torch.full((len(ids), canvas_len), PAD_ID, dtype=torch.long, device=device)
    for r, p in enumerate(ids):
        x[r, width - len(p) : width] = torch.tensor(p, dtype=torch.long, device=device)
    keep = (
        torch.arange(canvas_len, device=device)[None, :]
        >= torch.tensor([width - n for n in lens], device=device)[:, None]
    )
    # every canvas slot after the prompts is real for its row (blocks are fed for every row)
    rows = _Rows.new(lens, width)
    record = record_steps
    # per-forward clock: synced with step records; without them no forward is timed (0.0, as
    # decode_batch records), and only the whole call is, on the host clock below
    clock = (lambda: _now(device)) if record else (lambda: 0.0)
    wall_clock = (lambda: _now(device)) if record else time.perf_counter
    start_wall = wall_clock()
    args = (rows, stop_ids, seeds, record, clock, finished_rows)
    with padded_attention(model) as set_keep:
        batch = _Batch(x, keep, set_keep)
        if mode == "diffusion":
            spec_mask = MASK_ID
            finals, batch_fwd = _diffusion(
                model,
                batch,
                planner,
                max_new_tokens,
                softmax_dtype,
                top_k,
                *args,
                conf_scale=conf_scale,
                decode_rows=decode_rows,
                on_denoise=on_denoise,
            )
        else:
            spec_mask = int(model.config.vocab_size)  # the AR sentinel, never fed
            planner = planner if planner is not None else build_planner("top-k", k=1)
            finals, batch_fwd = _ar(model, batch, planner, max_new_tokens, spec_mask, top_k, *args)
    wall_s = wall_clock() - start_wall

    stop = StopPolicy(stop_ids=tuple(stop_ids), mask_id=spec_mask)
    out_rows: list[DecodeResult] = []
    stats: list[RowStats] = []
    for r in range(len(ids)):
        tokens = finals[r].cpu()
        c = rows.counters[r]
        by_role = {role: c.nfe_by_role.get(role, 0) for role in ROLES}
        counters = Counters(by_role, c.tokens_processed, c.t_forward_s)
        out_rows.append(
            DecodeResult(
                tokens=tokens,
                output_ids=tuple(stop.truncate(tokens, lens[r]).tolist()),
                prompt_len=lens[r],
                steps=tuple(rows.runs[r].steps),
                counters=counters,
                wall_s=wall_s,
                stopped_by="stop_token" if stop.any_stop(tokens, lens[r]) else "length",
            )
        )
        stats.append(
            RowStats(
                batch_fwd=batch_fwd,
                row_present_fwd=rows.present[r],
                row_active_fwd=by_role[ROLE_DECODE],
                row_full_fwd=by_role[ROLE_DECODE],
                row_partial_fwd=0,
                nfe_by_role=by_role,
            )
        )
    return BatchDecodeResult(
        rows=tuple(out_rows),
        stats=tuple(stats),
        batch_fwd=batch_fwd,
        wall_s=wall_s,
        finished_rows=finished_rows,
        batch_size=len(ids),
    )


def _record_forced(
    rows: _Rows,
    orig: int,
    *,
    fwd: int,
    role: str,
    window: tuple[int, int] | None,
    before: torch.Tensor,
    forced: tuple[Forced, ...],
    cost: ForwardCost,
    wall: float,
    mask_id: int,
) -> None:
    rows.runs[orig].steps.append(
        _forced_step(
            rows.runs[orig],
            fwd=fwd,
            role=role,
            window=window,
            tokens=before,
            forced=forced,
            cost=cost,
            wall=wall,
            counters=rows.counters[orig],
            mask_id=mask_id,
        )
    )


def _finish(batch: _Batch, rows: _Rows, finals: dict[int, torch.Tensor]) -> None:
    """Store the live rows' canvases (row-local, cut at the single-sample loop's canvas end)."""
    for i, orig in enumerate(batch.alive):
        finals[orig] = _row_canvas(batch, i, rows).clone()


def _check_seed(tok: int, pos: int) -> None:
    """The single-sample loop's refusal (`DecodeState.reveal`): a prefill or commit seed that is
    the mask id would be recorded as revealed and then offered to the planner again, because the
    slot still holds the mask; so it raises, with the loop's message, before the seed is written."""
    if tok == MASK_ID:
        raise ValueError(f"refusing to reveal the mask id ({MASK_ID}) at position {pos}")


def _settled(block: torch.Tensor, stop_ids: tuple[int, ...]) -> bool:
    """`StopPolicy.settled` on the block (region = the block start)."""
    is_stop = torch.isin(block, torch.tensor(stop_ids, device=block.device))
    hits = torch.nonzero(is_stop).flatten()
    if not hits.numel():
        return False
    return not bool((block[: int(hits[0])] == MASK_ID).any())


def _diffusion(
    model: Any,
    batch: _Batch,
    planner: Planner,
    max_new_tokens: int,
    softmax_dtype: torch.dtype | None,
    top_k: int,
    rows: _Rows,
    stop_ids: tuple[int, ...],
    seeds: Sequence[int] | None,
    record: bool,
    clock: Any,
    finished_rows: str,
    *,
    conf_scale: float = 1.0,
    decode_rows: str = "all",
    on_denoise: Callable[[DenoiseCall], None] | None = None,
) -> tuple[dict[int, torch.Tensor], int]:
    width = rows.width
    finals: dict[int, torch.Tensor] = {}
    fwd = 0

    # prefill: causal, diffusion off, cache kept; forces the first token at P (row-local n)
    t0 = clock()
    with diffusion_mode(model, on=False):
        out = model(
            batch.x[:, :width],
            position_ids=batch.pos[:, :width],
            use_cache=True,
            use_causal_mask=True,
        )
    wall = clock() - t0
    batch.cache = out.past_key_values
    # a copy of the last row: the view would keep the whole [B, L, V] prefill logits alive through
    # block 0 (the remote forward has no `logits_to_keep`, checked at the pinned revision, so the
    # tensor is computed; it is only freed early). The values are the same: tokens do not change.
    last = out.logits[:, -1].clone()
    del out
    first_tok = last.argmax(dim=-1).tolist()
    done = [False] * len(batch.alive)
    for i, orig in enumerate(batch.alive):
        n = rows.lens[orig]
        cost = ForwardCost(n, n, n)
        rows.present[orig] += 1
        rows.counters[orig] = rows.counters[orig].record(ROLE_PREFILL, cost, wall)
        before = _row_canvas(batch, i, rows)
        tok = first_tok[i]
        _check_seed(tok, n)
        batch.x[i, width] = tok
        rows.end[orig] = width + 1
        if record:
            forced = (Forced(n, tok, _conf(last[i], tok), REASON_PREFILL_ARGMAX),)
            _record_forced(
                rows,
                orig,
                fwd=fwd,
                role=ROLE_PREFILL,
                window=None,
                before=before,
                forced=forced,
                cost=cost,
                wall=wall,
                mask_id=MASK_ID,
            )
        done[i] = tok in stop_ids  # the next block head ends the row (`any_stop`)
    fwd += 1

    n_blocks = max_new_tokens // BLOCK
    for j in range(n_blocks):
        if finished_rows == "drop":
            for i, orig in enumerate(batch.alive):
                if done[i]:
                    finals[orig] = _row_canvas(batch, i, rows).clone()
            done = batch.drop(done)
        if not batch.alive or all(done):
            break
        bs, be = width + BLOCK * j, width + BLOCK * (j + 1)
        for i, orig in enumerate(batch.alive):
            if not done[i]:  # open the block: masks after the forced first slot
                batch.x[i, bs + 1 : be] = MASK_ID
                rows.end[orig] = be
        window_of = {}
        for orig in batch.alive:
            s = bs - rows.pad[orig]
            window_of[orig] = Window(s, s + BLOCK, s, s + BLOCK, s)

        while True:
            block = batch.x[:, bs:be]
            active = [not done[i] and bool((block[i] == MASK_ID).any()) for i in range(len(done))]
            if not any(active):
                break
            # the live rows this forward runs on (ascending): all of them unless "active" compacts
            if decode_rows == "active" and not all(active):
                fed = [i for i, a in enumerate(active) if a]
            else:
                fed = list(range(len(active)))
            slot_of = {i: j for j, i in enumerate(fed)}
            if on_denoise is not None:  # outside the forward's timer
                on_denoise(
                    DenoiseCall(
                        model=model,
                        block_index=j,
                        fwd=fwd,
                        bs=bs,
                        be=be,
                        active=tuple(active),
                        fed=tuple(fed),
                        decode_rows=decode_rows,
                        conf_scale=conf_scale,
                        softmax_dtype=softmax_dtype,
                        top_k=top_k,
                        _batch=batch,
                        _rows=rows,
                        _seeds=seeds,
                        _windows=window_of,
                    )
                )
            t0 = clock()
            logits = _denoise_logits(model, batch, bs, be, fed)  # includes the cache gather
            t_forward = clock() - t0
            progress = False
            for i, orig in enumerate(batch.alive):
                if i not in slot_of:
                    continue  # not fed (compacted out): not present, and not active
                rows.present[orig] += 1
                if not active[i]:
                    continue
                view = _row_view(
                    logits[slot_of[i]],
                    batch,
                    rows,
                    i,
                    bs,
                    be,
                    softmax_dtype=softmax_dtype,
                    top_k=top_k,
                    conf_scale=conf_scale,
                )
                state = _row_decode_state(batch, rows, i, seeds)
                after = rows.counters[orig].record(ROLE_DECODE, view.cost, t_forward)
                t1 = clock()
                sel = planner.select(view, state)
                t_select = clock() - t1
                cand = view.pos.tolist()
                _check_selection(sel, cand)
                tok_by_pos = dict(zip(cand, view.tok.tolist(), strict=True))
                toks = [tok_by_pos[p] for p in sel.positions]
                if MASK_ID in toks:
                    raise ValueError(f"refusing to reveal the mask id ({MASK_ID})")
                if sel.positions:
                    progress = True
                    local = torch.tensor(sel.positions, device=batch.x.device)
                    batch.x[i, local + rows.pad[orig]] = torch.tensor(
                        toks, device=batch.x.device, dtype=batch.x.dtype
                    )
                elif sel.allows_empty:
                    progress = True
                if record:
                    rec = _decode_record(
                        state,
                        after,
                        window_of[orig],
                        view,
                        sel,
                        (t_forward, t_select),
                        rows.runs[orig].next_group(sel.positions),
                        MASK_ID,
                    )
                    rows.runs[orig].steps.append(replace(rec, fwd=fwd))
                rows.counters[orig] = after
                done[i] = _settled(batch.x[i, bs:be], stop_ids)
            fwd += 1
            if not progress:
                raise RuntimeError(f"no progress in block {j}: the planners revealed nothing")

        if all(done):
            break
        # commit: causal over the block, cache updated; seeds the next block (not the final one)
        t0 = clock()
        with diffusion_mode(model, on=False):
            out = model(
                batch.x[:, bs:be],
                past_key_values=batch.cache,
                use_cache=True,
                use_causal_mask=True,
                position_ids=batch.pos[:, bs:be],
            )
        wall = clock() - t0
        batch.cache = out.past_key_values
        final = j == n_blocks - 1
        last = out.logits[:, -1].clone()  # a copy, as after the prefill
        del out
        next_tok = last.argmax(dim=-1).tolist()
        for i, orig in enumerate(batch.alive):
            rows.present[orig] += 1
            if done[i]:
                continue
            n_ctx = bs - rows.pad[orig]
            cost = ForwardCost(BLOCK, n_ctx + BLOCK, BLOCK)
            rows.counters[orig] = rows.counters[orig].record(ROLE_COMMIT, cost, wall)
            before = _row_canvas(batch, i, rows)
            forced: tuple[Forced, ...] = ()
            if not final:
                tok = next_tok[i]
                _check_seed(tok, be - rows.pad[orig])
                batch.x[i, be] = tok
                rows.end[orig] = be + 1
                forced = (
                    Forced(be - rows.pad[orig], tok, _conf(last[i], tok), REASON_COMMIT_ARGMAX),
                )
                done[i] = tok in stop_ids
            if record:
                _record_forced(
                    rows,
                    orig,
                    fwd=fwd,
                    role=ROLE_COMMIT,
                    window=(n_ctx, n_ctx + BLOCK),
                    before=before,
                    forced=forced,
                    cost=cost,
                    wall=wall,
                    mask_id=MASK_ID,
                )
        fwd += 1
    _finish(batch, rows, finals)
    return finals, fwd


def _ar_logits(model: Any, batch: _Batch, start: int, end: int) -> torch.Tensor:
    """One AR-mode encoder forward over canvas slots `[start, end)` (all live rows), as
    `NemotronARAdapter._last_logits`, with per-row positions; returns the last logits `[B, V]`."""
    from transformers import DynamicCache

    if batch.cache is None:
        batch.cache = DynamicCache()
    cache_position = torch.arange(start, end, device=batch.x.device)
    with diffusion_mode(model, on=False):
        out = model.encoder(
            input_ids=batch.x[:, start:end],
            position_ids=batch.pos[:, start:end],
            past_key_values=batch.cache,
            use_cache=True,
            cache_position=cache_position,
        )
        return model.diffusion_head(out.last_hidden_state[:, -1:, :])[:, -1]


def _ar(
    model: Any,
    batch: _Batch,
    planner: Planner,
    max_new_tokens: int,
    sentinel: int,
    top_k: int,
    rows: _Rows,
    stop_ids: tuple[int, ...],
    seeds: Sequence[int] | None,
    record: bool,
    clock: Any,
    finished_rows: str,
) -> tuple[dict[int, torch.Tensor], int]:
    width = rows.width
    finals: dict[int, torch.Tensor] = {}
    fwd = 0
    t0 = clock()
    logits = _ar_logits(model, batch, 0, width)
    wall = clock() - t0
    done = [False] * len(batch.alive)
    for i, orig in enumerate(batch.alive):
        n = rows.lens[orig]
        cost = ForwardCost(n, n, 1)
        rows.present[orig] += 1
        rows.counters[orig] = rows.counters[orig].record(ROLE_PREFILL, cost, wall)
        before = _row_canvas(batch, i, rows)
        tok = int(logits[i].argmax())  # argmax of the raw logits, as ar_generate
        batch.x[i, width] = tok
        rows.end[orig] = width + 1
        if record:
            forced = (Forced(n, tok, _conf(logits[i], tok), REASON_PREFILL_ARGMAX),)
            _record_forced(
                rows,
                orig,
                fwd=fwd,
                role=ROLE_PREFILL,
                window=None,
                before=before,
                forced=forced,
                cost=cost,
                wall=wall,
                mask_id=sentinel,
            )
        done[i] = tok in stop_ids
    fwd += 1

    for step in range(max_new_tokens - 1):
        if finished_rows == "drop":
            for i, orig in enumerate(batch.alive):
                if done[i]:
                    finals[orig] = _row_canvas(batch, i, rows).clone()
            done = batch.drop(done)
        if not batch.alive or all(done):
            break
        slot = width + step + 1  # the slot this forward predicts; it feeds slot - 1
        t0 = clock()
        logits = _ar_logits(model, batch, slot - 1, slot)
        t_forward = clock() - t0
        for i, orig in enumerate(batch.alive):
            rows.present[orig] += 1
            if done[i]:
                continue
            local = slot - rows.pad[orig]
            # the cache holds local - 1 real tokens of this row (its padding is not context)
            view = NemotronARAdapter.step_view(
                logits[i],
                local,
                local - 1,
                top_k=top_k,
                argmax_over=NemotronARAdapter.argmax_over,
            )
            tok = view.tok
            sentinel_slot = torch.tensor([sentinel], device=batch.x.device, dtype=batch.x.dtype)
            state = DecodeState(
                tokens=torch.cat([_row_canvas(batch, i, rows, end=slot), sentinel_slot]),
                prompt_len=rows.lens[orig],
                cache=None,
                counters=rows.counters[orig],
                seed=None if seeds is None else seeds[orig],
            )
            after = rows.counters[orig].record(ROLE_DECODE, view.cost, t_forward)
            t1 = clock()
            sel = planner.select(view, state)
            t_select = clock() - t1
            _check_selection(sel, [local])
            if tuple(sel.positions) != (local,):
                raise ValueError(f"AR mode reveals one slot per forward, got {sel.positions}")
            value = int(tok)
            batch.x[i, slot] = value
            rows.end[orig] = slot + 1
            if record:
                rec = _decode_record(
                    state,
                    after,
                    Window(local, local + 1, local, local + 1, local),
                    view,
                    sel,
                    (t_forward, t_select),
                    rows.runs[orig].next_group(sel.positions),
                    sentinel,
                )
                rows.runs[orig].steps.append(replace(rec, fwd=fwd))
            rows.counters[orig] = after
            done[i] = value in stop_ids
        fwd += 1
    _finish(batch, rows, finals)
    return finals, fwd


class NemotronBatchAdapter:
    """What a batch loader returns: the model, the mode and the stop set, plus `spec` (the bench
    reads `spec.stop_ids`) and `decode`, which calls `decode_batch_nemotron`. `name` is the
    spec name; by default the B = 1 adapter's of the same mode (`NemotronAdapter`:
    "nemotron-labs-diffusion"; the AR loaders pass the registry `hf_id` to both AR adapters)."""

    def __init__(
        self,
        model: Any,
        *,
        mode: Literal["diffusion", "ar"],
        stop_ids: tuple[int, ...] = (STOP_ID,),
        softmax_dtype: torch.dtype | None = None,
        name: str | None = None,
    ) -> None:
        if mode not in ("diffusion", "ar"):
            raise ValueError(f"unknown mode {mode!r}")
        self.model = model
        self.mode = mode
        self.stop_ids = tuple(stop_ids)
        self.softmax_dtype = softmax_dtype
        if name is None:
            name = (
                "nemotron-labs-diffusion"
                if mode == "diffusion"
                else "nemotron-labs-diffusion-3b-ar"
            )
        self.spec = ModelSpec(
            name=name,
            mask_id=MASK_ID if mode == "diffusion" else int(model.config.vocab_size),
            stop_ids=self.stop_ids,
            native_block=BLOCK if mode == "diffusion" else None,
            logit_shift=mode == "ar",
        )

    @property
    def pad_id(self) -> int:
        return PAD_ID

    @property
    def attn_implementation(self) -> str:
        from dllm_planners.models.nemotron_attention import PADDED_ATTENTION

        return PADDED_ATTENTION

    def decoding_record(self, max_new_tokens: int) -> dict[str, Any]:
        """AR mode: the effective decoding parameters, for `manifest.regime.decoding` (the B = 1
        `NemotronARAdapter.decoding_record`'s keys, with this decoder's attention and padding)."""
        if self.mode != "ar":
            raise ValueError("decoding_record is for AR mode (the diffusion manifest has none)")
        return {
            "do_sample": False,
            "num_beams": 1,
            "temperature": None,
            "top_p": None,
            "top_k": None,
            "repetition_penalty": 1.0,
            "eos_token_id": list(self.spec.stop_ids),
            "pad_token_id": self.pad_id,
            "max_new_tokens": max_new_tokens,
            "attn_implementation": self.attn_implementation,
            "cache": "DynamicCache",
            "diffusion_lm": False,
            "call_path": "model.encoder + model.diffusion_head, per-row position_ids over a "
            "left-padded batch (pad keys masked by the padded attention function); argmax of the "
            "logits",
        }

    def decode(
        self,
        prompts: Sequence[Sequence[int] | torch.Tensor],
        max_new_tokens: int,
        **kwargs: Any,
    ) -> BatchDecodeResult:
        return decode_batch_nemotron(
            self.model,
            prompts,
            max_new_tokens,
            mode=self.mode,
            stop_ids=self.stop_ids,
            softmax_dtype=self.softmax_dtype,
            **kwargs,
        )


def load_nemotron_batch(
    entry: dict[str, Any], dtype: torch.dtype, *, device: str = "cuda"
) -> tuple[NemotronBatchAdapter, Any]:
    """Batch loader of the diffusion profile: `load_nemotron_adapter`'s id checks, then the batch
    adapter in diffusion mode."""
    from dllm_planners.models.nemotron import load_nemotron_adapter

    single, tokenizer = load_nemotron_adapter(entry, dtype, device=device, max_new_tokens=BLOCK)
    return NemotronBatchAdapter(single.model, mode="diffusion"), tokenizer


def load_nemotron_ar_batch(
    entry: dict[str, Any], dtype: torch.dtype, *, device: str = "cuda", pair: str
) -> tuple[NemotronBatchAdapter, Any]:
    """Batch loader of the AR profile: the pinned weights and the pair's stop set, AR mode."""
    from dllm_planners.models.ar import ar_pair

    stop_ids = ar_pair(entry, pair).stop_ids
    model, tokenizer = load_nemotron(entry, dtype, device=device)
    # the same spec name as the B = 1 loader (`load_nemotron_ar`): the registry hf_id
    adapter = NemotronBatchAdapter(model, mode="ar", stop_ids=stop_ids, name=entry["hf_id"])
    return adapter, tokenizer
