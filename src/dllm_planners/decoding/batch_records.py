"""Records produced by the batched loop (`batch_loop.decode_batch`)."""

from __future__ import annotations

from dataclasses import dataclass

from dllm_planners.decoding.records import DecodeResult


@dataclass(frozen=True)
class RowStats:
    """Forward counters of one row, recorded inside the batched loop (never by formula).

    - `batch_fwd`: every forward of the batch call (same value for every row).
    - `row_present_fwd`: forwards in which the row was in the batch tensor.
    - `row_active_fwd`: decode forwards (`full` or `partial`) in which the row had at least one
      mask in the active sub-block; `row_full_fwd` + `row_partial_fwd` split it by kind.
    - `nfe_by_role`: `prefill` (the shared prefill plus commits of blocks before the row's first
      generation block), `decode` (= `row_active_fwd`), `commit` (commits of the row's
      generation blocks while it was not finished). Inactive or inert forwards count only in
      `row_present_fwd` and `batch_fwd`."""

    batch_fwd: int
    row_present_fwd: int
    row_active_fwd: int
    row_full_fwd: int
    row_partial_fwd: int
    nfe_by_role: dict[str, int]


@dataclass(frozen=True)
class BatchDecodeResult:
    """Rows and stats in input order. `rows[i].steps` is filled only in `selection="planner"`
    mode; the vectorized threshold path leaves it empty. `wall_s` is the wall clock of the whole
    batch call (each row's `DecodeResult.wall_s` carries the same value)."""

    rows: tuple[DecodeResult, ...]
    stats: tuple[RowStats, ...]
    batch_fwd: int
    wall_s: float
    finished_rows: str
    batch_size: int
